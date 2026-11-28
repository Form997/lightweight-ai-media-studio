"""Temporal latent motion predictor with rollout and 2x/4x interpolation (~5.0M params)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from studio.models.blocks import (
    ModulatedResBlock2D,
    NearestUpsampleConv2d,
    SinusoidalStepEncoder,
    pick_norm_groups,
)


def _normalized_frame_grid(steps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if steps <= 1:
        return torch.zeros((1,), device=device, dtype=dtype)
    idx = torch.arange(steps, device=device, dtype=dtype)
    return idx / float(steps - 1)


class _TemporalPixelAttention(nn.Module):
    """Self-attention across the time axis at each spatial position."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must divide num_heads ({num_heads})")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, channels * 3)
        self.out_proj = nn.Linear(channels, channels)

    def forward(self, x_btchw: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x_btchw.shape
        seq = x_btchw.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c)
        q, k, v = self.qkv(self.norm(seq)).chunk(3, dim=-1)
        q_h = q.unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        k_h = k.unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        v_h = v.unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        attended = F.scaled_dot_product_attention(q_h, k_h, v_h)
        merged = attended.permute(0, 2, 1, 3).reshape(b * h * w, t, c)
        updated = seq + self.out_proj(merged)
        return updated.reshape(b, h, w, t, c).permute(0, 3, 4, 1, 2)


class TemporalMotionNet(nn.Module):
    """Predicts coherent latent motion sequences, rollouts, and 2x/4x frame interpolation."""

    def __init__(
        self,
        latent_channels: int = 8,
        cond_dim: int = 192,
        char_dim: int = 192,
        hidden_ch: int = 144,
        bottleneck_ch: int = 240,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.cond_dim = cond_dim
        self.char_dim = char_dim

        self.step_enc = SinusoidalStepEncoder(freq_dim=64, out_dim=64)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim + char_dim + 64, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
        )

        self.in_conv = nn.Conv2d(latent_channels * 2, hidden_ch, kernel_size=3, padding=1)
        self.enc_res = ModulatedResBlock2D(hidden_ch, hidden_ch, 256)
        self.enc_t_attn = _TemporalPixelAttention(hidden_ch, num_heads=4)
        self.enc_t_conv = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=1, groups=4)

        self.down = nn.Conv2d(hidden_ch, bottleneck_ch, kernel_size=4, stride=2, padding=1)
        self.bot_res1 = ModulatedResBlock2D(bottleneck_ch, bottleneck_ch, 256)
        self.bot_t_attn = _TemporalPixelAttention(bottleneck_ch, num_heads=4)
        self.bot_res2 = ModulatedResBlock2D(bottleneck_ch, bottleneck_ch, 256)

        self.up = NearestUpsampleConv2d(bottleneck_ch, hidden_ch)
        self.dec_res = ModulatedResBlock2D(hidden_ch * 2, hidden_ch, 256)
        self.out_norm = nn.GroupNorm(pick_norm_groups(hidden_ch), hidden_ch)
        self.out_conv = nn.Conv2d(hidden_ch, latent_channels, kernel_size=3, padding=1)

    def _build_conditioning(
        self,
        cond_pooled: torch.Tensor,
        char_id: torch.Tensor,
        frame_indices: torch.Tensor | None,
        batch_size: int,
        num_frames: int,
    ) -> torch.Tensor:
        if frame_indices is None:
            grid = _normalized_frame_grid(num_frames, cond_pooled.device, cond_pooled.dtype)
            t_norm = grid.unsqueeze(0).expand(batch_size, num_frames)
        else:
            t_norm = frame_indices.to(device=cond_pooled.device, dtype=cond_pooled.dtype)
            if t_norm.ndim == 1:
                t_norm = t_norm.unsqueeze(0).expand(batch_size, num_frames)

        step_emb = self.step_enc(t_norm.reshape(batch_size * num_frames)).view(batch_size, num_frames, 64)
        cond_exp = cond_pooled.unsqueeze(1).expand(batch_size, num_frames, self.cond_dim)
        char_exp = char_id.unsqueeze(1).expand(batch_size, num_frames, self.char_dim)
        joined = torch.cat([cond_exp, char_exp, step_emb], dim=-1)
        return self.cond_mlp(joined).reshape(batch_size * num_frames, 256)

    def forward_sequence(
        self,
        z_seq: torch.Tensor,
        z_anchor: torch.Tensor,
        cond_pooled: torch.Tensor,
        char_id: torch.Tensor,
        frame_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = z_seq.shape
        b, t, c = shape[0], shape[1], shape[2]
        h, w = shape[3], shape[4]
        mod_vec = self._build_conditioning(cond_pooled, char_id, frame_indices, b, t)

        anchor_exp = z_anchor.unsqueeze(1).repeat(1, t, 1, 1, 1)
        pairs = torch.cat((z_seq, anchor_exp), dim=2).flatten(0, 1)

        feat_hi = self.enc_res(self.in_conv(pairs), mod_vec)
        feat_seq = self.enc_t_attn(feat_hi.unflatten(0, (b, t)))

        t_flat = feat_seq.permute(0, 3, 4, 2, 1).flatten(0, 2)
        t_mixed = self.enc_t_conv(F.silu(t_flat)).unflatten(0, (b, h, w)).permute(0, 4, 3, 1, 2)
        feat_hi = (feat_seq + t_mixed).flatten(0, 1)

        bot = self.down(feat_hi)
        bot = self.bot_res1(bot, mod_vec)
        bot = self.bot_t_attn(bot.unflatten(0, (b, t))).flatten(0, 1)
        bot = self.bot_res2(bot, mod_vec)

        up_feat = self.up(bot)
        dec = self.dec_res(torch.cat((up_feat, feat_hi), dim=1), mod_vec)
        delta_z = self.out_conv(F.silu(self.out_norm(dec))).unflatten(0, (b, t))
        return z_seq + delta_z

    @torch.no_grad()
    def rollout(
        self,
        z_anchor: torch.Tensor,
        num_frames: int,
        cond_pooled: torch.Tensor,
        char_id: torch.Tensor,
        motion_scale: float = 1.0,
    ) -> torch.Tensor:
        t = max(1, int(num_frames))
        phases = _normalized_frame_grid(t, z_anchor.device, z_anchor.dtype)
        offset = (torch.sin(phases * math.pi) * (0.05 * float(motion_scale)))[:, None, None, None]
        z_init = z_anchor.unsqueeze(1) + offset.unsqueeze(0)
        pred = self.forward_sequence(z_init, z_anchor, cond_pooled, char_id, frame_indices=phases)
        pred[:, 0] = z_anchor
        return pred

    @torch.no_grad()
    def interpolate(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        factor: int = 2,
        cond_pooled: torch.Tensor | None = None,
        char_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if factor not in (2, 4):
            raise ValueError(f"Interpolation factor must be 2 or 4, got {factor}")
        b = z_a.shape[0]
        dev = z_a.device
        dtype = z_a.dtype
        if cond_pooled is None:
            cond_pooled = torch.zeros((b, self.cond_dim), device=dev, dtype=dtype)
        if char_id is None:
            char_id = torch.zeros((b, self.char_dim), device=dev, dtype=dtype)

        alphas = _normalized_frame_grid(factor + 1, dev, dtype)
        weights = alphas.reshape(1, factor + 1, 1, 1, 1)
        blend = (1.0 - weights) * z_a.unsqueeze(1) + weights * z_b.unsqueeze(1)
        z_anchor = 0.5 * (z_a + z_b)
        refined = self.forward_sequence(blend, z_anchor, cond_pooled, char_id, frame_indices=alphas)
        refined[:, 0] = z_a
        refined[:, -1] = z_b
        return refined
