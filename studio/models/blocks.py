"""Clean-room neural building blocks for Lightweight Multimodal Studio."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pick_norm_groups(channels: int, max_groups: int = 8) -> int:
    """Choose the largest GroupNorm group count <= max_groups dividing channels."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class NearestUpsampleConv2d(nn.Module):
    """2x nearest-neighbor spatial resize followed by 3x3 convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        resized = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(resized)


class ResidualConvBlock2D(nn.Module):
    """Two-layer 2D residual block using GroupNorm and SiLU."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        g = pick_norm_groups(channels)
        self.norm_a = nn.GroupNorm(g, channels)
        self.conv_a = nn.Conv2d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm_b = nn.GroupNorm(g, channels)
        self.conv_b = nn.Conv2d(channels, channels, kernel_size, padding=pad, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_a(F.silu(self.norm_a(x)))
        out = self.conv_b(F.silu(self.norm_b(out)))
        return x + out


class ModulatedResBlock2D(nn.Module):
    """Conditioned 2D residual block with affine scale-shift modulation."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int) -> None:
        super().__init__()
        self.norm_in = nn.GroupNorm(pick_norm_groups(in_channels), in_channels)
        self.conv_in = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.cond_affine = nn.Linear(cond_dim, out_channels * 2)
        self.norm_mid = nn.GroupNorm(pick_norm_groups(out_channels), out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut: nn.Module = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        hidden = self.conv_in(F.silu(self.norm_in(x)))
        scale, shift = self.cond_affine(F.silu(cond)).chunk(2, dim=-1)
        hidden = self.norm_mid(hidden) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        hidden = self.conv_out(F.silu(hidden))
        return self.shortcut(x) + hidden


def _split_heads_and_attend(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    num_heads: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    b, lq, d = q_proj.shape
    lk = k_proj.shape[1]
    hd = d // num_heads
    q_h = q_proj.unflatten(-1, (num_heads, hd)).permute(0, 2, 1, 3)
    k_h = k_proj.unflatten(-1, (num_heads, hd)).permute(0, 2, 1, 3)
    v_h = v_proj.unflatten(-1, (num_heads, hd)).permute(0, 2, 1, 3)
    attn_mask = None
    if mask is not None:
        attn_mask = mask.to(dtype=torch.bool).reshape(b, 1, 1, lk)
    out = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=attn_mask)
    return out.permute(0, 2, 1, 3).reshape(b, lq, d)


class SpatialCrossAttention(nn.Module):
    """Multi-head cross-attention from 2D feature maps to sequence context."""

    def __init__(self, channels: int, context_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.channels = channels
        self.num_heads = num_heads
        self.norm_spatial = nn.GroupNorm(pick_norm_groups(channels), channels)
        self.norm_context = nn.LayerNorm(context_dim)
        self.proj_q = nn.Linear(channels, channels)
        self.proj_k = nn.Linear(context_dim, channels)
        self.proj_v = nn.Linear(context_dim, channels)
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm_spatial(x).flatten(2).transpose(1, 2)
        ctx = self.norm_context(context)
        merged = _split_heads_and_attend(
            self.proj_q(tokens),
            self.proj_k(ctx),
            self.proj_v(ctx),
            self.num_heads,
        )
        out = self.proj_out(merged).transpose(1, 2).reshape(b, c, h, w)
        return x + out


class SequenceSelfAttention(nn.Module):
    """Bidirectional self-attention block with feed-forward residual network."""

    def __init__(self, dim: int, num_heads: int = 4, ff_dim: int = 352) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.norm_attn = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff_net = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.SiLU(),
            nn.Linear(ff_dim, dim),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm_attn(tokens)
        q, k, v = self.qkv(normed).chunk(3, dim=-1)
        ctx = _split_heads_and_attend(q, k, v, self.num_heads, mask=attention_mask)
        x = tokens + self.out_proj(ctx)
        return x + self.ff_net(self.norm_ff(x))


class SinusoidalStepEncoder(nn.Module):
    """Continuous step/phase encoder mapping scalar t in [0, 1] to conditioning vectors."""

    def __init__(self, freq_dim: int = 64, out_dim: int = 256) -> None:
        super().__init__()
        if freq_dim % 2 != 0:
            raise ValueError("freq_dim must be even")
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_col = t.reshape(-1, 1).float()
        half = self.freq_dim // 2
        idx = torch.arange(half, device=t_col.device, dtype=torch.float32)
        omega = torch.pow(10000.0, -(idx / max(half - 1, 1))).unsqueeze(0)
        phase = t_col * omega * math.tau
        harmonics = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(t_col.shape[0], self.freq_dim)
        return self.mlp(harmonics)
