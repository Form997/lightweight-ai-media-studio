"""Clean-room 64x64 Image VAE and Rectified-Flow Latent U-Net (~8.5M params)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from studio.models.blocks import (
    ModulatedResBlock2D,
    NearestUpsampleConv2d,
    ResidualConvBlock2D,
    SinusoidalStepEncoder,
    SpatialCrossAttention,
    pick_norm_groups,
)


class ImgVAE(nn.Module):
    """Factorized 4x spatial compression VAE (64x64 RGB <-> 8x16x16 latent)."""

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 8,
        channels: tuple[int, int, int] = (64, 128, 192),
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.latent_channels = latent_channels

        self.enc_stem = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)
        self.enc_b1 = ResidualConvBlock2D(c1)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.enc_b2 = ResidualConvBlock2D(c2)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.enc_b3 = ResidualConvBlock2D(c3)
        self.enc_norm = nn.GroupNorm(pick_norm_groups(c3), c3)
        self.to_moments = nn.Conv2d(c3, latent_channels * 2, kernel_size=1)

        self.from_latent = nn.Conv2d(latent_channels, c3, kernel_size=3, padding=1)
        self.dec_b3 = ResidualConvBlock2D(c3)
        self.up2 = NearestUpsampleConv2d(c3, c2)
        self.dec_b2 = ResidualConvBlock2D(c2)
        self.up1 = NearestUpsampleConv2d(c2, c1)
        self.dec_b1 = ResidualConvBlock2D(c1)
        self.dec_norm = nn.GroupNorm(pick_norm_groups(c1), c1)
        self.dec_out = nn.Conv2d(c1, in_channels, kernel_size=3, padding=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_b1(self.enc_stem(x))
        h = self.enc_b2(self.down1(h))
        h = self.enc_b3(self.down2(h))
        moments = self.to_moments(F.silu(self.enc_norm(h)))
        mean, raw_scale = moments.chunk(2, dim=1)
        return mean, raw_scale

    @staticmethod
    def draw_latent(
        mean: torch.Tensor,
        raw_scale: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        std = F.softplus(raw_scale) + 1e-4
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        return mean + std * noise

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_b3(self.from_latent(z))
        h = self.dec_b2(self.up2(h))
        h = self.dec_b1(self.up1(h))
        rgb = self.dec_out(F.silu(self.dec_norm(h)))
        return rgb.tanh()

    def forward(
        self,
        x: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, raw_scale = self.encode(x)
        z = self.draw_latent(mean, raw_scale, generator=generator)
        recon = self.decode(z)
        return recon, mean, raw_scale


class ImgFlowUNet(nn.Module):
    """Conditioned latent velocity U-Net operating on (B, 8, 16, 16) tensors."""

    def __init__(
        self,
        latent_channels: int = 8,
        channels: tuple[int, int] = (148, 244),
        cond_dim: int = 192,
        time_dim: int = 256,
    ) -> None:
        super().__init__()
        c_hi, c_lo = channels
        self.step_encoder = SinusoidalStepEncoder(freq_dim=64, out_dim=time_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.in_conv = nn.Conv2d(latent_channels, c_hi, kernel_size=3, padding=1)
        self.down_res = ModulatedResBlock2D(c_hi, c_hi, time_dim)
        self.down_attn = SpatialCrossAttention(c_hi, cond_dim, num_heads=4)
        self.downsample = nn.Conv2d(c_hi, c_lo, kernel_size=4, stride=2, padding=1)

        self.mid_res1 = ModulatedResBlock2D(c_lo, c_lo, time_dim)
        self.mid_attn = SpatialCrossAttention(c_lo, cond_dim, num_heads=4)
        self.mid_res2 = ModulatedResBlock2D(c_lo, c_lo, time_dim)

        self.upsample = NearestUpsampleConv2d(c_lo, c_hi)
        self.up_res1 = ModulatedResBlock2D(c_hi * 2, c_hi, time_dim)
        self.up_attn1 = SpatialCrossAttention(c_hi, cond_dim, num_heads=4)
        self.up_res2 = ModulatedResBlock2D(c_hi, c_hi, time_dim)
        self.out_norm = nn.GroupNorm(pick_norm_groups(c_hi), c_hi)
        self.out_conv = nn.Conv2d(c_hi, latent_channels, kernel_size=3, padding=1)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
        char_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        step_vec = self.step_encoder(t)
        cond_vec = step_vec + self.cond_mlp(cond_pooled)
        ctx = cond_tokens if char_tokens is None else torch.cat([cond_tokens, char_tokens], dim=1)

        h0 = self.in_conv(z_t)
        h_skip = self.down_attn(self.down_res(h0, cond_vec), ctx)
        h_mid = self.downsample(h_skip)
        h_mid = self.mid_res1(h_mid, cond_vec)
        h_mid = self.mid_attn(h_mid, ctx)
        h_mid = self.mid_res2(h_mid, cond_vec)

        h_up = self.upsample(h_mid)
        h = torch.cat([h_up, h_skip], dim=1)
        h = self.up_attn1(self.up_res1(h, cond_vec), ctx)
        h = self.up_res2(h, cond_vec)
        return self.out_conv(F.silu(self.out_norm(h)))


class ImageGenBundle(nn.Module):
    """Combined ImgVAE + ImgFlowUNet bundle stored in image_gen.pt."""

    def __init__(self) -> None:
        super().__init__()
        self.vae = ImgVAE()
        self.unet = ImgFlowUNet()

    def encode_latents(self, images_01: torch.Tensor) -> torch.Tensor:
        scaled = images_01 * 2.0 - 1.0
        mean, _ = self.vae.encode(scaled)
        return mean

    def decode_images_01(self, latents: torch.Tensor) -> torch.Tensor:
        decoded = self.vae.decode(latents)
        return ((decoded + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def sample(
        self,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
        num_steps: int = 12,
        guidance_scale: float = 2.0,
        char_tokens: torch.Tensor | None = None,
        char_delta_z: torch.Tensor | None = None,
        init_latent: torch.Tensor | None = None,
        strength: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        b = cond_pooled.shape[0]
        dev = cond_pooled.device
        noise = torch.randn((b, 8, 16, 16), device=dev, dtype=cond_pooled.dtype, generator=generator)

        steps = max(1, int(num_steps))
        if init_latent is not None:
            s = float(max(0.05, min(1.0, strength)))
            t_start = 1.0 - s
            z = (1.0 - t_start) * noise + t_start * init_latent
            start_idx = min(steps - 1, int(round(t_start * steps))) if s > 0.0 else steps
        else:
            z = noise
            start_idx = 0

        if char_delta_z is not None:
            z = z + 0.25 * char_delta_z

        null_tokens = torch.zeros_like(cond_tokens)
        null_pooled = torch.zeros_like(cond_pooled)

        active_steps = max(1, steps - start_idx)
        dt = (1.0 - (start_idx / steps)) / active_steps
        for step_idx in range(start_idx, steps):
            t_val = step_idx / float(steps)
            t_tensor = torch.full((b,), t_val, device=dev, dtype=cond_pooled.dtype)
            v_cond = self.unet(z, t_tensor, cond_tokens, cond_pooled, char_tokens=char_tokens)
            if abs(guidance_scale - 1.0) > 1e-4:
                v_uncond = self.unet(z, t_tensor, null_tokens, null_pooled, char_tokens=None)
                v = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            z = z + dt * v

        return self.decode_images_01(z)
