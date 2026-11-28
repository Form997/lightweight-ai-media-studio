"""Multi-plane scenery layer generator with Near/Mid/Far/Custom conditioning and parallax (~3.5M params)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from studio.models.blocks import (
    ModulatedResBlock2D,
    NearestUpsampleConv2d,
    ResidualConvBlock2D,
    SpatialCrossAttention,
    pick_norm_groups,
)


def _scenery_mode_lookup() -> dict[str, int]:
    return {"near": 0, "mid": 1, "far": 2, "custom": 3}


SCENERY_LAYER_MODES: dict[str, int] = _scenery_mode_lookup()


class SceneryLayerNet(nn.Module):
    """Generates layered far RGB, mid RGBA, near RGBA, depth map, and composited 64x64 scenery."""

    def __init__(self, cond_dim: int = 192, latent_channels: int = 8) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.latent_channels = latent_channels

        self.mode_emb = nn.Embedding(4, cond_dim)
        self.cond_fuse = nn.Sequential(
            nn.Linear(cond_dim * 2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.ref_enc = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            ResidualConvBlock2D(64),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            ResidualConvBlock2D(128),
            nn.Conv2d(128, latent_channels, kernel_size=1),
        )

        self.prior_fc = nn.Sequential(
            nn.Linear(cond_dim, 64 * 4 * 4),
            nn.SiLU(),
        )
        self.prior_up_a = NearestUpsampleConv2d(64, 32)
        self.prior_norm = nn.GroupNorm(pick_norm_groups(32), 32)
        self.prior_up_b = NearestUpsampleConv2d(32, latent_channels)

        self.latent_fuse = nn.Conv2d(latent_channels * 2, 224, kernel_size=3, padding=1)

        self.dec1 = ModulatedResBlock2D(224, 224, cond_dim)
        self.attn1 = SpatialCrossAttention(224, cond_dim, num_heads=4)
        self.up1 = NearestUpsampleConv2d(224, 144)
        self.dec2 = ModulatedResBlock2D(144, 144, cond_dim)
        self.attn2 = SpatialCrossAttention(144, cond_dim, num_heads=4)
        self.up2 = NearestUpsampleConv2d(144, 128)
        self.dec3 = ModulatedResBlock2D(128, 128, cond_dim)

        self.far_head = nn.Conv2d(128, 3, kernel_size=3, padding=1)
        self.mid_head = nn.Conv2d(128, 4, kernel_size=3, padding=1)
        self.near_head = nn.Conv2d(128, 4, kernel_size=3, padding=1)
        self.depth_head = nn.Conv2d(128, 1, kernel_size=3, padding=1)

    @staticmethod
    def resolve_mode_id(
        mode: str | int | torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(mode, torch.Tensor):
            return mode.to(device=device, dtype=torch.long)
        if isinstance(mode, int):
            val = max(0, min(3, mode))
        else:
            val = SCENERY_LAYER_MODES.get(str(mode).lower(), SCENERY_LAYER_MODES["custom"])
        return torch.full((batch_size,), val, dtype=torch.long, device=device)

    @staticmethod
    def composite_layers(
        far_rgb: torch.Tensor,
        mid_rgba: torch.Tensor,
        near_rgba: torch.Tensor,
    ) -> torch.Tensor:
        mid_rgb, mid_a = mid_rgba[:, :3], mid_rgba[:, 3:4]
        near_rgb, near_a = near_rgba[:, :3], near_rgba[:, 3:4]
        base = far_rgb * (1.0 - mid_a) + mid_rgb * mid_a
        return (base * (1.0 - near_a) + near_rgb * near_a).clamp(0.0, 1.0)

    def forward(
        self,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
        scenery_mode_id: torch.Tensor | str | int = "far",
        ref_image: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = cond_pooled.shape[0]
        mode_ids = self.resolve_mode_id(scenery_mode_id, b, cond_pooled.device)
        mode_vec = self.mode_emb(mode_ids)
        fused_cond = self.cond_fuse(torch.cat([cond_pooled, mode_vec], dim=-1))

        prior_seed = self.prior_fc(fused_cond).view(b, 64, 4, 4)
        prior_h = F.silu(self.prior_norm(self.prior_up_a(prior_seed)))
        prior_latent = self.prior_up_b(prior_h)

        if ref_image is not None:
            ref_latent = self.ref_enc(ref_image)
        else:
            ref_latent = torch.zeros_like(prior_latent)

        combined_latent = torch.cat([prior_latent, ref_latent], dim=1)
        h = self.latent_fuse(combined_latent)
        h = self.attn1(self.dec1(h, fused_cond), cond_tokens)
        h = self.up1(h)
        h = self.attn2(self.dec2(h, fused_cond), cond_tokens)
        h = self.up2(h)
        feat = self.dec3(h, fused_cond)

        far_rgb = torch.sigmoid(self.far_head(feat))
        mid_rgba = torch.sigmoid(self.mid_head(feat))
        near_rgba = torch.sigmoid(self.near_head(feat))
        depth = torch.sigmoid(self.depth_head(feat))
        composite = self.composite_layers(far_rgb, mid_rgba, near_rgba)

        return {
            "composite": composite,
            "far_rgb": far_rgb,
            "mid_rgba": mid_rgba,
            "near_rgba": near_rgba,
            "depth": depth,
            "latent": prior_latent,
        }

    @staticmethod
    def _shift_plane(plane: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return plane
        b = plane.shape[0]
        theta = torch.zeros((b, 2, 3), dtype=plane.dtype, device=plane.device)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = float(dx)
        theta[:, 1, 2] = float(dy)
        grid = F.affine_grid(theta, size=list(plane.shape), align_corners=False)
        return F.grid_sample(plane, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def render_parallax(
        self,
        outputs: dict[str, torch.Tensor],
        shift_x: float = 0.0,
        shift_y: float = 0.0,
    ) -> torch.Tensor:
        """Render parallax composite with Near 1.0x, Mid 0.5x, Far 0.15x camera shift."""
        far_shifted = self._shift_plane(outputs["far_rgb"], shift_x * 0.15, shift_y * 0.15)
        mid_shifted = self._shift_plane(outputs["mid_rgba"], shift_x * 0.50, shift_y * 0.50)
        near_shifted = self._shift_plane(outputs["near_rgba"], shift_x * 1.00, shift_y * 1.00)
        return self.composite_layers(far_shifted, mid_shifted, near_shifted)
