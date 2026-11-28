"""Character identity encoder and spatial cross-adapter (~3.0M params)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from studio.models.blocks import NearestUpsampleConv2d, ResidualConvBlock2D, pick_norm_groups


class CharEncoder(nn.Module):
    """Extracts L2-normalized character identity vector z_id and 8 spatial tokens."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, int, int, int] = (56, 112, 192, 224),
        emb_dim: int = 192,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stem = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)
        self.b1 = ResidualConvBlock2D(c1)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.b2 = ResidualConvBlock2D(c2)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.b3 = ResidualConvBlock2D(c3)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((2, 4))
        self.token_norm = nn.LayerNorm(c4)
        self.token_proj = nn.Linear(c4, emb_dim)
        self.slot_mix = nn.Parameter(torch.empty(1, 8, emb_dim))
        nn.init.normal_(self.slot_mix, mean=0.0, std=0.5)
        self.id_norm = nn.LayerNorm(emb_dim)
        self.id_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.LayerNorm(emb_dim),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.b1(self.stem(image))
        h = self.b2(self.down1(h))
        h = self.b3(self.down2(h))
        h = self.pool(self.down3(h))
        tokens = self.token_norm(h.flatten(2).transpose(1, 2))
        char_tokens = self.token_proj(tokens)
        pooled = self.id_norm((char_tokens * self.slot_mix).mean(dim=1))
        raw_id = pooled + self.id_mlp(pooled)
        z_id = F.normalize(raw_id, p=2, dim=-1)
        return z_id, char_tokens


class CharCrossAdapter(nn.Module):
    """Adapts character tokens to prompt context and predicts spatial latent delta_z."""

    def __init__(
        self,
        dim: int = 192,
        num_heads: int = 4,
        ff_dim: int = 512,
        latent_channels: int = 8,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.attn_out = nn.Linear(dim, dim)

        self.norm_ff = nn.LayerNorm(dim)
        self.ff_net = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.SiLU(),
            nn.Linear(ff_dim, dim),
        )

        self.spatial_seed = nn.Linear(dim * 2, 64 * 4 * 4)
        self.up_a = NearestUpsampleConv2d(64, 48)
        self.norm_a = nn.GroupNorm(pick_norm_groups(48), 48)
        self.up_b = NearestUpsampleConv2d(48, 32)
        self.norm_b = nn.GroupNorm(pick_norm_groups(32), 32)
        self.out_conv = nn.Conv2d(32, latent_channels, kernel_size=3, padding=1)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        char_tokens: torch.Tensor,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n_tok, d = char_tokens.shape
        q_in = self.norm_q(char_tokens)
        kv_in = self.norm_kv(cond_tokens)

        q = self.q_proj(q_in).unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        k = self.k_proj(kv_in).unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        v = self.v_proj(kv_in).unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)

        ctx = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(b, n_tok, d)
        adapted = char_tokens + self.attn_out(ctx)
        adapted = adapted + self.ff_net(self.norm_ff(adapted))

        fused = torch.cat([adapted.mean(dim=1), cond_pooled], dim=-1)
        seed_map = F.silu(self.spatial_seed(fused)).view(b, 64, 4, 4)
        h = F.silu(self.norm_a(self.up_a(seed_map)))
        h = F.silu(self.norm_b(self.up_b(h)))
        delta_z = self.out_conv(h) * torch.sigmoid(self.gate)
        return adapted, delta_z


class CharacterIDBundle(nn.Module):
    """Combined CharEncoder + CharCrossAdapter bundle stored in character_id.pt."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CharEncoder()
        self.adapter = CharCrossAdapter()

    def encode_identity(self, ref_img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(ref_img)

    def identity_from_seed(
        self,
        seed: int,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_dev = device if device is not None else self.encoder.stem.weight.device
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        base = torch.rand((1, 3, 16, 16), generator=gen, dtype=torch.float32)
        canvas = F.interpolate(base, size=(64, 64), mode="bilinear", align_corners=False).to(target_dev)
        z_id, tokens = self.encoder(canvas)
        if batch_size > 1:
            z_id = z_id.repeat(batch_size, 1)
            tokens = tokens.repeat(batch_size, 1, 1)
        return z_id, tokens

    def adapt(
        self,
        char_tokens: torch.Tensor,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.adapter(char_tokens, cond_tokens, cond_pooled)

    def cosine_similarity(self, img_a: torch.Tensor, img_b: torch.Tensor) -> torch.Tensor:
        z_a, _ = self.encode_identity(img_a)
        z_b, _ = self.encode_identity(img_b)
        return F.cosine_similarity(z_a, z_b, dim=-1)
