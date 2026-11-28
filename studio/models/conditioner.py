"""Offline deterministic byte/bigram tokenizer and shared prompt conditioner (~1.01M params)."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import torch
import torch.nn as nn

from studio.models.blocks import SequenceSelfAttention


class DeterministicByteTokenizer:
    """Offline UTF-8 word/bigram/byte hash tokenizer with fixed vocabulary."""

    PAD_ID = 0
    MODALITY_TABLE = (
        ("image", 0),
        ("video", 1),
        ("music", 2),
        ("audio", 2),
        ("scenery", 3),
        ("character", 4),
        ("none", 5),
        ("general", 6),
        ("mask", 7),
    )
    SCENERY_TABLE = (
        ("none", 0),
        ("near", 1),
        ("mid", 2),
        ("far", 3),
        ("custom", 4),
    )

    def __init__(self, vocab_size: int = 2048, max_len: int = 32) -> None:
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.MASK_ID = self.vocab_size - 1
        self._mod_lookup = dict(self.MODALITY_TABLE)
        self._scn_lookup = dict(self.SCENERY_TABLE)

    def _hash_piece(self, piece: str) -> int:
        digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
        val = int.from_bytes(digest, "little")
        return 1 + (val % (self.vocab_size - 2))

    def encode_text(self, text: str) -> tuple[list[int], list[int]]:
        cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
        tokens: list[int] = []
        if cleaned:
            words = re.findall(r"[a-z0-9_]+|[^\s]", cleaned)
            for idx, word in enumerate(words):
                tokens.append(self._hash_piece(f"w:{word}"))
                if idx + 1 < len(words):
                    tokens.append(self._hash_piece(f"b:{word}_{words[idx + 1]}"))
                if len(tokens) >= self.max_len:
                    break
            if len(tokens) < self.max_len:
                for ch in cleaned.encode("utf-8"):
                    tokens.append(self._hash_piece(f"c:{ch}"))
                    if len(tokens) >= self.max_len:
                        break
        else:
            tokens.append(self._hash_piece("empty_prompt"))

        tokens = tokens[: self.max_len]
        mask = [1] * len(tokens)
        while len(tokens) < self.max_len:
            tokens.append(self.PAD_ID)
            mask.append(0)
        return tokens, mask

    def tokenize(
        self,
        texts: str | Sequence[str],
        modalities: str | Sequence[str] = "image",
        scenery_modes: str | Sequence[str] = "none",
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        text_list = [texts] if isinstance(texts, str) else list(texts)
        mod_list = [modalities] * len(text_list) if isinstance(modalities, str) else list(modalities)
        scn_list = [scenery_modes] * len(text_list) if isinstance(scenery_modes, str) else list(scenery_modes)

        if len(mod_list) != len(text_list) or len(scn_list) != len(text_list):
            raise ValueError("texts, modalities, and scenery_modes must have matching lengths")

        ids_rows: list[list[int]] = []
        mask_rows: list[list[int]] = []
        for txt in text_list:
            ids, msk = self.encode_text(txt)
            ids_rows.append(ids)
            mask_rows.append(msk)

        mod_ids = [self._mod_lookup.get(str(m).lower(), 5) for m in mod_list]
        scn_ids = [self._scn_lookup.get(str(s).lower(), 0) for s in scn_list]

        return {
            "token_ids": torch.tensor(ids_rows, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(mask_rows, dtype=torch.long, device=device),
            "modality_ids": torch.tensor(mod_ids, dtype=torch.long, device=device),
            "scenery_ids": torch.tensor(scn_ids, dtype=torch.long, device=device),
        }


class SharedConditioner(nn.Module):
    """Shared lightweight prompt/modality/scenery transformer encoder (~1.01M params)."""

    def __init__(
        self,
        vocab_size: int = 2048,
        max_len: int = 32,
        dim: int = 192,
        num_heads: int = 4,
        ff_dim: int = 352,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.dim = dim
        self.tokenizer = DeterministicByteTokenizer(vocab_size=vocab_size, max_len=max_len)

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.modality_emb = nn.Embedding(8, dim)
        self.scenery_emb = nn.Embedding(8, dim)
        self.layers = nn.ModuleList(
            [SequenceSelfAttention(dim=dim, num_heads=num_heads, ff_dim=ff_dim) for _ in range(num_layers)]
        )
        self.norm_out = nn.LayerNorm(dim)
        self.pooled_proj = nn.Linear(dim, dim)

    def tokenize(
        self,
        texts: str | Sequence[str],
        modalities: str | Sequence[str] = "image",
        scenery_modes: str | Sequence[str] = "none",
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.tokenizer.tokenize(
            texts=texts,
            modalities=modalities,
            scenery_modes=scenery_modes,
            device=device,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        modality_ids: torch.Tensor,
        scenery_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = token_ids.shape[1]
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.max_len}")

        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        x = (
            self.token_emb(token_ids)
            + self.pos_emb(positions)
            + self.modality_emb(modality_ids).unsqueeze(1)
            + self.scenery_emb(scenery_ids).unsqueeze(1)
        )
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)
        cond_tokens = self.norm_out(x)

        if attention_mask is not None:
            weights = attention_mask.float().unsqueeze(-1)
            denom = weights.sum(dim=1).clamp(min=1.0)
            mean_vec = (cond_tokens * weights).sum(dim=1) / denom
        else:
            mean_vec = cond_tokens.mean(dim=1)
        cond_pooled = self.pooled_proj(mean_vec)
        return cond_tokens, cond_pooled

    def encode_prompts(
        self,
        prompts: str | Sequence[str],
        modality: str | Sequence[str] = "image",
        scenery: str | Sequence[str] = "none",
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_dev = device if device is not None else self.token_emb.weight.device
        batch = self.tokenize(prompts, modalities=modality, scenery_modes=scenery, device=target_dev)
        return self.forward(
            token_ids=batch["token_ids"],
            modality_ids=batch["modality_ids"],
            scenery_ids=batch["scenery_ids"],
            attention_mask=batch["attention_mask"],
        )
