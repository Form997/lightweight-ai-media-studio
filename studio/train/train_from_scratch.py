"""Deterministic sequential scratch training pipeline for all 6 studio modules."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from studio.core.config import StudioConfig, find_repo_root, load_config
from studio.core.hardware import (
    check_memory_headroom,
    configure_runtime,
    get_memory_snapshot,
    release_memory,
)
from studio.core.manifest import ManifestError, load_registry, sha256_file
from studio.core.offline import is_offline_mode, offline_context
from studio.models.registry import MODULE_SPECS, build_module
from studio.train.evaluate_and_register import evaluate_and_register

DEFAULT_MODULE_ORDER: tuple[str, ...] = (
    "cond_vocab",
    "image_gen",
    "character_id",
    "scenery_depth",
    "video_motion",
    "music_audio",
)


@dataclass
class ScratchTrainingConfig:
    data_dir: str = "data/processed/v1"
    modules: tuple[str, ...] = DEFAULT_MODULE_ORDER
    seed: int = 42
    epochs: int = 2
    out_version: str = "v1"
    parent_version: str | None = None
    init_mode: str = "scratch"
    batch_size: int = 2
    lr: float = 3e-4
    promote: bool = False


def verify_processed_dataset(data_dir: Path | str) -> dict[str, Any]:
    """Verify dataset_fingerprint.json file hashes and aggregate dataset_sha256."""
    root = Path(data_dir).resolve()
    fp_path = root / "dataset_fingerprint.json"
    meta_path = root / "metadata.json"
    if not fp_path.is_file():
        raise FileNotFoundError(f"Missing dataset_fingerprint.json in {root}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata.json in {root}")

    fingerprint = json.loads(fp_path.read_text(encoding="utf-8"))
    files = fingerprint.get("files", [])
    if not files:
        raise ValueError(f"dataset_fingerprint.json in {root} lists zero files")

    canonical_pairs: list[list[str]] = []
    for rec in files:
        rel_path = str(rec["rel_path"])
        expected_sha = str(rec["sha256"])
        fpath = (root / rel_path).resolve()
        try:
            fpath.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Dataset file '{rel_path}' escapes {root}") from exc
        if not fpath.is_file():
            raise FileNotFoundError(f"Verified dataset file missing: {fpath}")
        actual_sha = sha256_file(fpath)
        if actual_sha.lower() != expected_sha.lower():
            raise ValueError(
                f"Dataset SHA-256 mismatch for '{rel_path}': expected {expected_sha}, got {actual_sha}"
            )
        canonical_pairs.append([rel_path, actual_sha])

    canonical_pairs.sort(key=lambda item: item[0])
    recomputed = hashlib.sha256(
        json.dumps(canonical_pairs, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed.lower() != str(fingerprint.get("dataset_sha256", "")).lower():
        raise ValueError(
            f"Aggregate dataset_sha256 mismatch: expected {fingerprint.get('dataset_sha256')}, got {recomputed}"
        )
    return fingerprint


def _load_rgb_tensor(png_path: Path) -> torch.Tensor:
    with Image.open(png_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _load_image_splits(data_dir: Path) -> dict[str, Any]:
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    char_train: list[tuple[str, torch.Tensor]] = []
    near_train: list[torch.Tensor] = []
    far_train: list[torch.Tensor] = []
    far_val: list[torch.Tensor] = []

    for item in meta.get("items", []):
        if item.get("modality") != "image":
            continue
        rel = str(item.get("rel_path", ""))
        if not rel.endswith(".png"):
            continue
        tensor = _load_rgb_tensor(data_dir / rel)
        cat = item.get("category")
        split = item.get("split", "train")
        if cat == "character":
            char_train.append((str(item.get("id", rel)), tensor))
        elif cat == "near_scenery":
            near_train.append(tensor)
        elif cat == "far_scenery":
            if split == "val":
                far_val.append(tensor)
            else:
                far_train.append(tensor)

    fashion_imgs = torch.from_numpy(
        np.load(data_dir / "images" / "fashion_subset_64x64.npy").astype(np.float32)
    )
    fashion_lbls = torch.from_numpy(
        np.load(data_dir / "images" / "fashion_labels.npy").astype(np.int64)
    )
    return {
        "char_train": char_train,
        "near_train": near_train,
        "far_train": far_train,
        "far_val": far_val,
        "fashion_train_imgs": fashion_imgs[:180],
        "fashion_train_lbls": fashion_lbls[:180],
        "fashion_val_imgs": fashion_imgs[180:],
        "fashion_val_lbls": fashion_lbls[180:],
    }


def _read_and_resample_wav(wav_path: Path, target_sr: int = 22050) -> torch.Tensor:
    with wave.open(str(wav_path), "rb") as wf:
        orig_sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV at {wav_path}, got width {sampwidth}")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    wave_t = torch.from_numpy(pcm).view(1, 1, -1)
    if orig_sr != target_sr:
        new_len = max(1, int(round(wave_t.shape[-1] * float(target_sr) / float(orig_sr))))
        wave_t = F.interpolate(wave_t, size=new_len, mode="linear", align_corners=False)
    return wave_t.squeeze(0)  # (1, N)


def _mel_basis_torch(sample_rate: int = 22050, n_fft: int = 1024, n_mels: int = 64) -> torch.Tensor:
    low_mel = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
    high_mel = 2595.0 * math.log10(1.0 + (sample_rate * 0.5) / 700.0)
    mel_edges = torch.linspace(low_mel, high_mel, n_mels + 2)
    hz_edges = 700.0 * (torch.pow(10.0, mel_edges / 2595.0) - 1.0)
    fft_freqs = torch.linspace(0.0, sample_rate * 0.5, n_fft // 2 + 1)

    lower = hz_edges[:-2].unsqueeze(1)
    center = hz_edges[1:-1].unsqueeze(1)
    upper = hz_edges[2:].unsqueeze(1)

    up_slope = (fft_freqs.unsqueeze(0) - lower) / (center - lower).clamp(min=1e-6)
    down_slope = (upper - fft_freqs.unsqueeze(0)) / (upper - center).clamp(min=1e-6)
    return torch.clamp(torch.minimum(up_slope, down_slope), min=0.0)


def _waveform_to_log_mel(
    wave_1n: torch.Tensor,
    mel_bank: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=wave_1n.device, dtype=wave_1n.dtype)
    spec = torch.stft(
        wave_1n,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=False,
        return_complex=True,
    )
    power = spec.abs().pow(2)  # (1, freq, frames)
    mel = torch.matmul(mel_bank.to(power.device), power.squeeze(0)).clamp(min=1e-7)
    return torch.log(mel)  # (n_mels, frames)


def _load_audio_splits_22k(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    mel_bank = _mel_basis_torch(sample_rate=22050, n_fft=1024, n_mels=64)
    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    for item in meta.get("items", []):
        if item.get("modality") != "audio" or item.get("status") != "processed":
            continue
        wav_path = data_dir / str(item["rel_path"])
        wave_22k = _read_and_resample_wav(wav_path, target_sr=22050)
        log_mel = _waveform_to_log_mel(wave_22k, mel_bank=mel_bank, n_fft=1024, hop_length=256)
        entry = {
            "id": str(item["id"]),
            "wave": wave_22k,
            "mel": log_mel,
        }
        if item.get("split") == "val":
            val_items.append(entry)
        else:
            train_items.append(entry)
    return {"train": train_items, "val": val_items}


def _save_pure_state_dict(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(cpu_state, tmp)
    os.replace(tmp, path)


def _make_prompt_corpus() -> list[tuple[str, str, str, int]]:
    return [
        ("portrait character front face studio lighting", "character", "none", 0),
        ("anime hero standing full character reference", "character", "none", 0),
        ("far mountain valley sunset horizon landscape", "scenery", "far", 1),
        ("distant misty hills sky clouds panorama", "scenery", "far", 1),
        ("near forest path mossy rocks leaves closeup", "scenery", "near", 2),
        ("foreground stone wall grass details", "scenery", "near", 2),
        ("calm acoustic guitar melody warm rhythm", "music", "none", 3),
        ("ambient synth pad atmospheric electronic music", "music", "none", 3),
        ("smooth video motion camera pan character", "video", "mid", 4),
        ("fashion clothing item clean product view", "image", "none", 5),
    ]


def _eval_conditioner(cond_mod: nn.Module) -> float:
    cond_mod.eval()
    with torch.no_grad():
        _, p_far_a = cond_mod.encode_prompts("far mountain sunset horizon", modality="scenery", scenery="far")
        _, p_far_b = cond_mod.encode_prompts("distant misty valley panorama", modality="scenery", scenery="far")
        _, p_mus = cond_mod.encode_prompts("calm acoustic guitar melody", modality="music", scenery="none")
        _, p_near = cond_mod.encode_prompts("near forest path rocks closeup", modality="scenery", scenery="near")
        same_cos = F.cosine_similarity(p_far_a, p_far_b, dim=-1).item()
        diff_cos = 0.5 * (
            F.cosine_similarity(p_far_a, p_mus, dim=-1).item()
            + F.cosine_similarity(p_far_a, p_near, dim=-1).item()
        )
    return round(float(same_cos - diff_cos), 6)


def _train_cond_vocab_stage(
    out_path: Path,
    seed: int,
    epochs: int,
    lr: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    torch.manual_seed(seed + 101)
    model = build_module("cond_vocab")
    mlm_head = nn.Linear(192, 2048)
    cls_head = nn.Linear(192, 6)
    params = list(model.parameters()) + list(mlm_head.parameters()) + list(cls_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    before_margin = _eval_conditioner(model)
    corpus = _make_prompt_corpus()

    model.train()
    mlm_head.train()
    cls_head.train()
    rng = random.Random(seed + 101)
    steps_per_epoch = 12
    for _ in range(max(1, epochs)):
        for _ in range(steps_per_epoch):
            pair = rng.sample(corpus, k=4)
            texts = [p[0] for p in pair]
            mods = [p[1] for p in pair]
            scns = [p[2] for p in pair]
            labels = torch.tensor([p[3] for p in pair], dtype=torch.long)

            toks = model.tokenize(texts, modalities=mods, scenery_modes=scns)
            inp_ids = toks["token_ids"].clone()
            mask = toks["attention_mask"]
            rnd = torch.rand(inp_ids.shape)
            corrupt = (rnd < 0.2) & (mask == 1)
            if int(corrupt.sum().item()) == 0:
                corrupt[:, 0] = True
            targets = inp_ids[corrupt]
            inp_ids[corrupt] = model.tokenizer.MASK_ID

            cond_tokens, cond_pooled = model(
                inp_ids,
                toks["modality_ids"],
                toks["scenery_ids"],
                attention_mask=mask,
            )
            mlm_logits = mlm_head(cond_tokens[corrupt])
            cls_logits = cls_head(cond_pooled)
            loss_mlm = F.cross_entropy(mlm_logits, targets)
            loss_cls = F.cross_entropy(cls_logits, labels)

            # Contrastive clustering on pooled prompt vectors
            normed = F.normalize(cond_pooled, p=2, dim=-1)
            sim_mat = torch.matmul(normed, normed.T)
            same_lbl = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
            off_diag = 1.0 - torch.eye(labels.shape[0])
            loss_ctr = (
                ((1.0 - sim_mat) * same_lbl * off_diag).sum()
                + (F.relu(sim_mat + 0.1) * (1.0 - same_lbl) * off_diag).sum()
            ) / max(1.0, float(off_diag.sum().item()))

            loss = loss_mlm + loss_cls + loss_ctr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    after_margin = _eval_conditioner(model)
    model.eval()
    with torch.no_grad():
        cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key, txt, mod, scn in (
            ("image", "fashion clothing item clean product view", "image", "none"),
            ("char", "portrait character front face studio lighting", "character", "none"),
            ("near", "near forest path mossy rocks leaves closeup", "scenery", "near"),
            ("far", "far mountain valley sunset horizon landscape", "scenery", "far"),
            ("custom", "custom scenic artistic landscape backdrop", "scenery", "custom"),
            ("video", "smooth video motion camera pan character", "video", "mid"),
            ("music", "calm acoustic guitar melody warm rhythm", "music", "none"),
        ):
            t_vec, p_vec = model.encode_prompts(txt, modality=mod, scenery=scn)
            cached_prompts[key] = (t_vec.detach().cpu(), p_vec.detach().cpu())

    _save_pure_state_dict(model, out_path)
    del model, mlm_head, cls_head, opt
    release_memory()
    return (
        {"cond_modality_margin": before_margin},
        {"cond_modality_margin": after_margin},
        cached_prompts,
    )


def _eval_image_gen(
    model: nn.Module,
    val_imgs: torch.Tensor,
    cond_tokens: torch.Tensor,
    cond_pooled: torch.Tensor,
    seed: int,
) -> tuple[float, float]:
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    with torch.no_grad():
        scaled = val_imgs * 2.0 - 1.0
        recon, mu, _ = model.vae(scaled, generator=gen)
        recon_01 = ((recon + 1.0) * 0.5).clamp(0.0, 1.0)
        recon_mse = F.mse_loss(recon_01, val_imgs).item()

        b = mu.shape[0]
        noise = torch.randn(mu.shape, generator=gen)
        t = torch.full((b,), 0.5)
        z_t = 0.5 * noise + 0.5 * mu
        v_pred = model.unet(
            z_t,
            t,
            cond_tokens.expand(b, -1, -1),
            cond_pooled.expand(b, -1),
        )
        flow_mse = F.mse_loss(v_pred, mu - noise).item()
    return round(float(recon_mse), 6), round(float(flow_mse), 6)


def _train_image_gen_stage(
    out_path: Path,
    img_splits: dict[str, Any],
    cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, torch.Tensor]]:
    torch.manual_seed(seed + 202)
    model = build_module("image_gen")
    opt_vae = torch.optim.AdamW(model.vae.parameters(), lr=lr, weight_decay=1e-4)
    opt_unet = torch.optim.AdamW(model.unet.parameters(), lr=max(lr, 6e-4), weight_decay=1e-4)

    # V8 Curriculum Learning order: 1) Character -> 2) Apparel/Props -> 3) Near & Far Scenery
    train_pool_parts: list[torch.Tensor] = []
    train_prompt_keys: list[str] = []
    for _, ct in img_splits["char_train"]:
        train_pool_parts.extend([ct.unsqueeze(0)] * 6)
        train_prompt_keys.extend(["character"] * 6)
    prop_count = min(12, int(img_splits["fashion_train_imgs"].shape[0]))
    if prop_count > 0:
        train_pool_parts.append(img_splits["fashion_train_imgs"][:prop_count])
        train_prompt_keys.extend(["image"] * prop_count)
    for nt in img_splits["near_train"]:
        train_pool_parts.extend([nt.unsqueeze(0)] * 6)
        train_prompt_keys.extend(["near"] * 6)
    for ft in img_splits["far_train"]:
        train_pool_parts.extend([ft.unsqueeze(0)] * 6)
        train_prompt_keys.extend(["far"] * 6)
    if not train_pool_parts:
        fallback_n = min(48, int(img_splits["fashion_train_imgs"].shape[0]))
        train_pool_parts.append(img_splits["fashion_train_imgs"][:fallback_n])
        train_prompt_keys.extend(["image"] * fallback_n)
    train_imgs = torch.cat(train_pool_parts, dim=0)

    val_list = list(img_splits["far_val"]) + [img_splits["fashion_val_imgs"][i] for i in range(min(4, len(img_splits["fashion_val_imgs"])))]
    val_imgs = torch.stack(val_list, dim=0)

    c_tok, c_pool = cached_prompts["image"]
    b_recon, _ = _eval_image_gen(model, val_imgs, c_tok, c_pool, seed)

    bs = max(1, min(batch_size, 4))
    rng = torch.Generator(device="cpu").manual_seed(seed + 203)
    steps_per_epoch = 12
    total_vae_steps = max(1, epochs) * steps_per_epoch
    sched_vae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_vae, T_max=total_vae_steps, eta_min=lr * 0.1)
    ema_vae = {k: v.detach().clone() for k, v in model.vae.state_dict().items()}
    ema_decay = 0.96

    model.vae.train()
    for _ in range(max(1, epochs)):
        perm = torch.randperm(train_imgs.shape[0], generator=rng)
        for step in range(steps_per_epoch):
            start = (step * bs) % max(1, train_imgs.shape[0] - bs + 1)
            idx = perm[start : start + bs]
            xb = train_imgs[idx] * 2.0 - 1.0
            recon, mu, raw_scale = model.vae(xb)
            # V8 core: multi-scale edge/gradient sharpness loss for crisper foreground/background edges
            dx_r = recon[:, :, :, 1:] - recon[:, :, :, :-1]
            dx_x = xb[:, :, :, 1:] - xb[:, :, :, :-1]
            dy_r = recon[:, :, 1:, :] - recon[:, :, :-1, :]
            dy_x = xb[:, :, 1:, :] - xb[:, :, :-1, :]
            edge_loss = F.l1_loss(dx_r, dx_x) + F.l1_loss(dy_r, dy_x)
            recon_loss = F.l1_loss(recon, xb) + 0.5 * F.mse_loss(recon, xb) + 0.25 * edge_loss
            prior_reg = 1e-4 * (mu.pow(2).mean() + (F.softplus(raw_scale) - 0.8).pow(2).mean())
            loss = recon_loss + prior_reg
            opt_vae.zero_grad(set_to_none=True)
            loss.backward()
            opt_vae.step()
            sched_vae.step()
            with torch.no_grad():
                for k, v in model.vae.state_dict().items():
                    if v.is_floating_point():
                        ema_vae[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                    else:
                        ema_vae[k].copy_(v)
    model.vae.load_state_dict(ema_vae)

    model.vae.eval()
    with torch.no_grad():
        train_latents = model.encode_latents(train_imgs).detach()
    _, b_flow = _eval_image_gen(model, val_imgs, c_tok, c_pool, seed)

    model.unet.train()
    unet_steps = 18
    total_unet_steps = max(1, epochs) * unet_steps
    sched_unet = torch.optim.lr_scheduler.CosineAnnealingLR(opt_unet, T_max=total_unet_steps, eta_min=max(lr, 6e-4) * 0.1)
    for _ in range(max(1, epochs)):
        perm = torch.randperm(train_latents.shape[0], generator=rng)
        for step in range(unet_steps):
            start = (step * bs) % max(1, train_latents.shape[0] - bs + 1)
            idx = perm[start : start + bs]
            z1 = train_latents[idx]
            z0 = torch.randn_like(z1)
            t = torch.rand((z1.shape[0],), generator=rng)
            t_view = t.view(-1, 1, 1, 1)
            zt = (1.0 - t_view) * z0 + t_view * z1
            target_v = z1 - z0

            # Per-sample curriculum prompt conditioning (character / apparel / near / far scenery)
            btok_list = []
            bpool_list = []
            for sample_i in idx.tolist():
                pkey = train_prompt_keys[sample_i] if sample_i < len(train_prompt_keys) else "image"
                ptok, ppool = cached_prompts.get(pkey, (c_tok, c_pool))
                btok_list.append(ptok)
                bpool_list.append(ppool)
            btok = torch.cat(btok_list, dim=0).clone()
            bpool = torch.cat(bpool_list, dim=0).clone()
            drop = torch.rand((z1.shape[0],), generator=rng) < 0.1
            if bool(drop.any().item()):
                btok[drop] = 0.0
                bpool[drop] = 0.0

            pred_v = model.unet(zt, t, btok, bpool)
            loss = F.mse_loss(pred_v, target_v)
            opt_unet.zero_grad(set_to_none=True)
            loss.backward()
            opt_unet.step()
            sched_unet.step()

    a_recon, a_flow = _eval_image_gen(model, val_imgs, c_tok, c_pool, seed)

    # Pre-encode latents for downstream character_id & video_motion stages
    with torch.no_grad():
        char_tensors = [ct for _, ct in img_splits["char_train"]]
        char_latents = model.encode_latents(torch.stack(char_tensors, dim=0)).cpu() if char_tensors else torch.empty(0)
        motion_src = list(char_tensors) + list(img_splits["near_train"]) + list(img_splits["far_train"])
        motion_train_imgs = torch.stack(motion_src, dim=0)
        motion_val_imgs = torch.stack(list(img_splits["far_val"]) + [img_splits["fashion_val_imgs"][0]], dim=0)

        def _make_pan_seqs(imgs: torch.Tensor, num_frames: int = 5) -> torch.Tensor:
            seqs: list[torch.Tensor] = []
            for img in imgs:
                frames: list[torch.Tensor] = []
                for f_idx in range(num_frames):
                    dx = 0.08 * (f_idx / max(1, num_frames - 1) - 0.5)
                    theta = torch.tensor([[[1.0, 0.0, dx], [0.0, 1.0, 0.0]]], dtype=img.dtype)
                    grid = F.affine_grid(theta, size=[1, 3, 64, 64], align_corners=False)
                    warped = F.grid_sample(img.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)
                    frames.append(model.encode_latents(warped).squeeze(0).cpu())
                seqs.append(torch.stack(frames, dim=0))
            return torch.stack(seqs, dim=0)

        cached_latents = {
            "char_latents": char_latents,
            "motion_train_seqs": _make_pan_seqs(motion_train_imgs),
            "motion_val_seqs": _make_pan_seqs(motion_val_imgs),
        }

    _save_pure_state_dict(model, out_path)
    del model, opt_vae, opt_unet, train_imgs, train_latents
    release_memory()
    return (
        {"image_vae_recon_mse": b_recon, "image_flow_mse": b_flow},
        {"image_vae_recon_mse": a_recon, "image_flow_mse": a_flow},
        cached_latents,
    )


def _augment_pair(img: torch.Tensor, seed_offset: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed_offset)
    jitter = 0.92 + 0.16 * torch.rand((1,), generator=g).item()
    noise = 0.02 * torch.randn(img.shape, generator=g)
    return (img * jitter + noise).clamp(0.0, 1.0)


def _eval_character_id(
    model: nn.Module,
    char_imgs: torch.Tensor,
    val_imgs: torch.Tensor,
    cond_tokens: torch.Tensor,
    cond_pooled: torch.Tensor,
    target_latents: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        anchor = char_imgs[0:1]
        pos = _augment_pair(char_imgs[0], 991).unsqueeze(0)
        neg = char_imgs[1:2] if char_imgs.shape[0] > 1 else val_imgs[0:1]
        cos_pos = model.cosine_similarity(anchor, pos).item()
        cos_neg = model.cosine_similarity(anchor, neg).item()
        margin = cos_pos - cos_neg

        _, ctok = model.encode_identity(char_imgs)
        _, delta_z = model.adapt(
            ctok,
            cond_tokens.expand(char_imgs.shape[0], -1, -1),
            cond_pooled.expand(char_imgs.shape[0], -1),
        )
        delta_mse = F.mse_loss(delta_z, target_latents).item() if target_latents.numel() > 0 else 0.0
    return round(float(margin), 6), round(float(delta_mse), 6)


def _train_character_id_stage(
    out_path: Path,
    img_splits: dict[str, Any],
    cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
    cached_latents: dict[str, torch.Tensor],
    seed: int,
    epochs: int,
    lr: float,
) -> tuple[dict[str, float], dict[str, float]]:
    torch.manual_seed(seed + 303)
    model = build_module("character_id")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    char_tensors = [ct for _, ct in img_splits["char_train"]]
    if len(char_tensors) < 2:
        char_tensors.append(img_splits["fashion_train_imgs"][0])
    char_imgs = torch.stack(char_tensors, dim=0)
    val_imgs = img_splits["fashion_val_imgs"][:2]

    # Build diverse exemplar pool (character PNGs + scenery + color-varied fashion + smooth RGB patterns)
    pool_gen = torch.Generator(device="cpu").manual_seed(seed + 305)
    other_exemplars: list[torch.Tensor] = []
    for nt in img_splits["near_train"]:
        other_exemplars.append(nt)
    for ft in img_splits["far_train"]:
        other_exemplars.append(ft)
    fashion_pool = img_splits["fashion_train_imgs"][:64]
    for f_idx in range(fashion_pool.shape[0]):
        if f_idx < 32:
            other_exemplars.append(fashion_pool[f_idx])
        else:
            tint = 0.40 + 0.80 * torch.rand((3, 1, 1), generator=pool_gen)
            other_exemplars.append((fashion_pool[f_idx] * tint).clamp(0.0, 1.0))
    for _ in range(32):
        low = torch.rand((1, 3, 16, 16), generator=pool_gen, dtype=torch.float32)
        canvas = F.interpolate(low, size=(64, 64), mode="bilinear", align_corners=False).squeeze(0)
        other_exemplars.append(canvas)
    other_stack = torch.stack(other_exemplars, dim=0)

    c_tok, c_pool = cached_prompts["char"]
    char_latents = cached_latents.get("char_latents", torch.empty(0))
    if char_latents.numel() == 0:
        char_latents = torch.zeros((char_imgs.shape[0], 8, 16, 16))

    b_margin, b_dmse = _eval_character_id(model, char_imgs, val_imgs, c_tok, c_pool, char_latents)

    model.train()
    rng = random.Random(seed + 303)
    aug_gen = torch.Generator(device="cpu").manual_seed(seed + 307)
    steps_per_epoch = 20
    other_count = 6

    for ep in range(max(1, epochs)):
        for step in range(steps_per_epoch):
            picked = rng.sample(range(other_stack.shape[0]), k=min(other_count, other_stack.shape[0]))
            fresh_low = torch.rand((4, 3, 16, 16), generator=aug_gen, dtype=torch.float32)
            fresh_canvases = F.interpolate(fresh_low, size=(64, 64), mode="bilinear", align_corners=False)
            if step % 2 == 0:
                batch_a = torch.cat([char_imgs, other_stack[picked], fresh_canvases], dim=0)
            else:
                batch_a = torch.cat([other_stack[picked], fresh_canvases], dim=0)
            b = batch_a.shape[0]

            pos_list: list[torch.Tensor] = []
            for bi in range(b):
                aug = _augment_pair(batch_a[bi], seed * 100 + ep * 97 + step * 13 + bi)
                if (step + bi) % 2 == 0:
                    dx = (torch.rand((1,), generator=aug_gen).item() - 0.5) * 0.06
                    dy = (torch.rand((1,), generator=aug_gen).item() - 0.5) * 0.06
                    theta = torch.tensor([[[1.0, 0.0, dx], [0.0, 1.0, dy]]], dtype=aug.dtype)
                    grid = F.affine_grid(theta, size=[1, 3, 64, 64], align_corners=False)
                    aug = F.grid_sample(
                        aug.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False
                    ).squeeze(0)
                pos_list.append(aug)
            batch_p = torch.stack(pos_list, dim=0)

            z_a, _ = model.encode_identity(batch_a)
            z_p, _ = model.encode_identity(batch_p)

            sim_ap = torch.matmul(z_a, z_p.T) / 0.25
            labels = torch.arange(b, device=z_a.device)
            loss_nce = 0.5 * (F.cross_entropy(sim_ap, labels) + F.cross_entropy(sim_ap.T, labels))
            loss_pos = (1.0 - (z_a * z_p).sum(dim=-1)).mean()

            z_all = torch.cat([z_a, z_p], dim=0)
            loss_center = z_all.mean(dim=0).pow(2).sum()
            sim_aa = torch.matmul(z_a, z_a.T)
            off_mask = 1.0 - torch.eye(b, device=z_a.device)
            loss_decorr = (sim_aa * off_mask).pow(2).sum() / max(1.0, float(off_mask.sum().item()))

            with torch.no_grad():
                _, ctok = model.encode_identity(char_imgs)
            _, delta_z = model.adapt(
                ctok,
                c_tok.expand(char_imgs.shape[0], -1, -1),
                c_pool.expand(char_imgs.shape[0], -1),
            )
            loss_adapt = F.l1_loss(delta_z, char_latents) + 0.5 * F.mse_loss(delta_z, char_latents)

            loss = loss_nce + 1.5 * loss_pos + 1.0 * loss_center + 5.0 * loss_decorr + loss_adapt
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    a_margin, a_dmse = _eval_character_id(model, char_imgs, val_imgs, c_tok, c_pool, char_latents)
    _save_pure_state_dict(model, out_path)
    del model, opt
    release_memory()
    return (
        {"char_cosine_margin": b_margin, "char_adapter_delta_mse": b_dmse},
        {"char_cosine_margin": a_margin, "char_adapter_delta_mse": a_dmse},
    )


def _eval_scenery(
    model: nn.Module,
    val_far_img: torch.Tensor,
    cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        f_tok, f_pool = cached_prompts["far"]
        n_tok, n_pool = cached_prompts["near"]
        out_far = model(f_tok, f_pool, scenery_mode_id="far", ref_image=val_far_img.unsqueeze(0))
        out_near = model(n_tok, n_pool, scenery_mode_id="near", ref_image=None)
        val_l1 = F.l1_loss(out_far["composite"], val_far_img.unsqueeze(0)).item()
        depth_gap = (out_near["depth"].mean() - out_far["depth"].mean()).item()
    return round(float(val_l1), 6), round(float(depth_gap), 6)


def _train_scenery_stage(
    out_path: Path,
    img_splits: dict[str, Any],
    cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
    seed: int,
    epochs: int,
    lr: float,
) -> tuple[dict[str, float], dict[str, float]]:
    torch.manual_seed(seed + 404)
    model = build_module("scenery_depth")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    near_imgs = img_splits["near_train"] or [img_splits["fashion_train_imgs"][0]]
    far_imgs = img_splits["far_train"] or [img_splits["fashion_train_imgs"][1]]
    val_far = img_splits["far_val"][0] if img_splits["far_val"] else far_imgs[0]

    b_l1, b_gap = _eval_scenery(model, val_far, cached_prompts)

    train_samples: list[tuple[torch.Tensor, str, float]] = []
    for im in near_imgs:
        train_samples.append((im, "near", 0.80))
    for im in far_imgs:
        train_samples.append((im, "far", 0.20))
    for i in range(4):
        train_samples.append((img_splits["fashion_train_imgs"][i], "custom", 0.50))

    model.train()
    rng = random.Random(seed + 404)
    steps_per_epoch = 12
    for ep in range(max(1, epochs)):
        for step in range(steps_per_epoch):
            img, mode_name, target_depth = train_samples[(ep * steps_per_epoch + step) % len(train_samples)]
            p_key = mode_name if mode_name in cached_prompts else "custom"
            tok, pool = cached_prompts[p_key]
            use_ref = (step % 2 == 0)
            ref = img.unsqueeze(0) if use_ref else None

            out = model(tok, pool, scenery_mode_id=mode_name, ref_image=ref)
            target_rgb = img.unsqueeze(0)
            comp_loss = F.l1_loss(out["composite"], target_rgb) + 0.5 * F.mse_loss(out["composite"], target_rgb)
            depth_target = torch.full_like(out["depth"], target_depth)
            depth_loss = F.mse_loss(out["depth"], depth_target)
            loss = comp_loss + 0.5 * depth_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    a_l1, a_gap = _eval_scenery(model, val_far, cached_prompts)
    _save_pure_state_dict(model, out_path)
    del model, opt
    release_memory()
    return (
        {"scenery_val_l1": b_l1, "scenery_near_far_depth_gap": b_gap},
        {"scenery_val_l1": a_l1, "scenery_near_far_depth_gap": a_gap},
    )


def _eval_video_motion(
    model: nn.Module,
    val_seqs: torch.Tensor,
    cond_pooled: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        b = val_seqs.shape[0]
        anchor = val_seqs[:, 0]
        char_id = F.normalize(torch.ones((b, 192)), p=2, dim=-1)
        c_pool = cond_pooled.expand(b, -1)
        noisy = val_seqs + 0.08 * torch.sin(torch.linspace(0.0, math.pi, val_seqs.shape[1])).view(1, -1, 1, 1, 1)
        pred_seq = model.forward_sequence(noisy, anchor, c_pool, char_id)
        seq_mse = F.mse_loss(pred_seq, val_seqs).item()

        interp_4x = model.interpolate(val_seqs[:, 0], val_seqs[:, -1], factor=4, cond_pooled=c_pool, char_id=char_id)
        interp_mse = F.mse_loss(interp_4x, val_seqs).item()
    return round(float(seq_mse), 6), round(float(interp_mse), 6)


def _train_video_motion_stage(
    out_path: Path,
    cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
    cached_latents: dict[str, torch.Tensor],
    seed: int,
    epochs: int,
    lr: float,
) -> tuple[dict[str, float], dict[str, float]]:
    torch.manual_seed(seed + 505)
    model = build_module("video_motion")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_seqs = cached_latents.get("motion_train_seqs")
    val_seqs = cached_latents.get("motion_val_seqs")
    if train_seqs is None or train_seqs.numel() == 0:
        g = torch.Generator(device="cpu").manual_seed(seed + 506)
        base = torch.randn((4, 1, 8, 16, 16), generator=g)
        shift = torch.linspace(0.0, 0.25, 5).view(1, 5, 1, 1, 1)
        train_seqs = base + shift
        val_seqs = base[:2] + shift

    _, c_pool = cached_prompts["video"]
    b_seq_mse, b_int_mse = _eval_video_motion(model, val_seqs, c_pool)

    model.train()
    rng = torch.Generator(device="cpu").manual_seed(seed + 507)
    steps_per_epoch = 10
    for _ in range(max(1, epochs)):
        for _ in range(steps_per_epoch):
            idx = torch.randint(0, train_seqs.shape[0], (min(2, train_seqs.shape[0]),), generator=rng)
            target_seq = train_seqs[idx]
            b = target_seq.shape[0]
            anchor = target_seq[:, 0]
            noisy = target_seq + 0.08 * torch.randn(target_seq.shape, generator=rng)
            char_id = F.normalize(torch.ones((b, 192)), p=2, dim=-1)
            pred = model.forward_sequence(noisy, anchor, c_pool.expand(b, -1), char_id)

            recon_loss = F.l1_loss(pred, target_seq) + 0.5 * F.mse_loss(pred, target_seq)
            smooth_loss = F.l1_loss(pred[:, 1:] - pred[:, :-1], target_seq[:, 1:] - target_seq[:, :-1])
            loss = recon_loss + 0.5 * smooth_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    a_seq_mse, a_int_mse = _eval_video_motion(model, val_seqs, c_pool)
    _save_pure_state_dict(model, out_path)
    del model, opt
    release_memory()
    return (
        {"video_motion_seq_mse": b_seq_mse, "video_interp_4x_mse": b_int_mse},
        {"video_motion_seq_mse": a_seq_mse, "video_interp_4x_mse": a_int_mse},
    )


def _multires_stft_loss(pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
    total = torch.tensor(0.0, device=pred_wav.device, dtype=pred_wav.dtype)
    p = pred_wav.squeeze(1)
    t = target_wav.squeeze(1)
    for n_fft in (256, 512, 1024):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=p.device, dtype=p.dtype)
        sp = torch.stft(p, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        st = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        total = total + F.l1_loss(sp, st) + 0.25 * F.l1_loss(torch.log(sp + 1e-5), torch.log(st + 1e-5))
    return total / 3.0


def _eval_music_audio(
    model: nn.Module,
    val_items: list[dict[str, Any]],
    holdout_mel: torch.Tensor,
    cond_tokens: torch.Tensor,
    cond_pooled: torch.Tensor,
    seed: int,
) -> tuple[float, float]:
    model.eval()
    item = val_items[0]
    crop_frames = min(48, item["mel"].shape[-1], holdout_mel.shape[-1])
    target_mel_val = holdout_mel[:, :crop_frames].unsqueeze(0)
    target_mel_fx = item["mel"][:, :crop_frames].unsqueeze(0)
    target_wav = item["wave"][:, : crop_frames * 256].unsqueeze(0)

    gen = torch.Generator(device="cpu").manual_seed(seed + 888)
    with torch.no_grad():
        noise = torch.randn((1, 32, crop_frames), generator=gen)
        pred_mel = model.mel_gen(noise, cond_tokens, cond_pooled, bpm=120.0)
        mel_l1 = F.l1_loss(pred_mel, target_mel_val).item()

        pred_wav = model.vocoder(target_mel_fx, generator=gen)
        stft_loss = _multires_stft_loss(pred_wav, target_wav).item()
    return round(float(mel_l1), 6), round(float(stft_loss), 6)


def _train_music_audio_stage(
    out_path: Path,
    audio_splits: dict[str, list[dict[str, Any]]],
    cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
    seed: int,
    epochs: int,
    lr: float,
) -> tuple[dict[str, float], dict[str, float]]:
    torch.manual_seed(seed + 606)
    model = build_module("music_audio")
    opt_mel = torch.optim.AdamW(model.mel_gen.parameters(), lr=max(lr, 1e-3), weight_decay=1e-4)
    opt_voc = torch.optim.AdamW(model.vocoder.parameters(), lr=lr, weight_decay=1e-4)

    train_items = audio_splits["train"]
    val_items = audio_splits["val"] or train_items[:1]
    c_tok, c_pool = cached_prompts["music"]

    crop_frames = 48
    crop_samples = crop_frames * 256
    # Hold out trailing crop_frames of first train stem strictly for MelGenerator validation
    holdout_mel = train_items[0]["mel"][:, -crop_frames:]
    b_mel_l1, b_stft = _eval_music_audio(model, val_items, holdout_mel, c_tok, c_pool, seed)

    rng = random.Random(seed + 606)
    gen = torch.Generator(device="cpu").manual_seed(seed + 607)

    model.train()
    steps_per_epoch = 10
    for _ in range(max(1, epochs)):
        for _ in range(steps_per_epoch):
            mel_batch: list[torch.Tensor] = []
            wav_batch: list[torch.Tensor] = []
            for _ in range(2):
                item_idx = rng.randrange(len(train_items))
                item = train_items[item_idx]
                usable_frames = item["mel"].shape[-1] - (crop_frames if item_idx == 0 else 0)
                max_f = max(0, usable_frames - crop_frames)
                f0 = rng.randint(0, max_f) if max_f > 0 else 0
                mel_crop = item["mel"][:, f0 : f0 + crop_frames]
                if mel_crop.shape[-1] < crop_frames:
                    mel_crop = F.pad(mel_crop, (0, crop_frames - mel_crop.shape[-1]))
                s0 = f0 * 256
                wav_crop = item["wave"][:, s0 : s0 + crop_samples]
                if wav_crop.shape[-1] < crop_samples:
                    wav_crop = F.pad(wav_crop, (0, crop_samples - wav_crop.shape[-1]))
                mel_batch.append(mel_crop)
                wav_batch.append(wav_crop)

            target_mel = torch.stack(mel_batch, dim=0)
            target_wav = torch.stack(wav_batch, dim=0)
            b = target_mel.shape[0]

            noise = torch.randn((b, 32, crop_frames), generator=gen)
            pred_mel = model.mel_gen(noise, c_tok.expand(b, -1, -1), c_pool.expand(b, -1), bpm=120.0)
            loss_mel = F.l1_loss(pred_mel, target_mel) + 0.3 * F.l1_loss(
                pred_mel[:, :, 1:] - pred_mel[:, :, :-1],
                target_mel[:, :, 1:] - target_mel[:, :, :-1],
            )
            opt_mel.zero_grad(set_to_none=True)
            loss_mel.backward()
            opt_mel.step()

            pred_wav = model.vocoder(target_mel, generator=gen)
            loss_voc = F.l1_loss(pred_wav, target_wav) + _multires_stft_loss(pred_wav, target_wav)
            opt_voc.zero_grad(set_to_none=True)
            loss_voc.backward()
            opt_voc.step()

    a_mel_l1, a_stft = _eval_music_audio(model, val_items, holdout_mel, c_tok, c_pool, seed)
    _save_pure_state_dict(model, out_path)
    del model, opt_mel, opt_voc
    release_memory()
    return (
        {"audio_mel_l1": b_mel_l1, "audio_vocoder_stft_loss": b_stft},
        {"audio_mel_l1": a_mel_l1, "audio_vocoder_stft_loss": a_stft},
    )


def _parse_modules_arg(modules: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(modules, str):
        raw = modules.strip().lower()
        if raw == "all":
            return DEFAULT_MODULE_ORDER
        chosen = [m.strip() for m in raw.split(",") if m.strip()]
    else:
        chosen = [str(m).strip() for m in modules if str(m).strip()]

    unknown = [m for m in chosen if m not in MODULE_SPECS]
    if unknown:
        raise ValueError(f"Unknown training module(s): {unknown}. Valid: {list(MODULE_SPECS)}")
    if not chosen:
        raise ValueError("At least one module must be selected for training")
    ordered = [m for m in DEFAULT_MODULE_ORDER if m in set(chosen)]
    return tuple(ordered)


def run_scratch_training(
    data_dir: Path | str = "data/processed/v1",
    modules: str | Sequence[str] = "all",
    seed: int = 42,
    epochs: int = 2,
    out_version: str = "v1",
    parent_version: str | None = None,
    init_mode: str = "scratch",
    batch_size: int = 2,
    lr: float = 3e-4,
    promote: bool = False,
    pretrained_checkpoint: Path | str | None = None,
    config: StudioConfig | None = None,
) -> dict[str, Any]:
    """Execute strict offline scratch training sequentially across selected modules."""
    if str(init_mode).strip().lower() != "scratch":
        raise ValueError(
            f"Scratch training enforces init_mode='scratch'; rejected init_mode={init_mode!r}"
        )
    if pretrained_checkpoint is not None:
        raise ValueError("Pretrained checkpoint loading is strictly forbidden in scratch training.")
    if (
        not isinstance(out_version, str)
        or not re.fullmatch(r"[A-Za-z0-9._-]+", out_version)
        or ".." in out_version
        or out_version in (".", "..")
    ):
        raise ValueError(
            f"Invalid out_version {out_version!r}: must match ^[A-Za-z0-9._-]+$ without '..' or path separators."
        )

    cfg = config or load_config()
    root = cfg.repo_root or find_repo_root()
    registry_path = cfg.resolve_path("registry")
    existing_registry = load_registry(registry_path)
    existing_versions = {str(v.get("version")) for v in existing_registry.get("versions", [])}
    if out_version in existing_versions:
        raise ManifestError(
            f"Duplicate version '{out_version}' already exists in registry ({registry_path}); refusing to overwrite."
        )

    resolved_data = Path(data_dir)
    if not resolved_data.is_absolute():
        resolved_data = (root / resolved_data).resolve()

    selected = _parse_modules_arg(modules)
    t_start = time.perf_counter()

    with offline_context(allow_loopback=cfg.runtime.allow_loopback):
        if not is_offline_mode():
            raise RuntimeError("OFFLINE_MODE=1 must be active during scratch training")

        configure_runtime(
            num_threads=cfg.runtime.num_threads,
            interop_threads=cfg.runtime.interop_threads,
            seed=int(seed),
            deterministic=True,
        )
        fingerprint = verify_processed_dataset(resolved_data)
        dataset_sha256 = str(fingerprint["dataset_sha256"])

        versions_root = cfg.resolve_path("versions_dir").resolve()
        version_dir = (versions_root / out_version).resolve()
        version_dir.relative_to(versions_root)
        version_dir.mkdir(parents=True, exist_ok=True)

        img_splits = _load_image_splits(resolved_data)
        audio_splits = _load_audio_splits_22k(resolved_data)

        before_metrics: dict[str, float] = {}
        after_metrics: dict[str, float] = {}
        cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        cached_latents: dict[str, torch.Tensor] = {}

        if "cond_vocab" in selected:
            b_m, a_m, cached_prompts = _train_cond_vocab_stage(
                version_dir / MODULE_SPECS["cond_vocab"].filename,
                seed=int(seed),
                epochs=int(epochs),
                lr=float(lr),
            )
            before_metrics.update(b_m)
            after_metrics.update(a_m)
        else:
            # Deterministic offline conditioning vectors for partial-module runs
            torch.manual_seed(int(seed) + 101)
            cond_tmp = build_module("cond_vocab")
            cond_tmp.eval()
            with torch.no_grad():
                for key, txt, mod, scn in (
                    ("image", "fashion clothing item clean product view", "image", "none"),
                    ("char", "portrait character front face studio lighting", "character", "none"),
                    ("near", "near forest path mossy rocks leaves closeup", "scenery", "near"),
                    ("far", "far mountain valley sunset horizon landscape", "scenery", "far"),
                    ("custom", "custom scenic artistic landscape backdrop", "scenery", "custom"),
                    ("video", "smooth video motion camera pan character", "video", "mid"),
                    ("music", "calm acoustic guitar melody warm rhythm", "music", "none"),
                ):
                    t_v, p_v = cond_tmp.encode_prompts(txt, modality=mod, scenery=scn)
                    cached_prompts[key] = (t_v.detach().cpu(), p_v.detach().cpu())
            del cond_tmp
            release_memory()

        check_memory_headroom(cfg.runtime.min_free_ram_warn_mb, cfg.runtime.max_process_ram_mb)

        if "image_gen" in selected:
            b_m, a_m, cached_latents = _train_image_gen_stage(
                version_dir / MODULE_SPECS["image_gen"].filename,
                img_splits=img_splits,
                cached_prompts=cached_prompts,
                seed=int(seed),
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
            )
            before_metrics.update(b_m)
            after_metrics.update(a_m)

        if "character_id" in selected:
            b_m, a_m = _train_character_id_stage(
                version_dir / MODULE_SPECS["character_id"].filename,
                img_splits=img_splits,
                cached_prompts=cached_prompts,
                cached_latents=cached_latents,
                seed=int(seed),
                epochs=int(epochs),
                lr=float(lr),
            )
            before_metrics.update(b_m)
            after_metrics.update(a_m)

        if "scenery_depth" in selected:
            b_m, a_m = _train_scenery_stage(
                version_dir / MODULE_SPECS["scenery_depth"].filename,
                img_splits=img_splits,
                cached_prompts=cached_prompts,
                seed=int(seed),
                epochs=int(epochs),
                lr=float(lr),
            )
            before_metrics.update(b_m)
            after_metrics.update(a_m)

        if "video_motion" in selected:
            b_m, a_m = _train_video_motion_stage(
                version_dir / MODULE_SPECS["video_motion"].filename,
                cached_prompts=cached_prompts,
                cached_latents=cached_latents,
                seed=int(seed),
                epochs=int(epochs),
                lr=float(lr),
            )
            before_metrics.update(b_m)
            after_metrics.update(a_m)

        if "music_audio" in selected:
            b_m, a_m = _train_music_audio_stage(
                version_dir / MODULE_SPECS["music_audio"].filename,
                audio_splits=audio_splits,
                cached_prompts=cached_prompts,
                seed=int(seed),
                epochs=int(epochs),
                lr=float(lr),
            )
            before_metrics.update(b_m)
            after_metrics.update(a_m)

        wall_time_sec = time.perf_counter() - t_start
        snap = get_memory_snapshot()

        summary = evaluate_and_register(
            version=out_version,
            version_dir=version_dir,
            seed=int(seed),
            epochs=int(epochs),
            dataset_sha256=dataset_sha256,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
            wall_time_sec=wall_time_sec,
            peak_rss_mb=snap.process_peak_rss_mb,
            parent_version=parent_version,
            promote=bool(promote),
            cfg=cfg,
        )
        summary["modules_trained"] = list(selected)
        summary["offline_mode"] = is_offline_mode()
        return summary
