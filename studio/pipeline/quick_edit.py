"""Offline prompt-guided iterative image editor (Before/After + multi-turn editing)."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from studio.core.config import StudioConfig, load_config


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _apply_instruction_edit(img: Image.Image, instruction: str, style_preset: str) -> Image.Image:
    """Apply deterministic, offline, lightweight PIL + NumPy visual edits guided by instruction & preset."""
    out = img.convert("RGB")
    text = f"{instruction} {style_preset}".lower()

    if any(k in text for k in ("sharp", "sắc nét", "2x", "upscale", "rõ nét")):
        w, h = out.size
        out = out.resize((min(w * 2, 1024), min(h * 2, 1024)), Image.Resampling.LANCZOS)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.5, percent=135, threshold=2))

    if any(k in text for k in ("warm", "ấm", "hoàng hôn", "sunset", "cinematic", "điện ảnh")):
        arr = np.asarray(out, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * 1.12 + 8.0, 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * 1.03 + 2.0, 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * 0.90, 0, 255)
        out = Image.fromarray(arr.astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(1.12)

    elif any(k in text for k in ("cool", "lạnh", "đêm", "night", "xanh")):
        arr = np.asarray(out, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * 0.88, 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * 0.98 + 2.0, 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * 1.15 + 10.0, 0, 255)
        out = Image.fromarray(arr.astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(1.08)

    elif any(k in text for k in ("vibrant", "rực rỡ", "pop", "tươi", "vui", "happy")):
        out = ImageEnhance.Color(out).enhance(1.35)
        out = ImageEnhance.Brightness(out).enhance(1.06)
        out = ImageEnhance.Contrast(out).enhance(1.08)

    elif any(k in text for k in ("pastel", "nhẹ nhàng", "soft", "mơ màng")):
        out = ImageEnhance.Color(out).enhance(0.85)
        out = ImageEnhance.Brightness(out).enhance(1.08)
        out = ImageEnhance.Contrast(out).enhance(0.92)

    elif any(k in text for k in ("bw", "đen trắng", "monochrome", "classic")):
        out = ImageEnhance.Color(out).enhance(0.0)
        out = ImageEnhance.Contrast(out).enhance(1.18)

    else:
        # Subtle clean enhancement when custom prompt doesn't match a color keyword
        out = ImageEnhance.Contrast(out).enhance(1.06)
        out = ImageEnhance.Sharpness(out).enhance(1.15)

    return out


def run_quick_image_edit(
    source_image: Path | str,
    instruction: str = "",
    style_preset: str = "cinematic_warm",
    out_dir: Path | str | None = None,
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    """Run one iterative offline edit turn on source_image and save the edited result."""
    if cfg is None:
        cfg = load_config()
    src = Path(source_image)
    if not src.is_file():
        raise FileNotFoundError(f"Source image not found: {src}")

    target_dir = Path(out_dir) if out_dir is not None else (cfg.resolve_path("projects_dir") / "quick_edits")
    target_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as im:
        edited = _apply_instruction_edit(im, instruction=instruction, style_preset=style_preset)

    stamp = int(time.time() * 1000)
    out_file = target_dir / f"edit_{stamp}.png"
    edited.save(out_file, format="PNG")

    return {
        "ok": True,
        "source_path": str(src),
        "output_path": str(out_file),
        "width": edited.width,
        "height": edited.height,
        "instruction": instruction,
        "style_preset": style_preset,
        "sha256": _sha256_file(out_file),
    }


def compose_character_and_scenery(
    character_image: Path | str,
    scenery_image: Path | str,
    depth: str = "mid",
    match_lighting: bool = True,
    out_dir: Path | str | None = None,
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    """Offline character + scenery compositor with depth scaling (near/mid/far) and lighting harmonization."""
    if cfg is None:
        cfg = load_config()
    char_p = Path(character_image)
    scen_p = Path(scenery_image)
    if not char_p.is_file():
        raise FileNotFoundError(f"Character image not found: {char_p}")
    if not scen_p.is_file():
        raise FileNotFoundError(f"Scenery image not found: {scen_p}")

    target_dir = Path(out_dir) if out_dir is not None else (cfg.resolve_path("projects_dir") / "composed")
    target_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(scen_p) as bg_raw, Image.open(char_p) as fg_raw:
        bg = bg_raw.convert("RGB")
        fg = fg_raw.convert("RGB")

        # Cap max dimension to 768px for fast lightweight CPU performance
        max_dim = 768
        if max(bg.size) > max_dim:
            bg.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        bw, bh = bg.size

        depth_norm = (depth or "mid").strip().lower()
        if depth_norm == "near":
            scale_h = 0.68
            bg = bg.filter(ImageFilter.GaussianBlur(radius=1.6))
        elif depth_norm == "far":
            scale_h = 0.30
        else:
            depth_norm = "mid"
            scale_h = 0.48

        target_fh = max(32, int(bh * scale_h))
        aspect = fg.width / max(1, fg.height)
        target_fw = max(32, min(int(bw * 0.75), int(target_fh * aspect)))
        fg = fg.resize((target_fw, target_fh), Image.Resampling.LANCZOS)

        if match_lighting:
            bg_arr = np.asarray(bg, dtype=np.float32)
            fg_arr = np.asarray(fg, dtype=np.float32)
            bg_mean = bg_arr.mean(axis=(0, 1))
            fg_mean = np.maximum(fg_arr.mean(axis=(0, 1)), 1.0)
            gain = np.clip(0.65 + 0.35 * (bg_mean / fg_mean), 0.75, 1.30)
            fg = Image.fromarray(np.clip(fg_arr * gain, 0, 255).astype(np.uint8))

        # Soft elliptical alpha mask so foreground blends cleanly into scenery
        yy, xx = np.ogrid[:target_fh, :target_fw]
        cy, cx = target_fh / 2.0, target_fw / 2.0
        dist = ((yy - cy) / max(1.0, cy)) ** 2 + ((xx - cx) / max(1.0, cx)) ** 2
        alpha = np.clip((1.0 - dist) * 2.2, 0.0, 1.0)
        mask = Image.fromarray((alpha * 255).astype(np.uint8), mode="L")

        composed = bg.copy()
        paste_x = (bw - target_fw) // 2
        paste_y = max(0, bh - target_fh - int(bh * 0.04))
        composed.paste(fg, (paste_x, paste_y), mask)

    stamp = int(time.time() * 1000)
    out_file = target_dir / f"composed_{depth_norm}_{stamp}.png"
    composed.save(out_file, format="PNG")

    return {
        "ok": True,
        "character_path": str(char_p),
        "scenery_path": str(scen_p),
        "output_path": str(out_file),
        "depth": depth_norm,
        "match_lighting": bool(match_lighting),
        "width": composed.width,
        "height": composed.height,
        "sha256": _sha256_file(out_file),
    }
