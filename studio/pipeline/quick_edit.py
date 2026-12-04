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
