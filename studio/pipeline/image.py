"""Dual-mode Image Pipeline (F7): generate (prompt/character/scenery) and input (restyle/blend/extract-char/upscale)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from studio.core.config import StudioConfig, load_config
from studio.core.hardware import configure_runtime, get_memory_snapshot
from studio.core.manifest import sha256_file
from studio.core.offline import offline_context
from studio.models.registry import ModelManager

_VALID_SCENERY = ("none", "near", "mid", "far", "custom")
_VALID_ACTIONS = ("restyle", "blend", "extract-char", "upscale")


class ImagePipelineError(ValueError):
    """Raised when image pipeline inputs or parameters are invalid."""


def _load_image_tensor_64(path: Path) -> tuple[torch.Tensor, tuple[int, int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    with Image.open(path) as im:
        im.load()
        orig_size = im.size
        rgb = im.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor, orig_size


def _tensor_to_pil(tensor_13hw: torch.Tensor) -> Image.Image:
    t = tensor_13hw.detach().cpu().clamp(0.0, 1.0).squeeze(0)
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _save_pil_atomic(img: Image.Image, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp.png")
    try:
        img.convert("RGB").save(tmp, format="PNG")
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return sha256_file(dest)


def _resize_pil_if_needed(
    img: Image.Image,
    width: int | None,
    height: int | None,
    upscale_factor: int = 1,
    sharpen: bool = False,
) -> Image.Image:
    cur_w, cur_h = img.size
    if width is not None and height is not None:
        target_size = (max(1, int(width)), max(1, int(height)))
    elif width is not None:
        w_val = max(1, int(width))
        h_val = max(1, int(round(cur_h * (w_val / float(max(1, cur_w))))))
        target_size = (w_val, h_val)
    elif height is not None:
        h_val = max(1, int(height))
        w_val = max(1, int(round(cur_w * (h_val / float(max(1, cur_h))))))
        target_size = (w_val, h_val)
    elif upscale_factor > 1:
        target_size = (cur_w * int(upscale_factor), cur_h * int(upscale_factor))
    else:
        target_size = (cur_w, cur_h)

    out = img.convert("RGB")
    if target_size != out.size:
        out = out.resize(target_size, Image.Resampling.LANCZOS)
    if sharpen:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=115, threshold=2))
    return out


from dataclasses import dataclass


@dataclass
class _ImageRunOpts:
    prompt: str
    character_ref: Path | str | None
    character_seed: int | None
    scenery: str
    scenery_text: str
    count: int
    strength: float
    steps: int
    guidance_scale: float
    seed: int
    width: int | None
    height: int | None
    upscale_factor: int
    out_dir: Path


def run_image_pipeline(
    mode: str = "generate",
    prompt: str = "",
    *,
    input_paths: Sequence[Path | str] | None = None,
    character_ref: Path | str | None = None,
    character_seed: int | None = None,
    scenery: str = "none",
    scenery_text: str = "",
    count: int = 1,
    action: str = "restyle",
    strength: float = 0.75,
    steps: int = 12,
    guidance_scale: float = 2.0,
    seed: int = 42,
    width: int | None = None,
    height: int | None = None,
    upscale_factor: int = 1,
    out_dir: Path | str | None = None,
    manager: ModelManager | None = None,
    config: StudioConfig | None = None,
) -> dict[str, Any]:
    """Run F7 dual-mode image pipeline using sequential ModelManager stages."""
    cfg = config or load_config()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("generate", "input"):
        raise ImagePipelineError(f"Invalid image mode '{mode}'. Expected 'generate' or 'input'.")

    scenery_norm = str(scenery or "none").strip().lower()
    if scenery_norm not in _VALID_SCENERY:
        raise ImagePipelineError(f"Invalid scenery '{scenery}'. Expected one of {_VALID_SCENERY}.")

    action_norm = str(action or "restyle").strip().lower()
    if mode_norm == "input" and action_norm not in _VALID_ACTIONS:
        raise ImagePipelineError(f"Invalid input action '{action}'. Expected one of {_VALID_ACTIONS}.")

    raw_inputs: list[Path | str] = []
    if mode_norm == "input":
        raw_inputs = list(input_paths or [])
        if not raw_inputs:
            raise ImagePipelineError("input_paths must be non-empty when mode='input'.")
        for raw_p in raw_inputs:
            if not str(raw_p).strip():
                raise ImagePipelineError("input_paths must not contain empty or whitespace-only paths.")

    target_out = Path(out_dir) if out_dir is not None else (cfg.resolve_path("projects_dir") / "image_outputs")
    target_out.mkdir(parents=True, exist_ok=True)

    mgr = manager or ModelManager(
        max_loaded=2,
        lazy_unload=cfg.runtime.lazy_unload_models,
        verify_manifest=True,
        config=cfg,
    )

    opts = _ImageRunOpts(
        prompt=prompt or "studio portrait",
        character_ref=character_ref,
        character_seed=character_seed,
        scenery=scenery_norm,
        scenery_text=scenery_text,
        count=max(1, int(count)),
        strength=float(strength),
        steps=int(steps),
        guidance_scale=float(guidance_scale),
        seed=int(seed),
        width=width,
        height=height,
        upscale_factor=int(upscale_factor),
        out_dir=target_out,
    )

    with offline_context(allow_loopback=cfg.runtime.allow_loopback):
        configure_runtime(
            num_threads=cfg.runtime.num_threads,
            interop_threads=cfg.runtime.interop_threads,
            seed=int(seed),
            deterministic=True,
        )

        if mode_norm == "generate":
            return _run_generate(mgr, opts)

        paths = [Path(p) for p in raw_inputs]
        for p in paths:
            if not p.is_file():
                raise ImagePipelineError(f"Input image file does not exist: {p}")

        opts.prompt = prompt
        return _run_input(mgr, paths, action_norm, opts)


def load_character_embedding_json(ref_path: Path, expected_dim: int = 192, num_tokens: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Load saved character_embedding.json into normalized z_id (1, D) and char_tokens (1, T, D)."""
    try:
        raw = json.loads(ref_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImagePipelineError(f"Invalid character embedding JSON '{ref_path}': {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("z_id"), list):
        raise ImagePipelineError(f"Character embedding JSON missing 'z_id' list: {ref_path}")
    z_list = raw["z_id"]
    if len(z_list) != expected_dim or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)) for v in z_list
    ):
        raise ImagePipelineError(f"Character embedding 'z_id' must contain {expected_dim} finite numbers: {ref_path}")
    z_id = F.normalize(torch.tensor(z_list, dtype=torch.float32).unsqueeze(0), p=2, dim=-1)

    raw_tokens = raw.get("char_tokens")
    if isinstance(raw_tokens, list) and len(raw_tokens) == num_tokens:
        valid_toks = all(
            isinstance(row, list)
            and len(row) == expected_dim
            and all(not isinstance(v, bool) and isinstance(v, (int, float)) and np.isfinite(float(v)) for v in row)
            for row in raw_tokens
        )
        if not valid_toks:
            raise ImagePipelineError(f"Invalid 'char_tokens' shape or values in {ref_path}")
        char_tokens = torch.tensor(raw_tokens, dtype=torch.float32).unsqueeze(0)
    else:
        char_tokens = z_id.unsqueeze(1).expand(-1, num_tokens, -1).contiguous()
    return z_id, char_tokens


def _encode_character_stage(
    mgr: ModelManager,
    character_ref: Path | str | None,
    character_seed: int | None,
    cond_tokens: torch.Tensor,
    cond_pooled: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if character_ref is None and character_seed is None:
        return None, None, None

    with mgr.acquire("character_id") as (char_mod,):
        with torch.no_grad():
            if character_ref is not None:
                ref_str = str(character_ref)
                ref_path = Path(ref_str)
                if ref_path.is_file():
                    if ref_path.suffix.lower() == ".json":
                        z_id, char_tokens = load_character_embedding_json(ref_path)
                    else:
                        ref_t, _ = _load_image_tensor_64(ref_path)
                        z_id, char_tokens = char_mod.encode_identity(ref_t)
                elif ref_str.lstrip("-").isdigit():
                    z_id, char_tokens = char_mod.identity_from_seed(int(ref_str))
                else:
                    raise ImagePipelineError(f"Character reference not found: {character_ref}")
            else:
                z_id, char_tokens = char_mod.identity_from_seed(int(character_seed))

            adapted_tokens, delta_z = char_mod.adapt(char_tokens, cond_tokens, cond_pooled)
            return z_id.cpu(), adapted_tokens.cpu(), delta_z.cpu()


def _run_generate(mgr: ModelManager, opts: _ImageRunOpts) -> dict[str, Any]:
    prompt = opts.prompt
    character_ref = opts.character_ref
    character_seed = opts.character_seed
    scenery = opts.scenery
    scenery_text = opts.scenery_text
    count = opts.count
    strength = opts.strength
    steps = opts.steps
    guidance_scale = opts.guidance_scale
    seed = opts.seed
    width = opts.width
    height = opts.height
    upscale_factor = opts.upscale_factor
    out_dir = opts.out_dir
    with mgr.acquire("cond_vocab") as (cond_mod,):
        with torch.no_grad():
            cond_tokens, cond_pooled = cond_mod.encode_prompts(
                prompt,
                modality="image",
                scenery=scenery,
            )
            cond_tokens = cond_tokens.cpu()
            cond_pooled = cond_pooled.cpu()

            scn_tokens = None
            scn_pooled = None
            if scenery != "none":
                scn_prompt = scenery_text.strip() or f"{scenery} {prompt}"
                st, sp = cond_mod.encode_prompts(scn_prompt, modality="scenery", scenery=scenery)
                scn_tokens = st.cpu()
                scn_pooled = sp.cpu()

    z_id, adapted_char_tokens, char_delta_z = _encode_character_stage(
        mgr=mgr,
        character_ref=character_ref,
        character_seed=character_seed,
        cond_tokens=cond_tokens,
        cond_pooled=cond_pooled,
    )

    scn_composite: torch.Tensor | None = None
    scn_depth_mean: float | None = None
    if scenery != "none" and scn_tokens is not None and scn_pooled is not None:
        with mgr.acquire("scenery_depth") as (scn_mod,):
            with torch.no_grad():
                scn_out = scn_mod(scn_tokens, scn_pooled, scenery_mode_id=scenery)
                scn_composite = scn_out["composite"].cpu()
                scn_depth_mean = round(float(scn_out["depth"].mean().item()), 6)

    outputs: list[dict[str, Any]] = []
    with mgr.acquire("image_gen") as (img_mod,):
        with torch.no_grad():
            init_latent = img_mod.encode_latents(scn_composite) if scn_composite is not None else None
            eff_strength = min(float(strength), 0.80) if init_latent is not None else 1.0

            for idx in range(count):
                gen = torch.Generator(device="cpu").manual_seed(seed + idx)
                sample_t = img_mod.sample(
                    cond_tokens=cond_tokens,
                    cond_pooled=cond_pooled,
                    num_steps=steps,
                    guidance_scale=guidance_scale,
                    char_tokens=adapted_char_tokens,
                    char_delta_z=char_delta_z,
                    init_latent=init_latent,
                    strength=eff_strength,
                    generator=gen,
                )
                pil_img = _tensor_to_pil(sample_t)
                pil_img = _resize_pil_if_needed(
                    pil_img,
                    width=width,
                    height=height,
                    upscale_factor=upscale_factor,
                    sharpen=(
                        upscale_factor > 1
                        or (width is not None and int(width) > 64)
                        or (height is not None and int(height) > 64)
                    ),
                )
                out_file = out_dir / f"image_{idx + 1:04d}.png"
                digest = _save_pil_atomic(pil_img, out_file)
                outputs.append(
                    {
                        "index": idx + 1,
                        "path": str(out_file),
                        "width": pil_img.size[0],
                        "height": pil_img.size[1],
                        "sha256": digest,
                    }
                )

    snap = get_memory_snapshot()
    manifest_payload = {
        "ok": True,
        "mode": "generate",
        "prompt": prompt,
        "scenery": scenery,
        "scenery_text": scenery_text,
        "scenery_depth_mean": scn_depth_mean,
        "character_locked": z_id is not None,
        "count": len(outputs),
        "outputs": outputs,
        "output_paths": [o["path"] for o in outputs],
        "peak_rss_mb": snap.process_peak_rss_mb,
    }
    manifest_path = _atomic_write_json(out_dir / "image_manifest.json", manifest_payload)
    manifest_payload["manifest_path"] = str(manifest_path)
    return manifest_payload


def _run_input(
    mgr: ModelManager,
    paths: list[Path],
    action: str,
    opts: _ImageRunOpts,
) -> dict[str, Any]:
    prompt = opts.prompt
    character_ref = opts.character_ref
    character_seed = opts.character_seed
    scenery = opts.scenery
    scenery_text = opts.scenery_text
    strength = opts.strength
    steps = opts.steps
    guidance_scale = opts.guidance_scale
    seed = opts.seed
    width = opts.width
    height = opts.height
    upscale_factor = opts.upscale_factor
    out_dir = opts.out_dir
    if action == "extract-char":
        z_list: list[torch.Tensor] = []
        tok_list: list[torch.Tensor] = []
        per_image: list[dict[str, Any]] = []
        with mgr.acquire("character_id") as (char_mod,):
            with torch.no_grad():
                for idx, p in enumerate(paths):
                    t_img, orig_sz = _load_image_tensor_64(p)
                    z_id, c_tokens = char_mod.encode_identity(t_img)
                    z_list.append(z_id.cpu())
                    tok_list.append(c_tokens.cpu())
                    per_image.append(
                        {
                            "index": idx + 1,
                            "input_path": str(p),
                            "orig_size": list(orig_sz),
                        }
                    )

        stacked = torch.cat(z_list, dim=0)
        mean_z = F.normalize(stacked.mean(dim=0, keepdim=True), p=2, dim=-1)
        mean_tokens = torch.cat(tok_list, dim=0).mean(dim=0, keepdim=True)
        pairwise: list[float] = []
        for i in range(len(z_list)):
            for j in range(i + 1, len(z_list)):
                pairwise.append(round(float(F.cosine_similarity(z_list[i], z_list[j]).item()), 6))

        emb_payload = {
            "ok": True,
            "mode": "input",
            "action": "extract-char",
            "input_count": len(paths),
            "z_id": [round(float(v), 6) for v in mean_z.squeeze(0).tolist()],
            "char_tokens": [[round(float(x), 6) for x in row] for row in mean_tokens.squeeze(0).tolist()],
            "pairwise_cosine": pairwise,
            "inputs": per_image,
        }
        emb_path = _atomic_write_json(out_dir / "character_embedding.json", emb_payload)
        emb_payload["embedding_path"] = str(emb_path)
        return emb_payload

    if action == "upscale":
        factor = upscale_factor if (upscale_factor > 1 or width is not None or height is not None) else 2
        outputs: list[dict[str, Any]] = []
        for idx, p in enumerate(paths):
            with Image.open(p) as im:
                im.load()
                up = _resize_pil_if_needed(
                    im,
                    width=width,
                    height=height,
                    upscale_factor=factor,
                    sharpen=True,
                )
            out_file = out_dir / f"image_{idx + 1:04d}.png"
            digest = _save_pil_atomic(up, out_file)
            outputs.append(
                {
                    "index": idx + 1,
                    "input_path": str(p),
                    "path": str(out_file),
                    "width": up.size[0],
                    "height": up.size[1],
                    "sha256": digest,
                }
            )
        snap = get_memory_snapshot()
        res = {
            "ok": True,
            "mode": "input",
            "action": "upscale",
            "outputs": outputs,
            "output_paths": [o["path"] for o in outputs],
            "peak_rss_mb": snap.process_peak_rss_mb,
        }
        res["manifest_path"] = str(_atomic_write_json(out_dir / "image_manifest.json", res))
        return res

    # restyle or blend
    eff_prompt = prompt or ("blend harmonious artwork" if action == "blend" else "clean stylized artwork")
    with mgr.acquire("cond_vocab") as (cond_mod,):
        with torch.no_grad():
            cond_tokens, cond_pooled = cond_mod.encode_prompts(
                eff_prompt,
                modality="image",
                scenery=scenery,
            )
            cond_tokens = cond_tokens.cpu()
            cond_pooled = cond_pooled.cpu()

            scn_tokens = None
            scn_pooled = None
            if scenery != "none":
                scn_prompt = scenery_text.strip() or f"{scenery} {eff_prompt}"
                st, sp = cond_mod.encode_prompts(scn_prompt, modality="scenery", scenery=scenery)
                scn_tokens = st.cpu()
                scn_pooled = sp.cpu()

    _, adapted_char_tokens, char_delta_z = _encode_character_stage(
        mgr=mgr,
        character_ref=character_ref,
        character_seed=character_seed,
        cond_tokens=cond_tokens,
        cond_pooled=cond_pooled,
    )

    scn_composite: torch.Tensor | None = None
    if scenery != "none" and scn_tokens is not None and scn_pooled is not None:
        with mgr.acquire("scenery_depth") as (scn_mod,):
            with torch.no_grad():
                ref_64, _ = _load_image_tensor_64(paths[0])
                scn_out = scn_mod(scn_tokens, scn_pooled, scenery_mode_id=scenery, ref_image=ref_64)
                scn_composite = scn_out["composite"].cpu()

    outputs = []
    with mgr.acquire("image_gen") as (img_mod,):
        with torch.no_grad():
            if action == "blend":
                latents = []
                orig_sizes = []
                for p in paths:
                    t_img, osz = _load_image_tensor_64(p)
                    orig_sizes.append(osz)
                    latents.append(img_mod.encode_latents(t_img))
                blended_lat = torch.stack(latents, dim=0).mean(dim=0)
                if scn_composite is not None:
                    scn_lat = img_mod.encode_latents(scn_composite)
                    blended_lat = 0.7 * blended_lat + 0.3 * scn_lat

                if float(strength) > 0.05 and prompt.strip():
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    decoded = img_mod.sample(
                        cond_tokens=cond_tokens,
                        cond_pooled=cond_pooled,
                        num_steps=steps,
                        guidance_scale=guidance_scale,
                        char_tokens=adapted_char_tokens,
                        char_delta_z=char_delta_z,
                        init_latent=blended_lat,
                        strength=min(float(strength), 0.85),
                        generator=gen,
                    )
                else:
                    decoded = img_mod.decode_images_01(blended_lat)

                pil_img = _tensor_to_pil(decoded)
                target_w = width if width is not None else orig_sizes[0][0]
                target_h = height if height is not None else orig_sizes[0][1]
                pil_img = _resize_pil_if_needed(pil_img, target_w, target_h, upscale_factor=upscale_factor)
                out_file = out_dir / "image_0001.png"
                digest = _save_pil_atomic(pil_img, out_file)
                outputs.append(
                    {
                        "index": 1,
                        "path": str(out_file),
                        "width": pil_img.size[0],
                        "height": pil_img.size[1],
                        "sha256": digest,
                    }
                )
            else:
                # restyle each input image
                for idx, p in enumerate(paths):
                    t_img, osz = _load_image_tensor_64(p)
                    lat = img_mod.encode_latents(t_img)
                    if scn_composite is not None:
                        scn_lat = img_mod.encode_latents(scn_composite)
                        lat = 0.7 * lat + 0.3 * scn_lat
                    gen = torch.Generator(device="cpu").manual_seed(seed + idx)
                    decoded = img_mod.sample(
                        cond_tokens=cond_tokens,
                        cond_pooled=cond_pooled,
                        num_steps=steps,
                        guidance_scale=guidance_scale,
                        char_tokens=adapted_char_tokens,
                        char_delta_z=char_delta_z,
                        init_latent=lat,
                        strength=min(max(0.1, float(strength)), 0.85),
                        generator=gen,
                    )
                    pil_img = _tensor_to_pil(decoded)
                    target_w = width if width is not None else osz[0]
                    target_h = height if height is not None else osz[1]
                    pil_img = _resize_pil_if_needed(pil_img, target_w, target_h, upscale_factor=upscale_factor)
                    out_file = out_dir / f"image_{idx + 1:04d}.png"
                    digest = _save_pil_atomic(pil_img, out_file)
                    outputs.append(
                        {
                            "index": idx + 1,
                            "input_path": str(p),
                            "path": str(out_file),
                            "width": pil_img.size[0],
                            "height": pil_img.size[1],
                            "sha256": digest,
                        }
                    )

    snap = get_memory_snapshot()
    res = {
        "ok": True,
        "mode": "input",
        "action": action,
        "prompt": eff_prompt,
        "scenery": scenery,
        "outputs": outputs,
        "output_paths": [o["path"] for o in outputs],
        "peak_rss_mb": snap.process_peak_rss_mb,
    }
    res["manifest_path"] = str(_atomic_write_json(out_dir / "image_manifest.json", res))
    return res
