"""Dual-mode Video Pipeline (F8): locked character z_id + parallax scenery + motion rollout/interpolation."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageSequence

from studio.core.config import StudioConfig, load_config
from studio.core.hardware import configure_runtime, get_memory_snapshot
from studio.core.offline import offline_context
from studio.models.registry import ModelManager
from studio.ops.frames import resolve_project_dir, save_project_timeline
from studio.pipeline.exporter import (
    export_video,
    fit_image_to_size,
    get_video_preset,
    read_mjpeg_avi_frames,
    resolve_ffmpeg,
)
from studio.pipeline.image import ImagePipelineError, load_character_embedding_json

_VALID_SCENERY = ("none", "near", "mid", "far", "custom")


class VideoPipelineError(ValueError):
    """Raised when video pipeline inputs or options are invalid."""


def _pil_to_tensor_64(img: Image.Image) -> torch.Tensor:
    rgb = img.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def _tensor_to_pil(tensor_13hw: torch.Tensor) -> Image.Image:
    t = tensor_13hw.detach().cpu().clamp(0.0, 1.0).squeeze(0)
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _match_palette_reinhard(frame_rgb_01: torch.Tensor, ref_rgb_01: torch.Tensor, strength: float = 0.75) -> torch.Tensor:
    """Match per-channel RGB mean and std of frame_rgb_01 (1,3,H,W) toward ref_rgb_01."""
    src_mean = frame_rgb_01.mean(dim=(2, 3), keepdim=True)
    src_std = frame_rgb_01.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    ref_mean = ref_rgb_01.mean(dim=(2, 3), keepdim=True)
    ref_std = ref_rgb_01.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    aligned = ((frame_rgb_01 - src_mean) / src_std) * ref_std + ref_mean
    blended = (1.0 - strength) * frame_rgb_01 + strength * aligned
    return blended.clamp(0.0, 1.0)


def _extract_input_frames(
    input_paths: Sequence[Path | str],
    extract_dir: Path,
    fps: int,
    cfg: StudioConfig,
) -> list[Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    collected: list[Path] = []
    idx = 1
    ff_info = resolve_ffmpeg(cfg)
    ffmpeg_exe = ff_info.get("executable")

    for raw_p in input_paths:
        if not str(raw_p).strip():
            raise VideoPipelineError("Input path must not be empty or whitespace-only.")
        p = Path(raw_p)
        if not p.exists():
            raise VideoPipelineError(f"Input path not found: {p}")

        if p.is_dir():
            imgs = sorted(
                item for item in p.iterdir()
                if item.is_file() and item.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")
            )
            if not imgs:
                raise VideoPipelineError(f"No image frames found in directory: {p}")
            for im_p in imgs:
                dst = extract_dir / f"src_{idx:04d}.png"
                with Image.open(im_p) as im:
                    im.convert("RGB").save(dst, format="PNG")
                collected.append(dst)
                idx += 1
            continue

        suf = p.suffix.lower()
        if suf in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            dst = extract_dir / f"src_{idx:04d}.png"
            with Image.open(p) as im:
                im.convert("RGB").save(dst, format="PNG")
            collected.append(dst)
            idx += 1
        elif suf in (".gif", ".apng"):
            with Image.open(p) as im:
                for frame in ImageSequence.Iterator(im):
                    dst = extract_dir / f"src_{idx:04d}.png"
                    frame.convert("RGB").save(dst, format="PNG")
                    collected.append(dst)
                    idx += 1
        elif suf == ".avi" and not ffmpeg_exe:
            avi_frames = read_mjpeg_avi_frames(p)
            for im in avi_frames:
                dst = extract_dir / f"src_{idx:04d}.png"
                im.save(dst, format="PNG")
                collected.append(dst)
                idx += 1
        elif suf in (".mp4", ".avi", ".mov", ".webm", ".mkv"):
            if not ffmpeg_exe:
                raise VideoPipelineError(f"Cannot decode video container '{suf}' without FFmpeg: {p}")
            sub_dir = extract_dir / f"vid_{idx:04d}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(p),
                "-vf",
                f"fps={max(1, int(fps))}",
                str(sub_dir / "f_%04d.png"),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            extracted = sorted(sub_dir.glob("f_*.png"))
            if proc.returncode != 0 or not extracted:
                if suf == ".avi":
                    for im in read_mjpeg_avi_frames(p):
                        dst = extract_dir / f"src_{idx:04d}.png"
                        im.save(dst, format="PNG")
                        collected.append(dst)
                        idx += 1
                else:
                    raise VideoPipelineError(f"FFmpeg failed extracting frames from {p}: {proc.stderr.strip()}")
            else:
                for ep in extracted:
                    dst = extract_dir / f"src_{idx:04d}.png"
                    shutil.move(str(ep), str(dst))
                    collected.append(dst)
                    idx += 1
        else:
            raise VideoPipelineError(f"Unsupported input video/image format '{suf}': {p}")

    if not collected:
        raise VideoPipelineError("No frames could be extracted from input_paths.")
    return collected


from dataclasses import dataclass


@dataclass
class _VideoRunOpts:
    cfg: StudioConfig
    proj_dir: Path
    export_dir: Path
    project_id: str
    prompt: str
    character_ref: Path | str | None
    character_seed: int | None
    scenery: str
    scenery_text: str
    preset: str
    target_w: int
    target_h: int
    num_frames: int
    fps: int
    seed: int
    interpolate_factor: int
    align_palette: bool
    motion_scale: float
    steps: int
    guidance_scale: float
    draft: bool
    fit_mode: str
    force_fallback: bool
    audio_path: Path | str | None


def run_video_pipeline(
    mode: str = "generate",
    prompt: str = "",
    *,
    input_paths: Sequence[Path | str] | None = None,
    character_ref: Path | str | None = None,
    character_seed: int | None = None,
    scenery: str = "none",
    scenery_text: str = "",
    preset: str = "vertical_9_16",
    frames: int = 8,
    fps: int | None = None,
    seed: int = 42,
    project_id: str = "video_project",
    interpolate_factor: int = 1,
    align_palette: bool = False,
    motion_scale: float = 1.0,
    steps: int = 8,
    guidance_scale: float = 2.0,
    draft: bool = True,
    fit_mode: str = "pad",
    force_fallback: bool = False,
    audio_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    manager: ModelManager | None = None,
    config: StudioConfig | None = None,
) -> dict[str, Any]:
    """Run F8 dual-mode video pipeline with locked z_id, parallax scenery, and timeline export."""
    cfg = config or load_config()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("generate", "input"):
        raise VideoPipelineError(f"Invalid video mode '{mode}'. Expected 'generate' or 'input'.")

    scenery_norm = str(scenery or "none").strip().lower()
    if scenery_norm not in _VALID_SCENERY:
        raise VideoPipelineError(f"Invalid scenery '{scenery}'. Expected one of {_VALID_SCENERY}.")

    if int(interpolate_factor) not in (1, 2, 4):
        raise VideoPipelineError(f"interpolate_factor must be 1, 2, or 4; got {interpolate_factor}")

    raw_inputs: list[Path | str] = []
    if mode_norm == "input":
        raw_inputs = list(input_paths or [])
        if not raw_inputs:
            raise VideoPipelineError("input_paths must be non-empty when mode='input'.")
        for raw_p in raw_inputs:
            if not str(raw_p).strip():
                raise VideoPipelineError("input_paths must not contain empty or whitespace-only paths.")

    preset_info = get_video_preset(preset, config=cfg)
    target_w = int(preset_info["draft_width"] if draft else preset_info["width"])
    target_h = int(preset_info["draft_height"] if draft else preset_info["height"])
    fps_val = max(1, int(fps if fps is not None else min(12, int(preset_info["fps"]))))

    proj_dir = resolve_project_dir(project_id, cfg=cfg)
    export_dir = Path(out_dir) if out_dir is not None else (proj_dir / "exports")
    export_dir.mkdir(parents=True, exist_ok=True)

    mgr = manager or ModelManager(
        max_loaded=2,
        lazy_unload=cfg.runtime.lazy_unload_models,
        verify_manifest=True,
        config=cfg,
    )

    opts = _VideoRunOpts(
        cfg=cfg,
        proj_dir=proj_dir,
        export_dir=export_dir,
        project_id=project_id,
        prompt=prompt or "animated character walking in scene",
        character_ref=character_ref,
        character_seed=character_seed,
        scenery=scenery_norm,
        scenery_text=scenery_text,
        preset=preset,
        target_w=target_w,
        target_h=target_h,
        num_frames=max(1, int(frames)),
        fps=fps_val,
        seed=int(seed),
        interpolate_factor=int(interpolate_factor),
        align_palette=bool(align_palette),
        motion_scale=float(motion_scale),
        steps=int(steps),
        guidance_scale=float(guidance_scale),
        draft=draft,
        fit_mode=fit_mode,
        force_fallback=force_fallback,
        audio_path=audio_path,
    )

    with offline_context(allow_loopback=cfg.runtime.allow_loopback):
        configure_runtime(
            num_threads=cfg.runtime.num_threads,
            interop_threads=cfg.runtime.interop_threads,
            seed=int(seed),
            deterministic=True,
        )

        if mode_norm == "generate":
            return _run_video_generate(mgr, opts)

        opts.prompt = prompt
        return _run_video_input(mgr, raw_inputs, opts)


def _acquire_locked_character(
    mgr: ModelManager,
    character_ref: Path | str | None,
    character_seed: int | None,
    fallback_seed: int,
    cond_tokens: torch.Tensor,
    cond_pooled: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    effective_seed = int(character_seed if character_seed is not None else fallback_seed)
    with mgr.acquire("character_id") as (char_mod,):
        with torch.no_grad():
            if character_ref is not None:
                ref_str = str(character_ref)
                ref_p = Path(ref_str)
                if ref_p.is_file():
                    if ref_p.suffix.lower() == ".json":
                        try:
                            z_id, char_tokens = load_character_embedding_json(ref_p)
                        except ImagePipelineError as exc:
                            raise VideoPipelineError(str(exc)) from exc
                    else:
                        with Image.open(ref_p) as im:
                            ref_t = _pil_to_tensor_64(im)
                        z_id, char_tokens = char_mod.encode_identity(ref_t)
                elif ref_str.lstrip("-").isdigit():
                    effective_seed = int(ref_str)
                    z_id, char_tokens = char_mod.identity_from_seed(effective_seed)
                else:
                    raise VideoPipelineError(f"Character reference not found: {character_ref}")
            else:
                z_id, char_tokens = char_mod.identity_from_seed(effective_seed)

            adapted_tokens, delta_z = char_mod.adapt(char_tokens, cond_tokens, cond_pooled)
            return z_id.cpu(), adapted_tokens.cpu(), delta_z.cpu(), effective_seed


def _run_video_generate(mgr: ModelManager, opts: _VideoRunOpts) -> dict[str, Any]:
    cfg = opts.cfg
    proj_dir = opts.proj_dir
    export_dir = opts.export_dir
    project_id = opts.project_id
    prompt = opts.prompt
    character_ref = opts.character_ref
    character_seed = opts.character_seed
    scenery = opts.scenery
    scenery_text = opts.scenery_text
    preset = opts.preset
    target_w = opts.target_w
    target_h = opts.target_h
    num_frames = opts.num_frames
    fps = opts.fps
    seed = opts.seed
    motion_scale = opts.motion_scale
    steps = opts.steps
    guidance_scale = opts.guidance_scale
    draft = opts.draft
    fit_mode = opts.fit_mode
    force_fallback = opts.force_fallback
    audio_path = opts.audio_path
    # Stage 1: Conditioner
    with mgr.acquire("cond_vocab") as (cond_mod,):
        with torch.no_grad():
            cond_tokens, cond_pooled = cond_mod.encode_prompts(
                prompt,
                modality="video",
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

    # Stage 2: Lock single character z_id across ALL frames
    z_id, adapted_char_tokens, char_delta_z, eff_char_seed = _acquire_locked_character(
        mgr=mgr,
        character_ref=character_ref,
        character_seed=character_seed,
        fallback_seed=seed,
        cond_tokens=cond_tokens,
        cond_pooled=cond_pooled,
    )
    z_id_sha256 = hashlib.sha256(z_id.numpy().tobytes()).hexdigest()

    # Stage 3: Scenery parallax layers (64x64)
    scn_frames: torch.Tensor | None = None
    scn_depth_mean: float | None = None
    if scenery != "none" and scn_tokens is not None and scn_pooled is not None:
        with mgr.acquire("scenery_depth") as (scn_mod,):
            with torch.no_grad():
                scn_out = scn_mod(scn_tokens, scn_pooled, scenery_mode_id=scenery)
                scn_depth_mean = round(float(scn_out["depth"].mean().item()), 6)
                amp = 0.28
                parallax_list: list[torch.Tensor] = []
                for t in range(num_frames):
                    phase = (t / float(max(1, num_frames - 1))) - 0.5 if num_frames > 1 else 0.0
                    sx = amp * phase
                    parallax_list.append(scn_mod.render_parallax(scn_out, shift_x=sx, shift_y=0.0).cpu())
                scn_frames = torch.cat(parallax_list, dim=0)  # (T, 3, 64, 64)

    # Stage 4: Anchor frame synthesis
    with mgr.acquire("image_gen") as (img_mod,):
        with torch.no_grad():
            init_lat = img_mod.encode_latents(scn_frames[0:1]) if scn_frames is not None else None
            eff_strength = 0.75 if init_lat is not None else 1.0
            gen = torch.Generator(device="cpu").manual_seed(seed)
            anchor_img = img_mod.sample(
                cond_tokens=cond_tokens,
                cond_pooled=cond_pooled,
                num_steps=steps,
                guidance_scale=guidance_scale,
                char_tokens=adapted_char_tokens,
                char_delta_z=char_delta_z,
                init_latent=init_lat,
                strength=eff_strength,
                generator=gen,
            )
            z_anchor = img_mod.encode_latents(anchor_img).cpu()

    # Stage 5: Temporal motion rollout
    with mgr.acquire("video_motion") as (motion_mod,):
        with torch.no_grad():
            z_seq = motion_mod.rollout(
                z_anchor=z_anchor,
                num_frames=num_frames,
                cond_pooled=cond_pooled,
                char_id=z_id,
                motion_scale=motion_scale,
            ).cpu()  # (1, T, 8, 16, 16)

    # Stage 6: Chunked decode + stream each frame to disk (zero full-res stack in RAM)
    stream_dir = proj_dir / f".gen_stream_{os.getpid()}"
    if stream_dir.exists():
        shutil.rmtree(stream_dir)
    stream_dir.mkdir(parents=True, exist_ok=True)
    streamed_paths: list[Path] = []
    frames_64_for_eval: list[torch.Tensor] = []

    try:
        chunk_size = 4
        with mgr.acquire("image_gen") as (img_mod,):
            with torch.no_grad():
                for start in range(0, num_frames, chunk_size):
                    end = min(num_frames, start + chunk_size)
                    z_chunk = z_seq[0, start:end]  # (C, 8, 16, 16)
                    if scn_frames is not None:
                        scn_lat = img_mod.encode_latents(scn_frames[start:end])
                        z_chunk = 0.85 * z_chunk + 0.15 * scn_lat
                    decoded_chunk = img_mod.decode_images_01(z_chunk).cpu()
                    for offset in range(decoded_chunk.shape[0]):
                        t_idx = start + offset
                        frame_64 = decoded_chunk[offset : offset + 1]
                        if scn_frames is not None:
                            frame_64 = (0.85 * frame_64 + 0.15 * scn_frames[t_idx : t_idx + 1]).clamp(0.0, 1.0)
                        frames_64_for_eval.append(frame_64)
                        pil_64 = _tensor_to_pil(frame_64)
                        fitted = fit_image_to_size(pil_64, target_w, target_h, fit_mode=fit_mode)
                        out_png = stream_dir / f"frame_{t_idx + 1:04d}.png"
                        fitted.save(out_png, format="PNG")
                        streamed_paths.append(out_png)

        # Stage 7: Character identity consistency telemetry across generated frames
        cos_scores: list[float] = []
        with mgr.acquire("character_id") as (char_mod,):
            with torch.no_grad():
                f0 = frames_64_for_eval[0]
                for ft in frames_64_for_eval[1:]:
                    cos_scores.append(float(char_mod.cosine_similarity(f0, ft).item()))
        cos_mean = round(float(sum(cos_scores) / len(cos_scores)), 6) if cos_scores else 1.0
        cos_min = round(float(min(cos_scores)), 6) if cos_scores else 1.0

        timeline = save_project_timeline(
            project_dir=proj_dir,
            metadata={
                "project_id": project_id,
                "preset": preset,
                "width": target_w,
                "height": target_h,
                "fps": fps,
                "character_id_seed": eff_char_seed,
                "scenery_mode": scenery,
                "prompt": prompt,
                "scenery_text": scenery_text,
                "z_id_sha256": z_id_sha256,
                "char_consistency_mean": cos_mean,
                "char_consistency_min": cos_min,
            },
            frame_images=streamed_paths,
            source_mode="generate",
            preserve_raw_if_new=True,
        )
    finally:
        if stream_dir.exists():
            shutil.rmtree(stream_dir, ignore_errors=True)

    out_video = export_dir / f"{project_id}_{preset}.mp4"
    export_res = export_video(
        frames=proj_dir / "frames",
        out_path=out_video,
        preset_name=preset,
        fps=fps,
        audio_path=audio_path,
        draft=draft,
        fit_mode=fit_mode,
        force_fallback=force_fallback,
        config=cfg,
    )
    snap = get_memory_snapshot()
    return {
        "ok": True,
        "mode": "generate",
        "project_id": project_id,
        "project_dir": str(proj_dir),
        "timeline_path": str(proj_dir / "timeline.json"),
        "preset": preset,
        "frame_count": len(timeline["frames"]),
        "fps": fps,
        "character_id_seed": eff_char_seed,
        "z_id_sha256": z_id_sha256,
        "char_consistency_mean": cos_mean,
        "char_consistency_min": cos_min,
        "scenery_mode": scenery,
        "scenery_depth_mean": scn_depth_mean,
        "export": export_res,
        "peak_rss_mb": snap.process_peak_rss_mb,
    }


def _run_video_input(
    mgr: ModelManager,
    input_paths: Sequence[Path | str],
    opts: _VideoRunOpts,
) -> dict[str, Any]:
    cfg = opts.cfg
    proj_dir = opts.proj_dir
    export_dir = opts.export_dir
    project_id = opts.project_id
    prompt = opts.prompt
    character_ref = opts.character_ref
    character_seed = opts.character_seed
    scenery = opts.scenery
    scenery_text = opts.scenery_text
    preset = opts.preset
    target_w = opts.target_w
    target_h = opts.target_h
    fps = opts.fps
    seed = opts.seed
    interpolate_factor = opts.interpolate_factor
    align_palette = opts.align_palette
    steps = opts.steps
    guidance_scale = opts.guidance_scale
    draft = opts.draft
    fit_mode = opts.fit_mode
    force_fallback = opts.force_fallback
    audio_path = opts.audio_path
    work_dir = proj_dir / f".input_work_{os.getpid()}"
    extract_dir = work_dir / "extracted"
    proc_dir = work_dir / "processed"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)

    try:
        raw_paths = _extract_input_frames(input_paths, extract_dir, fps=fps, cfg=cfg)
        n_raw = len(raw_paths)

        eff_prompt = prompt or "consistent video scene"
        with mgr.acquire("cond_vocab") as (cond_mod,):
            with torch.no_grad():
                cond_tokens, cond_pooled = cond_mod.encode_prompts(
                    eff_prompt,
                    modality="video",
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

        # Reference character / palette anchor
        with Image.open(raw_paths[0]) as im0:
            ref_64 = _pil_to_tensor_64(im0)
        z_id, adapted_char_tokens, char_delta_z, eff_char_seed = _acquire_locked_character(
            mgr=mgr,
            character_ref=character_ref if character_ref is not None else raw_paths[0],
            character_seed=character_seed,
            fallback_seed=seed,
            cond_tokens=cond_tokens,
            cond_pooled=cond_pooled,
        )
        z_id_sha256 = hashlib.sha256(z_id.numpy().tobytes()).hexdigest()

        palette_ref_64 = ref_64
        if character_ref is not None:
            cref_path = Path(str(character_ref))
            if cref_path.is_file() and cref_path.suffix.lower() != ".json":
                with Image.open(cref_path) as cim:
                    palette_ref_64 = _pil_to_tensor_64(cim)

        # Optional scenery parallax swap/enhancement
        scn_frames: torch.Tensor | None = None
        scn_depth: torch.Tensor | None = None
        if scenery != "none" and scn_tokens is not None and scn_pooled is not None:
            with mgr.acquire("scenery_depth") as (scn_mod,):
                with torch.no_grad():
                    scn_out = scn_mod(scn_tokens, scn_pooled, scenery_mode_id=scenery, ref_image=ref_64)
                    scn_depth = scn_out["depth"].cpu()
                    amp = 0.25
                    plist: list[torch.Tensor] = []
                    for t in range(n_raw):
                        phase = (t / float(max(1, n_raw - 1))) - 0.5 if n_raw > 1 else 0.0
                        plist.append(scn_mod.render_parallax(scn_out, shift_x=amp * phase, shift_y=0.0).cpu())
                    scn_frames = torch.cat(plist, dim=0)

        # Process base frames (palette alignment / scenery enhancement / optional light character restyle)
        processed_base_paths: list[Path] = []
        should_restyle = bool(prompt.strip()) and (character_ref is not None)
        if align_palette or scn_frames is not None or should_restyle:
            if should_restyle:
                with mgr.acquire("image_gen") as (img_mod,):
                    with torch.no_grad():
                        for idx, rp in enumerate(raw_paths):
                            with Image.open(rp) as im:
                                f64 = _pil_to_tensor_64(im)
                            if align_palette:
                                f64 = _match_palette_reinhard(f64, palette_ref_64, strength=0.70)
                            lat = img_mod.encode_latents(f64)
                            gen = torch.Generator(device="cpu").manual_seed(seed + idx)
                            out64 = img_mod.sample(
                                cond_tokens=cond_tokens,
                                cond_pooled=cond_pooled,
                                num_steps=steps,
                                guidance_scale=guidance_scale,
                                char_tokens=adapted_char_tokens,
                                char_delta_z=char_delta_z,
                                init_latent=lat,
                                strength=0.35,
                                generator=gen,
                            )
                            if scn_frames is not None and scn_depth is not None:
                                w_bg = (0.35 * (1.0 - scn_depth)).clamp(0.10, 0.45)
                                out64 = (1.0 - w_bg) * out64 + w_bg * scn_frames[idx : idx + 1]
                            dst = proc_dir / f"base_{idx + 1:04d}.png"
                            fit_image_to_size(_tensor_to_pil(out64), target_w, target_h, fit_mode=fit_mode).save(dst, format="PNG")
                            processed_base_paths.append(dst)
            else:
                for idx, rp in enumerate(raw_paths):
                    with Image.open(rp) as im:
                        f64 = _pil_to_tensor_64(im)
                    if align_palette:
                        f64 = _match_palette_reinhard(f64, palette_ref_64, strength=0.70)
                    if scn_frames is not None and scn_depth is not None:
                        w_bg = (0.35 * (1.0 - scn_depth)).clamp(0.10, 0.45)
                        f64 = (1.0 - w_bg) * f64 + w_bg * scn_frames[idx : idx + 1]
                    dst = proc_dir / f"base_{idx + 1:04d}.png"
                    fit_image_to_size(_tensor_to_pil(f64), target_w, target_h, fit_mode=fit_mode).save(dst, format="PNG")
                    processed_base_paths.append(dst)
        else:
            for idx, rp in enumerate(raw_paths):
                dst = proc_dir / f"base_{idx + 1:04d}.png"
                with Image.open(rp) as im:
                    fit_image_to_size(im, target_w, target_h, fit_mode=fit_mode).save(dst, format="PNG")
                processed_base_paths.append(dst)

        # Optional 2x / 4x temporal interpolation
        final_paths: list[Path] = []
        source_mode = "input"
        if interpolate_factor in (2, 4) and len(processed_base_paths) >= 2:
            source_mode = "interpolated"
            with mgr.acquire("image_gen") as (img_mod,):
                with torch.no_grad():
                    base_latents: list[torch.Tensor] = []
                    for bp in processed_base_paths:
                        with Image.open(bp) as im:
                            base_latents.append(img_mod.encode_latents(_pil_to_tensor_64(im)).cpu())

            pair_sequences: list[torch.Tensor] = []
            with mgr.acquire("video_motion") as (motion_mod,):
                with torch.no_grad():
                    for i in range(len(base_latents) - 1):
                        seq = motion_mod.interpolate(
                            z_a=base_latents[i],
                            z_b=base_latents[i + 1],
                            factor=interpolate_factor,
                            cond_pooled=cond_pooled,
                            char_id=z_id,
                        ).cpu()
                        pair_sequences.append(seq)

            out_idx = 1
            with mgr.acquire("image_gen") as (img_mod,):
                with torch.no_grad():
                    for i, seq in enumerate(pair_sequences):
                        # Preserve original anchor frame at index 0
                        anchor_dst = proc_dir / f"final_{out_idx:04d}.png"
                        shutil.copyfile(processed_base_paths[i], anchor_dst)
                        final_paths.append(anchor_dst)
                        out_idx += 1

                        # Decode intermediate frames 1..factor-1
                        inter_lat = seq[0, 1:interpolate_factor]
                        decoded_inter = img_mod.decode_images_01(inter_lat).cpu()
                        for k in range(decoded_inter.shape[0]):
                            inter_pil = _tensor_to_pil(decoded_inter[k : k + 1])
                            inter_dst = proc_dir / f"final_{out_idx:04d}.png"
                            fit_image_to_size(inter_pil, target_w, target_h, fit_mode=fit_mode).save(
                                inter_dst, format="PNG"
                            )
                            final_paths.append(inter_dst)
                            out_idx += 1

                    # Final anchor frame
                    last_dst = proc_dir / f"final_{out_idx:04d}.png"
                    shutil.copyfile(processed_base_paths[-1], last_dst)
                    final_paths.append(last_dst)
        else:
            final_paths = processed_base_paths

        timeline = save_project_timeline(
            project_dir=proj_dir,
            metadata={
                "project_id": project_id,
                "preset": preset,
                "width": target_w,
                "height": target_h,
                "fps": fps,
                "character_id_seed": eff_char_seed,
                "scenery_mode": scenery,
                "prompt": eff_prompt,
                "scenery_text": scenery_text,
                "z_id_sha256": z_id_sha256,
            },
            frame_images=final_paths,
            source_mode=source_mode,
            preserve_raw_if_new=True,
        )
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)

    out_video = export_dir / f"{project_id}_{preset}.mp4"
    export_res = export_video(
        frames=proj_dir / "frames",
        out_path=out_video,
        preset_name=preset,
        fps=fps,
        audio_path=audio_path,
        draft=draft,
        fit_mode=fit_mode,
        force_fallback=force_fallback,
        config=cfg,
    )
    snap = get_memory_snapshot()
    return {
        "ok": True,
        "mode": "input",
        "project_id": project_id,
        "project_dir": str(proj_dir),
        "timeline_path": str(proj_dir / "timeline.json"),
        "preset": preset,
        "input_frame_count": len(raw_paths) if "raw_paths" in locals() else 0,
        "frame_count": len(timeline["frames"]),
        "interpolate_factor": interpolate_factor,
        "fps": fps,
        "z_id_sha256": z_id_sha256,
        "scenery_mode": scenery,
        "export": export_res,
        "peak_rss_mb": snap.process_peak_rss_mb,
    }
