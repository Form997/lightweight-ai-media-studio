"""Copy-on-write frame-level timeline editor for workspace/projects/<id>/."""

from __future__ import annotations

import json
import os
import re
import shutil
from uuid import uuid4
from threading import RLock
from functools import wraps
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from studio.core.config import StudioConfig, load_config
from studio.core.manifest import sha256_file

_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class FrameEditorError(ValueError):
    """Raised when timeline metadata, project_id, or frame operations are invalid."""


def validate_project_id(project_id: str) -> str:
    pid = str(project_id or "").strip()
    if not pid or pid in (".", "..") or not _PROJECT_ID_RE.fullmatch(pid):
        raise FrameEditorError(
            f"Invalid project_id '{project_id}'. Allowed: [A-Za-z0-9._-]+ (not '.' or '..')."
        )
    return pid


def resolve_project_dir(project_id: str, cfg: StudioConfig | None = None) -> Path:
    studio_cfg = cfg or load_config()
    pid = validate_project_id(project_id)
    projects_dir = studio_cfg.resolve_path("projects_dir").resolve()
    proj_dir = (projects_dir / pid).resolve()
    try:
        proj_dir.relative_to(projects_dir)
    except ValueError as exc:
        raise FrameEditorError(f"Project path escapes projects_dir: {proj_dir}") from exc
    return proj_dir


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _load_timeline(project_dir: Path) -> dict[str, Any]:
    tl_path = project_dir / "timeline.json"
    if not tl_path.is_file():
        raise FrameEditorError(f"Project timeline not found: {tl_path}")
    try:
        raw = json.loads(tl_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FrameEditorError(f"Corrupt timeline.json at {tl_path}: {exc}") from exc

    required = ("project_id", "preset", "width", "height", "fps", "frames")
    for key in required:
        if key not in raw:
            raise FrameEditorError(f"timeline.json missing required field '{key}'")
    if not isinstance(raw["frames"], list) or not raw["frames"]:
        raise FrameEditorError("timeline.json 'frames' must be a non-empty list.")
    return raw


def ensure_raw_backup(project_dir: Path) -> Path:
    """Create immutable raw_frames/ CoW snapshot on first mutation if absent."""
    raw_dir = project_dir / "raw_frames"
    if raw_dir.is_dir() and (raw_dir / "raw_timeline.json").is_file():
        return raw_dir

    frames_dir = project_dir / "frames"
    tl_path = project_dir / "timeline.json"
    if not frames_dir.is_dir() or not tl_path.is_file():
        raise FrameEditorError(f"Cannot snapshot raw_frames; missing frames/ or timeline.json in {project_dir}")

    stage_raw = project_dir / f".raw_frames_stage_{os.getpid()}"
    if stage_raw.exists():
        shutil.rmtree(stage_raw)
    try:
        stage_raw.mkdir(parents=True, exist_ok=True)
        for png in sorted(frames_dir.glob("frame_*.png")):
            shutil.copy2(png, stage_raw / png.name)
        shutil.copy2(tl_path, stage_raw / "raw_timeline.json")
        os.replace(stage_raw, raw_dir)
    except Exception:
        if stage_raw.exists():
            shutil.rmtree(stage_raw, ignore_errors=True)
        raise
    return raw_dir


_swap_lock = RLock()


def _serialized_swap(operation):
    """The local web server can dispatch two saved timelines on different threads."""
    @wraps(operation)
    def serialized(*args, **kwargs):
        with _swap_lock:
            return operation(*args, **kwargs)
    return serialized


@_serialized_swap
def _stage_and_swap_frames(
    project_dir: Path,
    base_timeline: dict[str, Any],
    frame_specs: Sequence[tuple[Path | Image.Image, str]],
) -> dict[str, Any]:
    """Atomically write sequential frame_0001.png.. and timeline.json with rollback."""
    if not frame_specs:
        raise FrameEditorError("Timeline must contain at least one frame.")

    pid = uuid4().hex
    stage_dir = project_dir / f".frames_stage_{pid}"
    old_dir = project_dir / f".frames_old_{pid}"
    frames_dir = project_dir / "frames"
    tl_path = project_dir / "timeline.json"
    tl_tmp = project_dir / f"timeline.json.{pid}.tmp"

    new_frames_meta: list[dict[str, Any]] = []
    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        target_w = int(base_timeline["width"])
        target_h = int(base_timeline["height"])

        for idx, (src, src_mode) in enumerate(frame_specs, start=1):
            fname = f"frame_{idx:04d}.png"
            dst = stage_dir / fname
            if isinstance(src, Image.Image):
                rgb = src.convert("RGB")
                if rgb.size != (target_w, target_h):
                    rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
                rgb.save(dst, format="PNG")
            else:
                src_path = Path(src)
                if not src_path.is_file():
                    raise FrameEditorError(f"Source frame file not found: {src_path}")
                with Image.open(src_path) as im:
                    im.load()
                    rgb = im.convert("RGB")
                    if rgb.size != (target_w, target_h):
                        rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
                        rgb.save(dst, format="PNG")
                    elif src_path.suffix.lower() == ".png":
                        shutil.copyfile(src_path, dst)
                    else:
                        rgb.save(dst, format="PNG")
            new_frames_meta.append(
                {
                    "index": idx,
                    "filename": fname,
                    "sha256": sha256_file(dst),
                    "source_mode": str(src_mode),
                }
            )

        updated_tl = dict(base_timeline)
        updated_tl["frames"] = new_frames_meta
        updated_tl["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        tl_tmp.write_text(json.dumps(updated_tl, indent=2) + "\n", encoding="utf-8")

        had_frames = frames_dir.exists()
        if had_frames:
            os.replace(frames_dir, old_dir)
        installed = False
        try:
            os.replace(stage_dir, frames_dir)
            installed = True
            os.replace(tl_tmp, tl_path)
        except Exception:
            # If installing the timeline failed the new frames are already live.
            # Move only this attempt back to staging, then restore the old set.
            if installed:
                os.replace(frames_dir, stage_dir)
            if had_frames:
                os.replace(old_dir, frames_dir)
            raise

        if old_dir.exists():
            shutil.rmtree(old_dir, ignore_errors=True)
        return updated_tl
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        if tl_tmp.exists():
            tl_tmp.unlink(missing_ok=True)
        raise


def save_project_timeline(
    project_dir: Path | str,
    metadata: dict[str, Any],
    frame_images: Sequence[Path | str | Image.Image],
    source_mode: str = "generate",
    preserve_raw_if_new: bool = True,
) -> dict[str, Any]:
    """Create or update a project's frames/ and timeline.json atomically (shared with F8)."""
    proj = Path(project_dir)
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "exports").mkdir(parents=True, exist_ok=True)

    pid = validate_project_id(str(metadata.get("project_id", proj.name)))
    base_tl = {
        "project_id": pid,
        "preset": str(metadata.get("preset", "vertical_9_16")),
        "width": int(metadata["width"]),
        "height": int(metadata["height"]),
        "fps": int(metadata["fps"]),
        "character_id_seed": metadata.get("character_id_seed"),
        "scenery_mode": str(metadata.get("scenery_mode", "none")),
    }
    for extra_key in ("prompt", "scenery_text", "z_id_sha256", "char_consistency_mean", "char_consistency_min"):
        if extra_key in metadata and metadata[extra_key] is not None:
            base_tl[extra_key] = metadata[extra_key]

    specs = [(img if isinstance(img, Image.Image) else Path(img), source_mode) for img in frame_images]
    timeline = _stage_and_swap_frames(proj, base_tl, specs)
    if preserve_raw_if_new and not (proj / "raw_frames").exists():
        ensure_raw_backup(proj)
    return timeline


def list_frames(project_id: str, cfg: StudioConfig | None = None) -> dict[str, Any]:
    proj_dir = resolve_project_dir(project_id, cfg=cfg)
    tl = _load_timeline(proj_dir)
    frames_dir = proj_dir / "frames"
    verified = True
    mismatches: list[str] = []
    for entry in tl["frames"]:
        fpath = frames_dir / str(entry["filename"])
        if not fpath.is_file():
            verified = False
            mismatches.append(f"Missing frame {entry['filename']}")
        else:
            actual = sha256_file(fpath)
            if actual != entry.get("sha256"):
                verified = False
                mismatches.append(f"SHA-256 mismatch for {entry['filename']}")
    return {
        "ok": verified,
        "project_dir": str(proj_dir),
        "raw_frames_preserved": (proj_dir / "raw_frames").is_dir(),
        "integrity_verified": verified,
        "mismatches": mismatches,
        "timeline": tl,
    }


def _current_frame_specs(proj_dir: Path, tl: dict[str, Any]) -> list[tuple[Path, str]]:
    frames_dir = proj_dir / "frames"
    specs: list[tuple[Path, str]] = []
    for entry in tl["frames"]:
        fpath = frames_dir / str(entry["filename"])
        if not fpath.is_file():
            raise FrameEditorError(f"Missing frame file on disk: {fpath}")
        specs.append((fpath, str(entry.get("source_mode", "generate"))))
    return specs


def replace_frame(
    project_id: str,
    index: int,
    image_path: Path | str,
    source_mode: str = "edited",
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    proj_dir = resolve_project_dir(project_id, cfg=cfg)
    tl = _load_timeline(proj_dir)
    idx = int(index)
    n = len(tl["frames"])
    if idx < 1 or idx > n:
        raise FrameEditorError(f"Frame index {idx} out of range 1..{n}")

    img_file = Path(image_path)
    if not img_file.is_file():
        raise FrameEditorError(f"Replacement image not found: {img_file}")
    # Validate readability before mutating or creating CoW snapshot
    try:
        with Image.open(img_file) as im:
            im.load()
    except Exception as exc:
        raise FrameEditorError(f"Invalid replacement image '{img_file}': {exc}") from exc

    ensure_raw_backup(proj_dir)
    specs: list[tuple[Path | Image.Image, str]] = list(_current_frame_specs(proj_dir, tl))
    specs[idx - 1] = (img_file, source_mode)
    updated = _stage_and_swap_frames(proj_dir, tl, specs)
    return {"ok": True, "action": "replace", "index": idx, "frame_count": len(updated["frames"]), "timeline": updated}


def duplicate_frame(
    project_id: str,
    index: int,
    insert_at: int | None = None,
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    proj_dir = resolve_project_dir(project_id, cfg=cfg)
    tl = _load_timeline(proj_dir)
    idx = int(index)
    n = len(tl["frames"])
    if idx < 1 or idx > n:
        raise FrameEditorError(f"Frame index {idx} out of range 1..{n}")

    dest_pos = (idx + 1) if insert_at is None else int(insert_at)
    if dest_pos < 1 or dest_pos > n + 1:
        raise FrameEditorError(f"insert_at {dest_pos} out of range 1..{n + 1}")

    ensure_raw_backup(proj_dir)
    specs: list[tuple[Path | Image.Image, str]] = list(_current_frame_specs(proj_dir, tl))
    src_path, _ = specs[idx - 1]
    specs.insert(dest_pos - 1, (src_path, "duplicated"))
    updated = _stage_and_swap_frames(proj_dir, tl, specs)
    return {
        "ok": True,
        "action": "duplicate",
        "source_index": idx,
        "insert_at": dest_pos,
        "frame_count": len(updated["frames"]),
        "timeline": updated,
    }


def delete_frame(
    project_id: str,
    index: int,
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    proj_dir = resolve_project_dir(project_id, cfg=cfg)
    tl = _load_timeline(proj_dir)
    idx = int(index)
    n = len(tl["frames"])
    if n <= 1:
        raise FrameEditorError("Cannot delete the last remaining frame in a timeline.")
    if idx < 1 or idx > n:
        raise FrameEditorError(f"Frame index {idx} out of range 1..{n}")

    ensure_raw_backup(proj_dir)
    specs: list[tuple[Path | Image.Image, str]] = list(_current_frame_specs(proj_dir, tl))
    specs.pop(idx - 1)
    updated = _stage_and_swap_frames(proj_dir, tl, specs)
    return {"ok": True, "action": "delete", "deleted_index": idx, "frame_count": len(updated["frames"]), "timeline": updated}


def reorder_frames(
    project_id: str,
    order: Sequence[int],
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    proj_dir = resolve_project_dir(project_id, cfg=cfg)
    tl = _load_timeline(proj_dir)
    n = len(tl["frames"])
    order_list = [int(x) for x in order]
    if len(order_list) != n or sorted(order_list) != list(range(1, n + 1)):
        raise FrameEditorError(f"Reorder must be an exact permutation of 1..{n}, got {order_list}")

    ensure_raw_backup(proj_dir)
    specs = _current_frame_specs(proj_dir, tl)
    reordered: list[tuple[Path | Image.Image, str]] = [specs[pos - 1] for pos in order_list]
    updated = _stage_and_swap_frames(proj_dir, tl, reordered)
    return {"ok": True, "action": "reorder", "order": order_list, "frame_count": len(updated["frames"]), "timeline": updated}


def render_frames(
    project_id: str,
    out_path: Path | str | None = None,
    preset: str | None = None,
    fps: int | None = None,
    audio_path: Path | str | None = None,
    draft: bool = True,
    force_fallback: bool = False,
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    from studio.pipeline.exporter import export_video

    studio_cfg = cfg or load_config()
    proj_dir = resolve_project_dir(project_id, cfg=studio_cfg)
    info = list_frames(project_id, cfg=studio_cfg)
    if not info["integrity_verified"]:
        raise FrameEditorError("Frame integrity check failed before render: " + "; ".join(info["mismatches"]))

    tl = info["timeline"]
    preset_name = str(preset or tl["preset"])
    fps_val = int(fps if fps is not None else tl["fps"])
    frames_dir = proj_dir / "frames"
    ordered_paths = [frames_dir / str(f["filename"]) for f in tl["frames"]]

    dest = Path(out_path) if out_path is not None else (proj_dir / "exports" / f"{tl['project_id']}_{preset_name}.mp4")
    export_res = export_video(
        frames=ordered_paths,
        out_path=dest,
        preset_name=preset_name,
        fps=fps_val,
        audio_path=audio_path,
        draft=draft,
        force_fallback=force_fallback,
        config=studio_cfg,
    )
    return {
        "ok": True,
        "action": "render",
        "project_id": tl["project_id"],
        "export": export_res,
    }
