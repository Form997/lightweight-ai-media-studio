"""Transactional offline backup and restore with SHA-256 manifest, ZipSlip guard, and auto-pre-restore snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from studio.core.budget import WeightBudgetAuditor
from studio.core.config import StudioConfig, load_config
from studio.core.manifest import load_active_manifest, sha256_file, validate_active_manifest
from studio.core.offline import run_self_check

_MANAGED_DIRS: tuple[str, ...] = (
    "configs",
    "sources",
    "data",
    "weights",
    "studio",
    "workspace/projects",
    "scripts",
    "docs_vi",
)
_MANAGED_ROOT_FILES: tuple[str, ...] = (
    "ATTRIBUTION.md",
    "PROVENANCE.md",
    "README.md",
)
_ALWAYS_EXCLUDE_PARTS: frozenset[str] = frozenset(
    {
        "backups",
        ".venv",
        ".git",
        ".pytest_cache",
        "__pycache__",
    }
)
_TRANSIENT_PREFIXES: tuple[str, ...] = (
    ".frames_stage_",
    ".frames_old_",
    ".raw_frames_stage_",
    ".active_stage_",
    ".active_prev_",
    ".restore_stage_",
    ".restore_rollback_",
    ".ffmpeg_stage_",
)
_FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
_MANIFEST_MEMBER = "backup_manifest.sha256"


class BackupRestoreError(RuntimeError):
    """Raised when backup creation, archive verification, or restore fails."""


def _is_excluded_rel(rel_posix: str, include_binaries: bool = False) -> bool:
    parts = Path(rel_posix).parts
    for part in parts:
        if part in _ALWAYS_EXCLUDE_PARTS:
            return True
        if any(part.startswith(pref) for pref in _TRANSIENT_PREFIXES):
            return True
    if not include_binaries and parts and parts[0] in ("bin", "vendor"):
        return True
    name = parts[-1] if parts else ""
    if name.endswith((".pyc", ".pyo", ".tmp")):
        return True
    return False


def _collect_backup_files(root: Path, include_binaries: bool = False) -> list[tuple[str, Path]]:
    collected: dict[str, Path] = {}
    root_resolved = root.resolve()

    scan_dirs = list(_MANAGED_DIRS)
    if include_binaries:
        scan_dirs.extend(["bin", "vendor"])

    for rel_dir in scan_dirs:
        target = root_resolved / rel_dir
        if not target.is_dir():
            continue
        for item in sorted(target.rglob("*")):
            if not item.is_file() or item.is_symlink():
                continue
            rel_posix = item.relative_to(root_resolved).as_posix()
            if _is_excluded_rel(rel_posix, include_binaries=include_binaries):
                continue
            collected[rel_posix] = item

    for rel_file in _MANAGED_ROOT_FILES:
        item = root_resolved / rel_file
        if item.is_file() and not item.is_symlink():
            collected[rel_file] = item

    return [(k, collected[k]) for k in sorted(collected.keys())]


def _validate_zip_member_name(name: str, info: zipfile.ZipInfo) -> str:
    if not name or "\\" in name or name.startswith("/"):
        raise BackupRestoreError(f"Unsafe archive member path '{name}'")
    drive, _ = os.path.splitdrive(name)
    if drive:
        raise BackupRestoreError(f"Drive prefix disallowed in archive member '{name}'")
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise BackupRestoreError(f"Path traversal or empty component in archive member '{name}'")
    mode = (info.external_attr >> 16) & 0o170000
    if stat.S_ISLNK(mode):
        raise BackupRestoreError(f"Symlink entry disallowed in archive: '{name}'")
    return name


def create_backup(
    out_path: Path | str | None = None,
    cfg: StudioConfig | None = None,
    include_binaries: bool = False,
) -> dict[str, Any]:
    """Create a deterministic ZIP backup with embedded backup_manifest.sha256."""
    studio_cfg = cfg or load_config()
    root = (studio_cfg.repo_root or Path.cwd()).resolve()
    backups_dir = studio_cfg.resolve_path("backups_dir")

    if out_path is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = backups_dir / f"backup_{ts}.zip"
    else:
        cand = Path(out_path)
        dest = cand.resolve() if cand.is_absolute() else (root / cand).resolve()

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")

    entries = _collect_backup_files(root, include_binaries=include_binaries)
    manifest_files: dict[str, dict[str, Any]] = {}
    total_bytes = 0

    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for rel_posix, full_path in entries:
                if full_path.resolve() == dest.resolve():
                    continue
                size_b = int(full_path.stat().st_size)
                digest = sha256_file(full_path)
                manifest_files[rel_posix] = {"sha256": digest, "size_bytes": size_b}
                total_bytes += size_b

                zi = zipfile.ZipInfo(filename=rel_posix, date_time=_FIXED_ZIP_DATE)
                ext = full_path.suffix.lower()
                zi.compress_type = (
                    zipfile.ZIP_STORED
                    if ext in {".pt", ".zip", ".png", ".jpg", ".jpeg", ".mp4", ".mp3", ".gz", ".npy"}
                    else zipfile.ZIP_DEFLATED
                )
                zi.external_attr = 0o100644 << 16
                with full_path.open("rb") as src_fh:
                    with zf.open(zi, mode="w") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)

            canonical_body = json.dumps(
                {
                    "schema_version": "1.0",
                    "file_count": len(manifest_files),
                    "total_bytes": total_bytes,
                    "files": manifest_files,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            manifest_digest = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
            manifest_payload = {
                "schema_version": "1.0",
                "file_count": len(manifest_files),
                "total_bytes": total_bytes,
                "files": manifest_files,
                "manifest_sha256": manifest_digest,
            }
            m_info = zipfile.ZipInfo(filename=_MANIFEST_MEMBER, date_time=_FIXED_ZIP_DATE)
            m_info.compress_type = zipfile.ZIP_DEFLATED
            m_info.external_attr = 0o100644 << 16
            zf.writestr(m_info, json.dumps(manifest_payload, indent=2) + "\n")

        verify_backup_archive(tmp_zip)
        os.replace(tmp_zip, dest)
        return {
            "ok": True,
            "archive_path": str(dest),
            "file_count": len(manifest_files),
            "total_bytes": total_bytes,
            "archive_sha256": sha256_file(dest),
            "manifest_sha256": manifest_digest,
        }
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise


def verify_backup_archive(archive_path: Path | str) -> dict[str, Any]:
    """Verify ZipSlip safety, manifest integrity, and every member's SHA-256 and byte size."""
    archive = Path(archive_path)
    if not archive.is_file():
        raise BackupRestoreError(f"Backup archive not found: {archive}")

    try:
        with zipfile.ZipFile(archive, mode="r") as zf:
            seen_names: set[str] = set()
            infos: dict[str, zipfile.ZipInfo] = {}
            for info in zf.infolist():
                if info.is_dir():
                    raise BackupRestoreError(f"Directory entry disallowed in archive: '{info.filename}'")
                clean = _validate_zip_member_name(info.filename, info)
                if clean in seen_names:
                    raise BackupRestoreError(f"Duplicate archive member '{clean}'")
                seen_names.add(clean)
                infos[clean] = info

            if _MANIFEST_MEMBER not in infos:
                raise BackupRestoreError(f"Missing '{_MANIFEST_MEMBER}' in archive {archive}")

            try:
                manifest = json.loads(zf.read(_MANIFEST_MEMBER).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BackupRestoreError(f"Corrupt {_MANIFEST_MEMBER}: {exc}") from exc

            files_map = manifest.get("files")
            if not isinstance(files_map, dict):
                raise BackupRestoreError(f"Invalid 'files' map in {_MANIFEST_MEMBER}")

            canonical_body = json.dumps(
                {
                    "schema_version": manifest.get("schema_version", "1.0"),
                    "file_count": int(manifest.get("file_count", len(files_map))),
                    "total_bytes": int(manifest.get("total_bytes", 0)),
                    "files": files_map,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            expected_manifest_sha = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
            if manifest.get("manifest_sha256") != expected_manifest_sha:
                raise BackupRestoreError("backup_manifest.sha256 internal digest mismatch")

            listed_members = set(files_map.keys())
            actual_members = set(infos.keys()) - {_MANIFEST_MEMBER}
            unlisted = sorted(actual_members - listed_members)
            if unlisted:
                raise BackupRestoreError(f"Unlisted archive members present: {unlisted[:5]}")

            total_bytes = 0
            for rel_path, meta in sorted(files_map.items()):
                if rel_path not in infos:
                    raise BackupRestoreError(f"Missing archived file '{rel_path}' listed in manifest")
                if not isinstance(meta, dict):
                    raise BackupRestoreError(f"Invalid manifest metadata for '{rel_path}'")
                expected_sha = str(meta.get("sha256", ""))
                expected_size = int(meta.get("size_bytes", -1))

                h = hashlib.sha256()
                actual_size = 0
                with zf.open(infos[rel_path], mode="r") as member_fh:
                    while True:
                        chunk = member_fh.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                        actual_size += len(chunk)
                actual_sha = h.hexdigest()
                if actual_size != expected_size:
                    raise BackupRestoreError(
                        f"Size mismatch for '{rel_path}': expected {expected_size}, got {actual_size}"
                    )
                if actual_sha.lower() != expected_sha.lower():
                    raise BackupRestoreError(
                        f"SHA-256 mismatch for '{rel_path}': expected {expected_sha}, got {actual_sha}"
                    )
                total_bytes += actual_size

            return {
                "ok": True,
                "archive_path": str(archive),
                "verified_files": len(files_map),
                "total_bytes": total_bytes,
                "files": sorted(files_map.keys()),
            }
    except zipfile.BadZipFile as exc:
        raise BackupRestoreError(f"Invalid ZIP archive {archive}: {exc}") from exc


def _copy_managed_tree_to_rollback(root: Path, rollback_dir: Path) -> None:
    rollback_dir.mkdir(parents=True, exist_ok=True)
    for rel_dir in _MANAGED_DIRS:
        src = root / rel_dir
        if src.is_dir():
            dst = rollback_dir / rel_dir
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.tmp", ".pytest_cache"),
            )
    for rel_file in _MANAGED_ROOT_FILES:
        src = root / rel_file
        if src.is_file():
            dst = rollback_dir / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _apply_staged_tree(stage_root: Path, target_root: Path, staged_files: list[str]) -> None:
    staged_set = set(staged_files)

    # Remove extra files inside managed directories that were not part of the backup
    for rel_dir in _MANAGED_DIRS:
        tdir = target_root / rel_dir
        if not tdir.is_dir():
            continue
        for existing in sorted(tdir.rglob("*"), reverse=True):
            rel_posix = existing.relative_to(target_root).as_posix()
            if existing.is_file():
                if _is_excluded_rel(rel_posix):
                    continue
                if rel_posix not in staged_set:
                    existing.unlink()
            elif existing.is_dir():
                if existing.name in _ALWAYS_EXCLUDE_PARTS:
                    continue
                try:
                    if not any(existing.iterdir()):
                        existing.rmdir()
                except OSError:
                    pass

    for rel_file in _MANAGED_ROOT_FILES:
        tfile = target_root / rel_file
        if rel_file not in staged_set and tfile.is_file():
            tfile.unlink()

    for rel_posix in staged_files:
        src = stage_root / rel_posix
        dst = target_root / rel_posix
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)


def restore_backup(
    archive_path: Path | str,
    dry_run: bool = False,
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    """Verify backup, optionally preview (--dry-run), snapshot pre-restore state, restore, and verify offline."""
    studio_cfg = cfg or load_config()
    root = (studio_cfg.repo_root or Path.cwd()).resolve()
    archive = Path(archive_path)

    verified = verify_backup_archive(archive)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "archive_path": str(archive),
            "verified_files": verified["verified_files"],
            "total_bytes": verified["total_bytes"],
            "planned_files": verified["files"],
        }

    backups_dir = studio_cfg.resolve_path("backups_dir")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    auto_snap_dir = backups_dir / f"auto_pre_restore_{ts}"
    auto_snap_path = auto_snap_dir / "snapshot.zip"
    pre_restore_info = create_backup(out_path=auto_snap_path, cfg=studio_cfg)

    pid = os.getpid()
    stage_dir = root / f".restore_stage_{pid}"
    rollback_dir = root / f".restore_rollback_{pid}"
    for d in (stage_dir, rollback_dir):
        if d.exists():
            shutil.rmtree(d)

    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, mode="r") as zf:
            for rel_posix in verified["files"]:
                target = (stage_dir / rel_posix).resolve()
                try:
                    target.relative_to(stage_dir.resolve())
                except ValueError as exc:
                    raise BackupRestoreError(f"Staged extraction escaped stage_dir: {rel_posix}") from exc
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(rel_posix, mode="r") as src_fh, target.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)

        _copy_managed_tree_to_rollback(root, rollback_dir)
        try:
            _apply_staged_tree(stage_dir, root, verified["files"])
            ok, self_report = run_self_check(repo_root=root)
            if not ok:
                raise BackupRestoreError(f"Post-restore verify-offline failed: {self_report}")
            active_manifest_path = studio_cfg.resolve_path("active_manifest")
            if active_manifest_path.is_file():
                manifest = load_active_manifest(active_manifest_path)
                auditor = WeightBudgetAuditor(
                    target_mb=studio_cfg.weight_budget.target_mb,
                    hard_ceiling_mb=studio_cfg.weight_budget.hard_ceiling_mb,
                    max_total_params=studio_cfg.weight_budget.max_total_params,
                    allowed_extensions=tuple(studio_cfg.weight_budget.allowed_extensions),
                    require_non_empty=True,
                )
                m_ok, m_errs = validate_active_manifest(manifest, base_dir=root, auditor=auditor)
                if not m_ok:
                    raise BackupRestoreError("Post-restore active_manifest invalid: " + "; ".join(m_errs))
        except Exception:
            rollback_files = [
                p.relative_to(rollback_dir).as_posix()
                for p in sorted(rollback_dir.rglob("*"))
                if p.is_file()
            ]
            _apply_staged_tree(rollback_dir, root, rollback_files)
            raise

        return {
            "ok": True,
            "dry_run": False,
            "archive_path": str(archive),
            "pre_restore_snapshot": pre_restore_info["archive_path"],
            "restored_files": verified["verified_files"],
            "total_bytes": verified["total_bytes"],
            "post_restore_offline_ok": True,
        }
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        if rollback_dir.exists():
            shutil.rmtree(rollback_dir, ignore_errors=True)
