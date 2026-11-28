"""Transactional active weight version switching with SHA-256 verification and rollback."""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from studio.core.budget import MIB, WeightBudgetAuditor, WeightBudgetExceededError
from studio.core.config import StudioConfig, load_config
from studio.core.manifest import (
    ActiveWeightManifest,
    ManifestError,
    load_active_manifest,
    load_registry,
    sha256_file,
    validate_active_manifest,
    write_active_manifest,
)

_VERSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class VersionSwitchError(RuntimeError):
    """Raised when version validation, budget check, or atomic activation fails."""


def validate_version_name(version: str) -> str:
    ver = str(version or "").strip()
    if not ver or ver in (".", "..") or not _VERSION_RE.fullmatch(ver):
        raise VersionSwitchError(
            f"Invalid version identifier '{version}'. Allowed: [A-Za-z0-9._-]+ (not '.' or '..')."
        )
    return ver


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def list_versions(cfg: StudioConfig | None = None) -> dict[str, Any]:
    studio_cfg = cfg or load_config()
    registry_path = studio_cfg.resolve_path("registry")
    manifest_path = studio_cfg.resolve_path("active_manifest")
    registry = load_registry(registry_path)

    active_version: str | None = registry.get("active_version")
    if manifest_path.is_file():
        try:
            active_version = load_active_manifest(manifest_path).active_version
        except ManifestError:
            pass

    return {
        "ok": True,
        "active_version": active_version,
        "versions": registry.get("versions", []),
    }


def activate_version(
    version: str,
    cfg: StudioConfig | None = None,
    verify_params: bool = True,
    require_registry: bool = True,
) -> dict[str, Any]:
    """Atomically activate weights/versions/<version>/ into weights/active/ with rollback."""
    studio_cfg = cfg or load_config()
    root = studio_cfg.repo_root or Path.cwd()
    ver = validate_version_name(version)

    versions_dir = studio_cfg.resolve_path("versions_dir")
    version_dir = (versions_dir / ver).resolve()
    try:
        version_dir.relative_to(versions_dir.resolve())
    except ValueError as exc:
        raise VersionSwitchError(f"Version path escapes versions_dir: {version_dir}") from exc

    if not version_dir.is_dir():
        raise VersionSwitchError(f"Version directory not found: {version_dir}")

    registry_path = studio_cfg.resolve_path("registry")
    registry = load_registry(registry_path)
    reg_entry: dict[str, Any] | None = None
    for item in registry.get("versions", []):
        if str(item.get("version")) == ver:
            reg_entry = item
            break

    if require_registry and reg_entry is None:
        raise VersionSwitchError(f"Version '{ver}' is not registered in {registry_path}")

    # Pre-switch verification against registry sha256_map if present
    verified_reg_sha_map: dict[str, str] | None = None
    if reg_entry is not None:
        expected_map = reg_entry.get("sha256_map")
        if not isinstance(expected_map, dict) or not expected_map:
            raise VersionSwitchError(f"Registry entry '{ver}' has invalid sha256_map.")
        expected_norm: dict[str, str] = {}
        actual_bytes = 0
        for rel_file, expected_sha in expected_map.items():
            if Path(rel_file).is_absolute() or ".." in Path(rel_file).parts:
                raise VersionSwitchError(f"Unsafe weight filename '{rel_file}' in registry.")
            norm_rel = Path(rel_file).as_posix()
            src = version_dir / rel_file
            if not src.is_file():
                raise VersionSwitchError(f"Missing weight file in {version_dir}: {rel_file}")
            actual_bytes += src.stat().st_size
            actual_sha = sha256_file(src)
            if actual_sha.lower() != str(expected_sha).lower():
                raise VersionSwitchError(
                    f"SHA-256 mismatch for {ver}/{rel_file}: expected {expected_sha}, got {actual_sha}"
                )
            expected_norm[norm_rel] = actual_sha
        weight_exts = {".pt", ".pth", ".safetensors", ".bin"} | {
            ext.lower() for ext in studio_cfg.weight_budget.allowed_extensions
        }
        unlisted = sorted(
            p.relative_to(version_dir).as_posix()
            for p in version_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in weight_exts
            and p.relative_to(version_dir).as_posix() not in expected_norm
        )
        if unlisted:
            raise VersionSwitchError(
                f"Unlisted weight file(s) found in {version_dir}: {', '.join(unlisted)}"
            )
        expected_bytes = int(reg_entry.get("total_bytes", actual_bytes))
        if actual_bytes != expected_bytes:
            raise VersionSwitchError(
                f"Total byte mismatch for {ver}: registry {expected_bytes}, actual {actual_bytes}"
            )
        verified_reg_sha_map = expected_norm

    auditor = WeightBudgetAuditor(
        target_mb=studio_cfg.weight_budget.target_mb,
        hard_ceiling_mb=studio_cfg.weight_budget.hard_ceiling_mb,
        max_total_params=studio_cfg.weight_budget.max_total_params,
        allowed_extensions=tuple(studio_cfg.weight_budget.allowed_extensions),
        require_non_empty=True,
    )
    try:
        budget_report = auditor.audit_directory(version_dir, count_params=verify_params, require_non_empty=True)
        auditor.assert_within_budget(budget_report)
    except WeightBudgetExceededError as exc:
        raise VersionSwitchError(f"Version '{ver}' failed budget audit: {exc}") from exc

    if verified_reg_sha_map is not None:
        sha256_map = dict(verified_reg_sha_map)
    else:
        sha256_map = {rec.rel_path: sha256_file(version_dir / rec.rel_path) for rec in budget_report.files}
    total_bytes = int(budget_report.total_bytes)
    total_mb = round(total_bytes / MIB, 4)
    total_params = (
        int(budget_report.total_params)
        if budget_report.total_params is not None
        else (int(reg_entry["total_params"]) if reg_entry and reg_entry.get("total_params") is not None else None)
    )
    created_at = (
        str(reg_entry.get("created_at_utc"))
        if reg_entry and reg_entry.get("created_at_utc")
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    weights_dir = studio_cfg.resolve_path("weights_dir")
    active_dir = studio_cfg.resolve_path("active_weights_dir")
    manifest_path = studio_cfg.resolve_path("active_manifest")

    pid = os.getpid()
    stage_dir = weights_dir / f".active_stage_{pid}"
    prev_dir = weights_dir / f".active_prev_{pid}"
    for d in (stage_dir, prev_dir):
        if d.exists():
            shutil.rmtree(d)

    prev_manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
    prev_registry_bytes = registry_path.read_bytes() if registry_path.is_file() else None

    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        for rel_file, expected_sha in sorted(sha256_map.items()):
            src = version_dir / rel_file
            dst = stage_dir / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if sha256_file(dst).lower() != expected_sha.lower():
                raise VersionSwitchError(f"Staged copy checksum mismatch for {rel_file}")

        rel_active = active_dir.resolve().relative_to(root.resolve()).as_posix()
        new_manifest = ActiveWeightManifest(
            active_version=ver,
            weights_dir=rel_active,
            total_bytes=total_bytes,
            total_mb=total_mb,
            sha256_map=sha256_map,
            created_at_utc=created_at,
            total_params=total_params,
        )

        had_active = active_dir.exists()
        if had_active:
            os.replace(active_dir, prev_dir)
        try:
            os.replace(stage_dir, active_dir)
            write_active_manifest(new_manifest, manifest_path)

            ok, errors = validate_active_manifest(new_manifest, base_dir=root, auditor=auditor)
            if not ok:
                raise VersionSwitchError("Post-switch validation failed: " + "; ".join(errors))

            if registry_path.is_file() or registry.get("versions"):
                updated_reg = dict(registry)
                updated_reg["active_version"] = ver
                updated_versions: list[dict[str, Any]] = []
                for item in updated_reg.get("versions", []):
                    item_copy = dict(item)
                    item_copy["is_active"] = str(item_copy.get("version")) == ver
                    updated_versions.append(item_copy)
                updated_reg["versions"] = updated_versions
                _atomic_write_json(registry_path, updated_reg)
        except Exception:
            if active_dir.exists():
                shutil.rmtree(active_dir, ignore_errors=True)
            if had_active and prev_dir.exists():
                os.replace(prev_dir, active_dir)
            if prev_manifest_bytes is not None:
                manifest_path.write_bytes(prev_manifest_bytes)
            elif manifest_path.exists():
                manifest_path.unlink(missing_ok=True)
            if prev_registry_bytes is not None:
                registry_path.write_bytes(prev_registry_bytes)
            raise

        if prev_dir.exists():
            shutil.rmtree(prev_dir, ignore_errors=True)
        return {
            "ok": True,
            "active_version": ver,
            "weights_dir": rel_active,
            "total_bytes": total_bytes,
            "total_mb": total_mb,
            "total_params": total_params,
            "sha256_map": sha256_map,
        }
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
