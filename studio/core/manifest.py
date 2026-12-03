"""SHA-256 streaming checksums, active weight manifests, and immutable version registry."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from studio.core.budget import WeightBudgetAuditor


class ManifestError(ValueError):
    """Raised when active_manifest.json or registry.json is invalid or tampered."""


@dataclass
class ActiveWeightManifest:
    active_version: str
    weights_dir: str
    total_bytes: int
    total_mb: float
    sha256_map: dict[str, str]
    created_at_utc: str = ""
    total_params: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VersionRegistryEntry:
    version: str
    created_at_utc: str
    init_mode: str
    seed: int
    dataset_sha256: str
    total_bytes: int
    total_mb: float
    total_params: int
    weights_dir: str
    sha256_map: dict[str, str]
    parent_version: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest using constant-memory streaming."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_active_manifest(path: Path | str) -> ActiveWeightManifest:
    target = Path(path)
    if not target.is_file():
        raise ManifestError(f"Active manifest not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Corrupt active manifest JSON at {target}: {exc}") from exc

    required = ("active_version", "weights_dir", "total_bytes", "total_mb", "sha256_map")
    for key in required:
        if key not in raw:
            raise ManifestError(f"Active manifest missing required field '{key}'")
    if not isinstance(raw["sha256_map"], dict):
        raise ManifestError("Active manifest 'sha256_map' must be an object")

    return ActiveWeightManifest(
        active_version=str(raw["active_version"]),
        weights_dir=str(raw["weights_dir"]),
        total_bytes=int(raw["total_bytes"]),
        total_mb=float(raw["total_mb"]),
        sha256_map={str(k): str(v) for k, v in raw["sha256_map"].items()},
        created_at_utc=str(raw.get("created_at_utc", "")),
        total_params=int(raw["total_params"]) if raw.get("total_params") is not None else None,
    )


CANONICAL_MODULE_FILES: dict[str, str] = {
    "SharedConditioner": "cond_vocab.pt",
    "ImgVAE": "image_gen.pt",
    "ImgFlowUNet": "image_gen.pt",
    "CharEncoder": "character_id.pt",
    "CharCrossAdapter": "character_id.pt",
    "SceneryLayerNet": "scenery_depth.pt",
    "TemporalMotionNet": "video_motion.pt",
    "MelGenerator": "music_audio.pt",
    "MelToWaveVocoder": "music_audio.pt",
}


def write_active_manifest(manifest: ActiveWeightManifest, path: Path | str) -> Path:
    payload = manifest.to_dict()
    payload["modules"] = {
        name: fname for name, fname in CANONICAL_MODULE_FILES.items() if fname in manifest.sha256_map
    }
    return _atomic_write_json(Path(path), payload)


def validate_active_manifest(
    manifest: ActiveWeightManifest,
    base_dir: Path | str,
    auditor: WeightBudgetAuditor | None = None,
) -> tuple[bool, list[str]]:
    """Verify active manifest fields, file existence, SHA-256 digests, and weight budget."""
    errors: list[str] = []
    if not manifest.active_version.strip():
        errors.append("active_version must be non-empty.")
    if not manifest.sha256_map:
        errors.append("sha256_map must contain at least one weight file.")

    base = Path(base_dir).resolve()
    weights_dir = Path(manifest.weights_dir)
    if not weights_dir.is_absolute():
        weights_dir = (base / weights_dir).resolve()

    try:
        weights_dir.relative_to(base)
    except ValueError:
        errors.append(f"weights_dir '{manifest.weights_dir}' escapes base directory.")
        return False, errors

    actual_total_bytes = 0
    listed_rel_paths: set[str] = set()
    for rel_file, expected_sha in manifest.sha256_map.items():
        if Path(rel_file).is_absolute() or ".." in Path(rel_file).parts:
            errors.append(f"Unsafe weight filename '{rel_file}' in sha256_map.")
            continue
        file_path = (weights_dir / rel_file).resolve()
        try:
            rel_posix = file_path.relative_to(weights_dir).as_posix()
        except ValueError:
            errors.append(f"Unsafe weight filename '{rel_file}' escapes weights_dir.")
            continue
        listed_rel_paths.add(rel_posix)
        if not file_path.is_file():
            errors.append(f"Missing weight file referenced by manifest: {file_path}")
            continue
        actual_total_bytes += file_path.stat().st_size
        actual_sha = sha256_file(file_path)
        if actual_sha.lower() != expected_sha.lower():
            errors.append(
                f"SHA-256 mismatch for '{rel_file}': expected {expected_sha}, got {actual_sha}"
            )

    if actual_total_bytes != manifest.total_bytes:
        errors.append(
            f"total_bytes mismatch: manifest declares {manifest.total_bytes}, actual is {actual_total_bytes}"
        )

    bud = auditor or WeightBudgetAuditor(require_non_empty=True)
    report = bud.audit_directory(weights_dir, count_params=False, require_non_empty=True)
    if not report.within_budget:
        errors.extend(report.violations)

    if weights_dir.is_dir():
        weight_exts = {".safetensors", ".pt", ".pth"} | {e.lower() for e in bud.allowed_extensions}
        for disk_file in sorted(weights_dir.rglob("*")):
            if not disk_file.is_file():
                continue
            if disk_file.suffix.lower() not in weight_exts:
                continue
            disk_rel = disk_file.relative_to(weights_dir).as_posix()
            if disk_rel not in listed_rel_paths:
                errors.append(
                    f"Unexpected unlisted weight file '{disk_rel}' in {weights_dir} missing from sha256_map."
                )

    return len(errors) == 0, errors


def load_registry(path: Path | str) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        return {"schema_version": "1.0", "versions": []}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Corrupt registry JSON at {target}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("versions"), list):
        raise ManifestError(f"Registry at {target} must contain a 'versions' list.")
    return raw


def append_registry_entry(path: Path | str, entry: VersionRegistryEntry) -> dict[str, Any]:
    target = Path(path)
    registry = load_registry(target)
    existing_versions = {str(v.get("version")) for v in registry["versions"]}
    if entry.version in existing_versions:
        raise ManifestError(f"Duplicate version '{entry.version}' already exists in registry.")
    registry["versions"].append(entry.to_dict())
    _atomic_write_json(target, registry)
    return registry
