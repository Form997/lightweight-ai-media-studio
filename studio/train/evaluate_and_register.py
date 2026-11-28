"""Evaluation auditing, registry/comparison logging, Vietnamese changelog, and atomic promotion."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from studio.core.budget import MIB, WeightBudgetAuditor
from studio.core.config import StudioConfig, load_config
from studio.core.manifest import (
    ActiveWeightManifest,
    VersionRegistryEntry,
    append_registry_entry,
    load_registry,
    sha256_file,
    validate_active_manifest,
    write_active_manifest,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _load_comparison_log(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": "1.0", "comparisons": []}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("comparisons"), list):
        return {"schema_version": "1.0", "comparisons": []}
    return raw


def _compute_metric_deltas(
    current_after: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for key, val in current_after.items():
        if key in baseline and isinstance(val, (int, float)) and isinstance(baseline[key], (int, float)):
            deltas[key] = round(float(val) - float(baseline[key]), 6)
    return deltas


def promote_version_to_active(
    version: str,
    version_dir: Path,
    cfg: StudioConfig,
    total_bytes: int,
    total_mb: float,
    total_params: int,
    sha256_map: dict[str, str],
    created_at_utc: str,
) -> ActiveWeightManifest:
    """Atomically copy versioned .pt weights into weights/active/ and update active_manifest.json."""
    root = cfg.repo_root or Path.cwd()
    active_dir = cfg.resolve_path("active_weights_dir")
    active_dir.mkdir(parents=True, exist_ok=True)

    target_files = set(sha256_map.keys())
    for existing in list(active_dir.iterdir()):
        if existing.is_file() and existing.name not in target_files:
            existing.unlink()

    for filename in sorted(target_files):
        src = version_dir / filename
        dst = active_dir / filename
        tmp = active_dir / f"{filename}.{os.getpid()}.tmp"
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)

    rel_active = active_dir.relative_to(root).as_posix()
    manifest = ActiveWeightManifest(
        active_version=version,
        weights_dir=rel_active,
        total_bytes=total_bytes,
        total_mb=total_mb,
        sha256_map=dict(sha256_map),
        created_at_utc=created_at_utc,
        total_params=total_params,
    )
    manifest_path = cfg.resolve_path("active_manifest")
    write_active_manifest(manifest, manifest_path)

    auditor = WeightBudgetAuditor(
        target_mb=cfg.weight_budget.target_mb,
        hard_ceiling_mb=cfg.weight_budget.hard_ceiling_mb,
        max_total_params=cfg.weight_budget.max_total_params,
        allowed_extensions=tuple(cfg.weight_budget.allowed_extensions),
        require_non_empty=True,
    )
    ok, errors = validate_active_manifest(manifest, base_dir=root, auditor=auditor)
    if not ok:
        raise RuntimeError("Active manifest validation failed after promotion: " + "; ".join(errors))
    return manifest


def _append_changelog_vn(changelog_path: Path, info: dict[str, Any]) -> None:
    changelog_path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Nhật ký phiên bản trọng số (CHANGELOG_VN)\n\n"
    existing = changelog_path.read_text(encoding="utf-8") if changelog_path.is_file() else header

    before_metrics = info["before_metrics"]
    after_metrics = info["after_metrics"]
    status_note = (
        "Đã kích hoạt vào weights/active/"
        if info["promoted"]
        else "Chỉ lưu bản ghi tại weights/versions/"
    )
    parent_note = info.get("parent_version") or "khởi tạo ngẫu nhiên"
    metric_rows = [
        f"  - `{k}`: `{before_metrics.get(k)}` -> `{after_metrics.get(k)}`"
        for k in sorted(after_metrics.keys())
    ]
    section = (
        f"## Phiên bản `{info['version']}` ({info['created_at_utc']})\n"
        "- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)\n"
        f"- **Seed / Epochs / Phiên bản tham chiếu**: `seed={info['seed']}`, `epochs={info['epochs']}`, `parent={parent_note}`\n"
        f"- **Quy mô trọng số**: `{info['total_params']:,}` tham số | `{info['total_decimal_mb']:.2f} MB` thập phân (`{info['total_mb']:.2f} MiB`, `{info['total_bytes']:,} bytes`) — Đạt ngưỡng <= 100 MiB\n"
        f"- **Tài nguyên đo thực tế**: Thời gian `{info['wall_time_sec']:.2f}s`, RAM đỉnh tiến trình `{info['peak_rss_mb']:.2f} MB`\n"
        f"- **Trạng thái kích hoạt**: `{status_note}`\n"
        "- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:\n"
        + "\n".join(metric_rows)
        + "\n"
    )

    updated = existing.rstrip() + "\n\n" + section
    tmp = changelog_path.with_name(f"{changelog_path.name}.{os.getpid()}.tmp")
    tmp.write_text(updated, encoding="utf-8")
    os.replace(tmp, changelog_path)


def evaluate_and_register(
    version: str,
    version_dir: Path,
    seed: int,
    epochs: int,
    dataset_sha256: str,
    before_metrics: dict[str, float],
    after_metrics: dict[str, float],
    wall_time_sec: float,
    peak_rss_mb: float,
    parent_version: str | None = None,
    promote: bool = False,
    cfg: StudioConfig | None = None,
) -> dict[str, Any]:
    """Audit versioned weights, record registry/comparison/changelog, and optionally promote."""
    studio_cfg = cfg or load_config()
    root = studio_cfg.repo_root or Path.cwd()
    created_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    auditor = WeightBudgetAuditor(
        target_mb=studio_cfg.weight_budget.target_mb,
        hard_ceiling_mb=studio_cfg.weight_budget.hard_ceiling_mb,
        max_total_params=studio_cfg.weight_budget.max_total_params,
        allowed_extensions=tuple(studio_cfg.weight_budget.allowed_extensions),
        require_non_empty=True,
    )
    report = auditor.audit_directory(version_dir, count_params=True, require_non_empty=True)
    auditor.assert_within_budget(report)

    sha256_map: dict[str, str] = {}
    for rec in report.files:
        sha256_map[rec.rel_path] = sha256_file(version_dir / rec.rel_path)

    total_bytes = int(report.total_bytes)
    total_mb = round(total_bytes / MIB, 4)
    total_decimal_mb = round(total_bytes / 1_000_000.0, 4)
    total_params = int(report.total_params or 0)

    registry_path = studio_cfg.resolve_path("registry")
    existing_registry = load_registry(registry_path)

    rel_version_dir = version_dir.resolve().relative_to(root.resolve()).as_posix()
    entry = VersionRegistryEntry(
        version=version,
        created_at_utc=created_at_utc,
        init_mode="scratch",
        seed=int(seed),
        dataset_sha256=dataset_sha256,
        total_bytes=total_bytes,
        total_mb=total_mb,
        total_params=total_params,
        weights_dir=rel_version_dir,
        sha256_map=sha256_map,
        parent_version=parent_version,
        metrics={
            "epochs": int(epochs),
            "wall_time_sec": round(float(wall_time_sec), 3),
            "peak_rss_mb": round(float(peak_rss_mb), 2),
            "total_decimal_mb": total_decimal_mb,
            "within_target": bool(report.within_target),
            "within_budget": bool(report.within_budget),
            "before": dict(before_metrics),
            "after": dict(after_metrics),
        },
    )
    append_registry_entry(registry_path, entry)

    # Determine comparison baseline (parent version if in registry, else before metrics)
    baseline_label = "random_init_baseline"
    baseline_metrics = dict(before_metrics)
    if parent_version:
        for prev in existing_registry.get("versions", []):
            if prev.get("version") == parent_version:
                prev_after = prev.get("metrics", {}).get("after")
                if isinstance(prev_after, dict):
                    baseline_label = f"version:{parent_version}"
                    baseline_metrics = {str(k): float(v) for k, v in prev_after.items()}
                break

    comp_path = studio_cfg.resolve_path("comparison_log")
    comp_log = _load_comparison_log(comp_path)
    comp_record = {
        "version": version,
        "created_at_utc": created_at_utc,
        "init_mode": "scratch",
        "seed": int(seed),
        "epochs": int(epochs),
        "baseline": baseline_label,
        "parent_version": parent_version,
        "wall_time_sec": round(float(wall_time_sec), 3),
        "peak_rss_mb": round(float(peak_rss_mb), 2),
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "total_decimal_mb": total_decimal_mb,
        "total_params": total_params,
        "before": dict(before_metrics),
        "after": dict(after_metrics),
        "delta_vs_before": _compute_metric_deltas(after_metrics, before_metrics),
        "delta_vs_baseline": _compute_metric_deltas(after_metrics, baseline_metrics),
    }
    comp_log["comparisons"].append(comp_record)
    _atomic_write_json(comp_path, comp_log)

    changelog_path = studio_cfg.resolve_path("weights_dir") / "CHANGELOG_VN.md"
    _append_changelog_vn(
        changelog_path,
        {
            "version": version,
            "created_at_utc": created_at_utc,
            "seed": seed,
            "epochs": epochs,
            "parent_version": parent_version,
            "total_bytes": total_bytes,
            "total_mb": total_mb,
            "total_decimal_mb": total_decimal_mb,
            "total_params": total_params,
            "wall_time_sec": wall_time_sec,
            "peak_rss_mb": peak_rss_mb,
            "before_metrics": before_metrics,
            "after_metrics": after_metrics,
            "promoted": promote,
        },
    )

    active_manifest_dict: dict[str, Any] | None = None
    if promote:
        manifest = promote_version_to_active(
            version=version,
            version_dir=version_dir,
            cfg=studio_cfg,
            total_bytes=total_bytes,
            total_mb=total_mb,
            total_params=total_params,
            sha256_map=sha256_map,
            created_at_utc=created_at_utc,
        )
        active_manifest_dict = manifest.to_dict()

    return {
        "ok": True,
        "version": version,
        "init_mode": "scratch",
        "seed": int(seed),
        "epochs": int(epochs),
        "parent_version": parent_version,
        "dataset_sha256": dataset_sha256,
        "weights_dir": rel_version_dir,
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "total_decimal_mb": total_decimal_mb,
        "total_params": total_params,
        "within_target": bool(report.within_target),
        "within_budget": bool(report.within_budget),
        "wall_time_sec": round(float(wall_time_sec), 3),
        "peak_rss_mb": round(float(peak_rss_mb), 2),
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "promoted": bool(promote),
        "active_manifest": active_manifest_dict,
    }
