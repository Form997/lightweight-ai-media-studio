"""Offline overview report builder for trainable weights, verified data sources, and GitHub references."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from studio.core.config import StudioConfig, load_config

_WEIGHT_ROLES_VI: dict[str, str] = {
    "cond_vocab.pt": "Bộ mã hóa văn bản/mô tả điều kiện (prompt)",
    "image_gen.pt": "Tạo sinh & biến đổi ảnh 64x64 (VAE + Rectified-Flow U-Net)",
    "character_id.pt": "Khóa nhận diện & giữ đồng nhất nhân vật xuyên suốt khung hình",
    "scenery_depth.pt": "Tách lớp chiều sâu phong cảnh gần / trung / xa / tùy chỉnh",
    "video_motion.pt": "Dự đoán chuyển động & nội suy khung hình video (2x/4x)",
    "music_audio.pt": "Tạo sinh & xử lý âm nhạc / phổ âm thanh (Mel spectrogram)",
}


def build_studio_overview(repo_root: Path | None = None, cfg: StudioConfig | None = None) -> dict[str, Any]:
    """Assemble structured 3-table overview of active weights, verified data sources, and GitHub references."""
    if cfg is None:
        cfg = load_config(repo_root=repo_root)
    root = cfg.repo_root

    active_manifest_path = root / "weights" / "active_manifest.json"
    active_weights_dir = root / "weights" / "active"
    sources_manifest_path = root / "sources" / "manifest.json"

    weights_table: list[dict[str, Any]] = []
    active_version = "unknown"
    total_bytes = 0
    total_mb = 0.0
    total_params = 0

    if active_manifest_path.is_file():
        am = json.loads(active_manifest_path.read_text(encoding="utf-8"))
        active_version = str(am.get("active_version", "unknown"))
        total_bytes = int(am.get("total_bytes", 0))
        total_mb = float(am.get("total_mb", 0.0))
        total_params = int(am.get("total_params", 0))
        sha_map = am.get("sha256_map", {}) or {}
        for fname in sorted(sha_map.keys()):
            fpath = active_weights_dir / fname
            size_bytes = int(fpath.stat().st_size) if fpath.is_file() else 0
            weights_table.append(
                {
                    "filename": fname,
                    "role_vi": _WEIGHT_ROLES_VI.get(fname, "Mô-đun trọng số huấn luyện từ đầu"),
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "trainable_from_scratch": True,
                    "sha256_short": str(sha_map[fname])[:8],
                    "sha256": str(sha_map[fname]),
                }
            )

    train_sources: list[dict[str, Any]] = []
    github_refs: list[dict[str, Any]] = []

    if sources_manifest_path.is_file():
        sm = json.loads(sources_manifest_path.read_text(encoding="utf-8"))
        for entry in sm.get("entries", []):
            item = {
                "id": str(entry.get("id", "")),
                "kind": str(entry.get("kind", "")),
                "modality": str(entry.get("modality", "")),
                "license_spdx": str(entry.get("license_spdx", "")),
                "canonical_url": str(entry.get("canonical_url", "")),
                "attribution_text": str(entry.get("attribution_text", "")),
                "usage_scope": str(entry.get("usage_scope", "")),
                "tags": list(entry.get("tags", []) or []),
            }
            if item["usage_scope"] == "architecture_study_only" or item["kind"] == "reference_repo":
                github_refs.append(item)
            else:
                train_sources.append(item)

    return {
        "ok": True,
        "active_version": active_version,
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "total_params": total_params,
        "weights_count": len(weights_table),
        "train_sources_count": len(train_sources),
        "github_refs_count": len(github_refs),
        "weights": weights_table,
        "train_sources": train_sources,
        "github_refs": github_refs,
    }


def export_overview_markdown(out_path: Path | None = None, repo_root: Path | None = None) -> dict[str, Any]:
    """Render the 3-table overview to a readable Vietnamese Markdown report."""
    cfg = load_config(repo_root=repo_root)
    overview = build_studio_overview(cfg=cfg)
    target = Path(out_path) if out_path is not None else (cfg.repo_root / "docs_vi" / "BANG_TONG_HOP_NGUON_VA_TRONG_SO.md")
    target.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Bảng Tổng Hợp Trọng Số & Nguồn Dữ Liệu Hợp Pháp",
        "",
        f"- **Phiên bản trọng số đang chạy:** `{overview['active_version']}`",
        f"- **Tổng dung lượng trọng số:** `{overview['total_mb']} MiB` ({overview['total_params']:,} tham số)",
        f"- **Số nguồn dữ liệu huấn luyện thật:** `{overview['train_sources_count']}`",
        f"- **Số kho GitHub tham khảo nguyên lý (không sao chép):** `{overview['github_refs_count']}`",
        "",
        "## 1. Bảng Trọng Số Có Thể Huấn Luyện Lại Từ Đầu",
        "",
        "| Tệp trọng số | Dung lượng (MiB) | Vai trò | Huấn luyện từ đầu | SHA-256 |",
        "| :--- | :---: | :--- | :---: | :--- |",
    ]
    for w in overview["weights"]:
        lines.append(
            f"| `{w['filename']}` | {w['size_mb']} | {w['role_vi']} | Có | `{w['sha256_short']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Bảng Nguồn Dữ Liệu Huấn Luyện Thật Đã Xác Minh",
            "",
            "| Mã nguồn | Loại | Giấy phép | Mô tả nguồn gốc |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for s in overview["train_sources"]:
        lines.append(f"| `{s['id']}` | {s['modality']} | `{s['license_spdx']}` | {s['attribution_text']} |")

    lines.extend(
        [
            "",
            "## 3. Bảng Kho GitHub Tham Khảo Nguyên Lý (Chỉ Học Hỏi)",
            "",
            "| Mã tham khảo | Giấy phép | Mô tả |",
            "| :--- | :--- | :--- |",
        ]
    )
    for g in overview["github_refs"]:
        lines.append(f"| `{g['id']}` | `{g['license_spdx']}` | {g['attribution_text']} |")

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"ok": True, "path": str(target), "overview": overview}
