"""Opaque-box quality rubrics for Lightweight Multimodal Studio (100% stdlib + harness.py)."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Optional, Sequence

from tests.e2e import harness


# ---------------------------------------------------------------------------
# Internal Visual Feature Extraction (64x64 normalized pure-Python grid)
# ---------------------------------------------------------------------------

def _quantized_rgb_hist(
    pixels: list[tuple[int, int, int]],
    indices: Sequence[int],
    bins_per_channel: int = 16,
) -> list[float]:
    hist = [0.0] * (bins_per_channel * 3)
    div = 256.0 / bins_per_channel
    count = max(len(indices), 1)
    for idx in indices:
        r, g, b = pixels[idx]
        rb = min(bins_per_channel - 1, int(r / div))
        gb = min(bins_per_channel - 1, int(g / div))
        bb = min(bins_per_channel - 1, int(b / div))
        hist[rb] += 1.0
        hist[bins_per_channel + gb] += 1.0
        hist[2 * bins_per_channel + bb] += 1.0
    return [v / count for v in hist]


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _pearson_or_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    ma = sum(a) / n
    mb = sum(b) / n
    da = [x - ma for x in a]
    db = [y - mb for y in b]
    va = sum(x * x for x in da)
    vb = sum(y * y for y in db)
    if va <= 1e-12 or vb <= 1e-12:
        return _cosine_sim(a, b)
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(da, db)) / math.sqrt(va * vb)))


def _l1_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))


def _extract_frame_features(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    info = harness.validate_png_file(p)
    if not info["valid"]:
        return {"valid": False, "is_solid": False, "path": str(p), "error": info["error"]}

    w, h, rgb_bytes = harness.read_png_rgb(p)
    dw, dh, pixels = harness.downsample_rgb(w, h, rgb_bytes, max_dim=64)
    lumas = [(0.299 * r + 0.587 * g + 0.114 * b) / 255.0 for (r, g, b) in pixels]

    # Center box: x in [25%..75%), y in [20%..80%)
    cx0, cx1 = int(dw * 0.25), max(int(dw * 0.75), int(dw * 0.25) + 1)
    cy0, cy1 = int(dh * 0.20), max(int(dh * 0.80), int(dh * 0.20) + 1)
    center_indices = [y * dw + x for y in range(cy0, cy1) for x in range(cx0, cx1)]
    all_indices = list(range(dw * dh))

    center_hist = _quantized_rgb_hist(pixels, center_indices, bins_per_channel=16)
    full_hist = _quantized_rgb_hist(pixels, all_indices, bins_per_channel=16)

    # 4x4 spatial cell mean RGB vector (48 floats, normalized 0..1)
    grid_rgb: list[float] = []
    for gy in range(4):
        y0 = int(gy * dh / 4)
        y1 = max(int((gy + 1) * dh / 4), y0 + 1)
        for gx in range(4):
            x0 = int(gx * dw / 4)
            x1 = max(int((gx + 1) * dw / 4), x0 + 1)
            sr = sg = sb = cnt = 0.0
            for yy in range(y0, y1):
                row = yy * dw
                for xx in range(x0, x1):
                    r, g, b = pixels[row + xx]
                    sr += r
                    sg += g
                    sb += b
                    cnt += 1.0
            scale = 255.0 * max(cnt, 1.0)
            grid_rgb.extend((sr / scale, sg / scale, sb / scale))

    # Center vs border edge density & center contrast
    ex0, ex1 = int(dw * 0.25), max(int(dw * 0.75), int(dw * 0.25) + 2)
    ey0, ey1 = int(dh * 0.25), max(int(dh * 0.75), int(dh * 0.25) + 2)
    center_edges: list[float] = []
    border_edges: list[float] = []
    horizon_edges: list[float] = []
    center_lumas: list[float] = []

    hy0, hy1 = int(dh * 0.34), max(int(dh * 0.66), int(dh * 0.34) + 1)
    for y in range(dh - 1):
        row = y * dw
        for x in range(dw - 1):
            c = lumas[row + x]
            grad = abs(lumas[row + x + 1] - c) + abs(lumas[row + dw + x] - c)
            in_center = (ex0 <= x < ex1) and (ey0 <= y < ey1)
            if in_center:
                center_edges.append(grad)
                center_lumas.append(c)
            else:
                border_edges.append(grad)
            if hy0 <= y < hy1:
                horizon_edges.append(grad)

    center_edge_density = sum(center_edges) / max(len(center_edges), 1)
    border_edge_density = sum(border_edges) / max(len(border_edges), 1)
    horizon_edge_energy = sum(horizon_edges) / max(len(horizon_edges), 1)
    center_to_border_edge_ratio = center_edge_density / max(border_edge_density, 1e-4)

    mc = sum(center_lumas) / max(len(center_lumas), 1)
    center_contrast = math.sqrt(
        sum((v - mc) ** 2 for v in center_lumas) / max(len(center_lumas), 1)
    )

    top_rows = max(int(dh * 0.35), 1)
    bot_start = min(int(dh * 0.65), dh - 1)
    top_luma = sum(lumas[: top_rows * dw]) / max(top_rows * dw, 1)
    bot_slice = lumas[bot_start * dw :]
    bottom_luma = sum(bot_slice) / max(len(bot_slice), 1)
    vertical_luma_gradient = abs(top_luma - bottom_luma)

    top_pixels = pixels[: top_rows * dw]
    top_blue_ratio = sum(
        b / max(r + g + b, 1) for (r, g, b) in top_pixels
    ) / max(len(top_pixels), 1)

    return {
        "valid": True,
        "is_solid": bool(info["is_solid"]),
        "edge_energy": float(info["edge_energy"]),
        "center_hist": center_hist,
        "full_hist": full_hist,
        "grid_rgb": grid_rgb,
        "center_edge_density": center_edge_density,
        "border_edge_density": border_edge_density,
        "center_to_border_edge_ratio": center_to_border_edge_ratio,
        "center_contrast": center_contrast,
        "vertical_luma_gradient": vertical_luma_gradient,
        "top_blue_ratio": top_blue_ratio,
        "horizon_edge_energy": horizon_edge_energy,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Rubric 1A: Character Consistency
# ---------------------------------------------------------------------------

def evaluate_character_consistency(
    same_char_frames: Sequence[Path | str],
    diff_char_frames: Optional[Sequence[Path | str]] = None,
) -> dict[str, Any]:
    """Evaluate temporal/identity coherence across same-character frames & optional divergence."""
    failures: list[str] = []
    same_list = list(same_char_frames)
    feats: list[dict[str, Any]] = [_extract_frame_features(p) for p in same_list]

    valid_count = sum(1 for f in feats if f["valid"])
    non_solid_count = sum(1 for f in feats if f["valid"] and not f["is_solid"])

    if len(same_list) < 2:
        failures.append("Need >= 2 frames for temporal character consistency")
    for idx, f in enumerate(feats):
        if not f["valid"]:
            failures.append(f"Invalid PNG in same_char_frames[{idx}]: {f.get('error')}")
        elif f["is_solid"]:
            failures.append(f"Degenerate solid frame in same_char_frames[{idx}]")

    same_hist_sims: list[float] = []
    same_grid_corrs: list[float] = []
    same_edge_sims: list[float] = []

    if len(feats) >= 2 and all(f["valid"] for f in feats):
        for i in range(len(feats) - 1):
            a, b = feats[i], feats[i + 1]
            same_hist_sims.append(_cosine_sim(a["center_hist"], b["center_hist"]))
            same_grid_corrs.append(_pearson_or_cosine(a["grid_rgb"], b["grid_rgb"]))
            ea, eb = a["center_edge_density"], b["center_edge_density"]
            same_edge_sims.append(1.0 - abs(ea - eb) / max(ea, eb, 1e-6))

    mean_hist_sim = sum(same_hist_sims) / len(same_hist_sims) if same_hist_sims else 0.0
    min_pair_hist_sim = min(same_hist_sims) if same_hist_sims else 0.0
    mean_grid_corr = sum(same_grid_corrs) / len(same_grid_corrs) if same_grid_corrs else 0.0
    mean_edge_sim = sum(same_edge_sims) / len(same_edge_sims) if same_edge_sims else 0.0

    if not failures:
        if mean_hist_sim < 0.72:
            failures.append(f"same_char_hist_sim {mean_hist_sim:.3f} < 0.72")
        if min_pair_hist_sim < 0.55:
            failures.append(f"min_pair_hist_sim {min_pair_hist_sim:.3f} < 0.55")
        if mean_grid_corr < 0.60:
            failures.append(f"same_char_grid_corr {mean_grid_corr:.3f} < 0.60")

    cross_char_hist_sim: Optional[float] = None
    identity_separation: Optional[float] = None

    if diff_char_frames is not None and len(diff_char_frames) > 0:
        diff_feats = [_extract_frame_features(p) for p in diff_char_frames]
        for idx, df in enumerate(diff_feats):
            if not df["valid"]:
                failures.append(f"Invalid PNG in diff_char_frames[{idx}]: {df.get('error')}")
            elif df["is_solid"]:
                failures.append(f"Degenerate solid frame in diff_char_frames[{idx}]")

        if all(f["valid"] for f in feats) and all(df["valid"] for df in diff_feats):
            cross_sims = [
                _cosine_sim(sf["center_hist"], df["center_hist"])
                for sf in feats
                for df in diff_feats
            ]
            cross_char_hist_sim = round(sum(cross_sims) / max(len(cross_sims), 1), 4)
            identity_separation = round(mean_hist_sim - cross_char_hist_sim, 4)
            if identity_separation < 0.05:
                failures.append(
                    f"Insufficient character identity separation: {identity_separation:.3f} < 0.05"
                )

    return {
        "passed": len(failures) == 0,
        "frame_count": len(same_list),
        "valid_png_count": valid_count,
        "non_solid_count": non_solid_count,
        "same_char_hist_sim": round(mean_hist_sim, 4),
        "min_pair_hist_sim": round(min_pair_hist_sim, 4),
        "same_char_grid_corr": round(mean_grid_corr, 4),
        "same_char_edge_sim": round(mean_edge_sim, 4),
        "cross_char_hist_sim": cross_char_hist_sim,
        "identity_separation": identity_separation,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Rubric 1B: Scenery Mode (Near / Far / Custom)
# ---------------------------------------------------------------------------

def _aggregate_mode_features(
    frames: Sequence[Path | str], label: str, failures: list[str]
) -> Optional[dict[str, Any]]:
    frame_list = list(frames)
    if not frame_list:
        failures.append(f"Empty frame list for scenery mode {label!r}")
        return None
    feats = [_extract_frame_features(p) for p in frame_list]
    for idx, f in enumerate(feats):
        if not f["valid"]:
            failures.append(f"Invalid PNG in {label}[{idx}]: {f.get('error')}")
        elif f["is_solid"] or f["edge_energy"] <= 0.005:
            failures.append(f"Degenerate/solid PNG in {label}[{idx}]")
    if any(not f["valid"] for f in feats):
        return None

    n = float(len(feats))
    hist_len = len(feats[0]["full_hist"])
    mean_hist = [sum(f["full_hist"][i] for f in feats) / n for i in range(hist_len)]
    return {
        "frame_count": len(feats),
        "edge_energy": round(sum(f["edge_energy"] for f in feats) / n, 6),
        "center_edge_density": round(sum(f["center_edge_density"] for f in feats) / n, 6),
        "border_edge_density": round(sum(f["border_edge_density"] for f in feats) / n, 6),
        "center_to_border_edge_ratio": round(
            sum(f["center_to_border_edge_ratio"] for f in feats) / n, 4
        ),
        "center_contrast": round(sum(f["center_contrast"] for f in feats) / n, 6),
        "vertical_luma_gradient": round(sum(f["vertical_luma_gradient"] for f in feats) / n, 6),
        "top_blue_ratio": round(sum(f["top_blue_ratio"] for f in feats) / n, 4),
        "horizon_edge_energy": round(sum(f["horizon_edge_energy"] for f in feats) / n, 6),
        "full_hist": mean_hist,
    }


def _scenery_feature_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    d_ced = abs(a["center_edge_density"] - b["center_edge_density"]) / max(
        a["center_edge_density"], b["center_edge_density"], 0.02
    )
    d_con = abs(a["center_contrast"] - b["center_contrast"]) / max(
        a["center_contrast"], b["center_contrast"], 0.05
    )
    d_vlg = abs(a["vertical_luma_gradient"] - b["vertical_luma_gradient"]) / max(
        a["vertical_luma_gradient"], b["vertical_luma_gradient"], 0.05
    )
    d_cbr = abs(a["center_to_border_edge_ratio"] - b["center_to_border_edge_ratio"]) / max(
        a["center_to_border_edge_ratio"], b["center_to_border_edge_ratio"], 0.5
    )
    d_hist = _l1_dist(a["full_hist"], b["full_hist"]) / 6.0  # sum of 3 normalized channels <= 6
    return round((d_ced + d_con + d_vlg + d_cbr + d_hist) / 5.0, 4)


def _check_single_scenery_sanity(
    m: dict[str, Any], selected_mode: str, failures: list[str]
) -> None:
    if selected_mode == "near":
        if (
            m["center_edge_density"] < 0.015
            or m["center_to_border_edge_ratio"] < 1.15
            or (m["vertical_luma_gradient"] > 0.25 and m["center_edge_density"] < 0.05)
        ):
            failures.append(
                "Near scenery lacks foreground center salience/detail "
                f"(center_edge_density={m['center_edge_density']}, "
                f"ratio={m['center_to_border_edge_ratio']}, contrast={m['center_contrast']})"
            )
    elif selected_mode == "far":
        if (
            m["vertical_luma_gradient"] < 0.05
            or m["center_to_border_edge_ratio"] > 2.5
        ):
            failures.append(
                "Far scenery lacks horizon/spatial gradient or is center-cluttered "
                f"(vgrad={m['vertical_luma_gradient']}, ratio={m['center_to_border_edge_ratio']})"
            )
    elif selected_mode == "custom":
        if m["center_contrast"] < 0.02:
            failures.append(
                f"Custom scenery lacks measurable visual contrast ({m['center_contrast']})"
            )


def evaluate_scenery_mode(
    near_frames: Sequence[Path | str],
    far_frames: Optional[Sequence[Path | str] | str] = None,
    custom_frames: Optional[Sequence[Path | str]] = None,
    mode: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate scenery mode adherence (supports both comparative and single-mode calls)."""
    if isinstance(far_frames, str) and mode is None:
        mode = far_frames
        far_frames = None

    failures: list[str] = []
    mode_metrics: dict[str, dict[str, Any]] = {}
    near_vs_far_distance: Optional[float] = None
    custom_distinct: Optional[bool] = None

    # Single-mode evaluation
    if far_frames is None:
        selected_mode = (mode or "near").lower().strip()
        if selected_mode not in {"near", "far", "custom"}:
            failures.append(f"Unsupported scenery mode: {selected_mode!r}")
            return {
                "passed": False,
                "mode_metrics": mode_metrics,
                "near_vs_far_distance": None,
                "custom_distinct": None,
                "failures": failures,
            }

        m = _aggregate_mode_features(near_frames, selected_mode, failures)
        if m is not None:
            mode_metrics[selected_mode] = {k: v for k, v in m.items() if k != "full_hist"}
            if not failures:
                _check_single_scenery_sanity(m, selected_mode, failures)

        return {
            "passed": len(failures) == 0,
            "mode_metrics": mode_metrics,
            "near_vs_far_distance": near_vs_far_distance,
            "custom_distinct": custom_distinct,
            "failures": failures,
        }

    # Comparative mode: near_frames vs far_frames (+ optional custom_frames)
    near_m = _aggregate_mode_features(near_frames, "near", failures)
    far_m = _aggregate_mode_features(far_frames, "far", failures)
    if near_m is not None:
        mode_metrics["near"] = {k: v for k, v in near_m.items() if k != "full_hist"}
    if far_m is not None:
        mode_metrics["far"] = {k: v for k, v in far_m.items() if k != "full_hist"}

    if near_m is not None and far_m is not None and not failures:
        _check_single_scenery_sanity(near_m, "near", failures)
        _check_single_scenery_sanity(far_m, "far", failures)
        near_vs_far_distance = _scenery_feature_distance(near_m, far_m)
        if near_vs_far_distance < 0.12:
            failures.append(
                f"Near and Far scenery are visually indistinguishable (dist={near_vs_far_distance} < 0.12)"
            )
        directional_ok = (
            near_m["center_edge_density"] > far_m["center_edge_density"]
            or near_m["center_contrast"] > far_m["center_contrast"]
            or near_m["center_to_border_edge_ratio"] > far_m["center_to_border_edge_ratio"]
            or far_m["vertical_luma_gradient"] > near_m["vertical_luma_gradient"]
        )
        if not directional_ok:
            failures.append(
                "Near vs Far directional invariant failed (near should show stronger center detail/contrast "
                "or far should show stronger vertical horizon gradient)"
            )

    if custom_frames is not None and len(custom_frames) > 0:
        custom_m = _aggregate_mode_features(custom_frames, "custom", failures)
        if custom_m is not None:
            mode_metrics["custom"] = {k: v for k, v in custom_m.items() if k != "full_hist"}
            if near_m is not None and far_m is not None and not failures:
                _check_single_scenery_sanity(custom_m, "custom", failures)
                d_near = _scenery_feature_distance(custom_m, near_m)
                d_far = _scenery_feature_distance(custom_m, far_m)
                custom_distinct = min(d_near, d_far) >= 0.05 and max(d_near, d_far) >= 0.08
                if not custom_distinct:
                    failures.append(
                        f"Custom scenery does not differ measurably from near/far (d_near={d_near}, d_far={d_far})"
                    )

    return {
        "passed": len(failures) == 0,
        "mode_metrics": mode_metrics,
        "near_vs_far_distance": near_vs_far_distance,
        "custom_distinct": custom_distinct,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Rubric 2: Comprehensive Vietnamese Non-Coder Documentation
# ---------------------------------------------------------------------------

_VI_DIACRITICS = set(
    "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
)

_LIFECYCLE_STAGES: dict[str, list[str]] = {
    "bootstrap": [r"bootstrap\.ps1", r"\.venv", r"cài\s+đặt", r"khởi\s+động", r"100\s*mb"],
    "sources": [r"manifest\.json", r"verify-sources", r"check-originality", r"giấy\s+phép", r"cc0|cc-by", r"nguồn"],
    "retrain": [r"prepare-data", r"train-scratch", r"huấn\s+luyện\s+lại", r"registry\.json", r"comparison_log\.json"],
    "media_dual": [r"run-image", r"run-video", r"run-music", r"nhập", r"tạo\s+sinh", r"đồng\s+nhất\s+nhân\s+vật", r"phong\s+cảnh"],
    "frames_social": [r"edit-frames", r"timeline\.json", r"khung\s+hình", r"9:16|16:9|1:1|4:5"],
    "backup_offline": [r"\bbackup\b", r"\brestore\b", r"sao\s+lưu", r"khôi\s+phục", r"verify-offline", r"ngoại\s+tuyến"],
    "web_ui": [r"\bserve\b", r"127\.0\.0\.1", r"giao\s+diện\s+web|trình\s+duyệt", r"ui_layout\.json"],
}

_CONCEPTS: list[tuple[str, str]] = [
    ("weights", r"(?:weights?|trọng\s+số)"),
    ("epoch", r"\bepochs?\b"),
    ("seed", r"\bseed\b"),
    ("fps", r"\bfps\b"),
    ("lufs", r"\blufs\b"),
    ("sha256", r"sha-?256"),
    ("manifest", r"\bmanifest\b"),
    ("license", r"(?:license|giấy\s+phép|spdx)"),
    ("offline", r"(?:offline|ngoại\s+tuyến)"),
    ("preset", r"(?:preset|tỉ\s+lệ|tỷ\s+lệ)"),
]

_EXPLAIN_CUES = re.compile(
    r"(?:nghĩa\s+là|tức\s+là|đơn\s+giản|hiểu\s+nôm\s+na|giống\s+như|như\s+là|dùng\s+để|cho\s+biết|là\s+gì|giải\s+thích)",
    re.IGNORECASE,
)
_EXAMPLE_CUES = re.compile(
    r"(?:ví\s+dụ|chẳng\s+hạn|tưởng\s+tượng|như\s+một|như\s+cuốn|như\s+chìa\s+khóa|vd:|14\s*lufs|24\s*fps|9:16|100\s*mb|42\b)",
    re.IGNORECASE,
)

_CANONICAL_CLI_SUBCOMMANDS = {
    "verify-sources",
    "check-originality",
    "prepare-data",
    "train-scratch",
    "audit-weights",
    "run-image",
    "run-video",
    "run-music",
    "edit-frames",
    "backup",
    "restore",
    "verify-offline",
    "serve",
}

_CANONICAL_PATHS = [
    "sources/manifest.json",
    "weights/active_manifest.json",
    "weights/registry.json",
    "weights/comparison_log.json",
    "backups/",
    "docs_vi/",
]

_CANONICAL_STUDIO_SUBPACKAGES = {
    "cli.py",
    "__init__.py",
    "core",
    "data",
    "models",
    "train",
    "pipeline",
    "ops",
    "server",
    "ui",
}


def evaluate_non_coder_docs(docs_dir: Path | str, readme_path: Path | str) -> dict[str, Any]:
    """Audit Vietnamese non-coder docs across lifecycle, glossary/examples, actionability, and contract fidelity."""
    d_dir = Path(docs_dir)
    r_path = Path(readme_path)
    failures: list[str] = []
    per_file_stats: dict[str, dict[str, Any]] = {}

    if not r_path.is_file():
        failures.append(f"Missing README file: {r_path}")
    if not d_dir.is_dir():
        failures.append(f"Missing docs directory: {d_dir}")

    chapter_files: list[Path] = []
    if d_dir.is_dir():
        for idx in range(7):
            matches = sorted(d_dir.glob(f"0{idx}_*.md"))
            if not matches:
                failures.append(f"Missing chapter file matching 0{idx}_*.md in {d_dir}")
            else:
                chapter_files.append(matches[0])

    all_texts: list[str] = []
    chapter_texts: list[str] = []
    total_words = 0

    for fp in ([r_path] if r_path.is_file() else []) + chapter_files:
        try:
            text = fp.read_text(encoding="utf-8")
        except OSError as exc:
            failures.append(f"Unreadable doc file {fp}: {exc}")
            continue
        words = re.findall(r"\S+", text)
        wc = len(words)
        alpha_chars = [ch for ch in text if ch.isalpha()]
        vi_chars = [ch for ch in alpha_chars if ch in _VI_DIACRITICS]
        vi_ratio = len(vi_chars) / max(len(alpha_chars), 1)
        has_stub = bool(re.search(r"\b(?:TODO|TBD|Lorem\s+ipsum)\b", text, re.IGNORECASE))
        uniq_lines_ch = {
            re.sub(r"\s+", " ", ln.strip().lower())
            for ln in text.splitlines()
            if ln.strip()
        }

        per_file_stats[fp.name] = {
            "words": wc,
            "vi_diacritic_ratio": round(vi_ratio, 4),
            "has_placeholder_stub": has_stub,
        }
        if fp != r_path and wc < 150:
            failures.append(f"Doc chapter {fp.name} too short ({wc} words < 150)")
        if fp != r_path and wc >= 150 and len(uniq_lines_ch) < 4:
            failures.append(
                f"Doc chapter {fp.name} padded with repetitive lines ({len(uniq_lines_ch)} unique lines < 4)"
            )
        if vi_ratio < 0.03:
            failures.append(f"Doc file {fp.name} lacks Vietnamese diacritics (ratio={vi_ratio:.4f} < 0.03)")
        if has_stub:
            failures.append(f"Doc file {fp.name} contains TODO/TBD/Lorem placeholder")
        all_texts.append(text)
        if fp != r_path:
            chapter_texts.append(text)
        total_words += wc

    if chapter_files and total_words < 2000:
        failures.append(f"Combined documentation too brief ({total_words} words < 2000)")

    combined = "\n\n".join(all_texts)
    chapters_combined = "\n\n".join(chapter_texts) if chapter_texts else combined

    if chapter_texts:
        all_nonempty_lines = [
            re.sub(r"\s+", " ", ln.strip().lower())
            for ln in combined.splitlines()
            if ln.strip()
        ]
        uniq_corpus_lines = set(all_nonempty_lines)
        uniq_corpus_words = set(re.findall(r"\w+", combined.lower()))
        dedup_line_words = sum(len(ln.split()) for ln in uniq_corpus_lines)
        line_diversity = len(uniq_corpus_lines) / max(len(all_nonempty_lines), 1)
        if (
            len(uniq_corpus_words) < 200
            or len(uniq_corpus_lines) < 25
            or dedup_line_words < 400
            or line_diversity < 0.14
        ):
            failures.append(
                "Documentation appears padded with repetitive low-entropy text "
                f"(uniq_words={len(uniq_corpus_words)}, uniq_lines={len(uniq_corpus_lines)}, "
                f"dedup_words={dedup_line_words}, line_diversity={line_diversity:.3f})"
            )

    # Dimension A: 7 Lifecycle Stages (weight 0.30)
    missing_stages: list[str] = []
    for stage, patterns in _LIFECYCLE_STAGES.items():
        hits = sum(1 for pat in patterns if re.search(pat, chapters_combined, re.IGNORECASE))
        if hits < 2:
            missing_stages.append(stage)
    stage_score = (len(_LIFECYCLE_STAGES) - len(missing_stages)) / len(_LIFECYCLE_STAGES)
    if missing_stages:
        failures.append(f"Missing lifecycle coverage for stages: {missing_stages}")

    if chapter_texts:
        substantive_chapters = 0
        for ctext in chapter_texts:
            ch_stages = sum(
                1
                for patterns in _LIFECYCLE_STAGES.values()
                if sum(1 for pat in patterns if re.search(pat, ctext, re.IGNORECASE)) >= 2
            )
            ch_steps = {
                re.sub(r"\s+", " ", m.group(1).strip().lower())
                for m in re.finditer(
                    r"(?:^|\n)\s*(?:bước\s+\d+[.:]?|\d+\.)\s+([^\n]+)",
                    ctext,
                    re.IGNORECASE,
                )
                if len(m.group(1).split()) >= 4
            }
            if ch_stages >= 1 and len(ch_steps) >= 1:
                substantive_chapters += 1
        if substantive_chapters < 5:
            failures.append(
                f"Insufficient per-chapter lifecycle substance ({substantive_chapters}/7 chapters "
                "have stage keywords and substantive steps < 5)"
            )
            stage_score = min(stage_score, substantive_chapters / 7.0)

    # Dimension B: 10 Plain-Language Concepts + Concrete Examples (weight 0.30)
    missing_concepts: list[str] = []
    missing_examples: list[str] = []
    explained_with_example = 0
    distinct_explain_positions: set[int] = set()
    distinct_example_positions: set[int] = set()

    for cname, cpat in _CONCEPTS:
        matches = list(re.finditer(cpat, combined, re.IGNORECASE))
        if not matches:
            missing_concepts.append(cname)
            missing_examples.append(cname)
            continue
        has_explain_and_ex = False
        for m in matches:
            w_start = max(0, m.start() - 450)
            w_end = min(len(combined), m.end() + 450)
            window = combined[w_start:w_end]
            exp_m = _EXPLAIN_CUES.search(window)
            ex_m = _EXAMPLE_CUES.search(window)
            if exp_m and ex_m:
                has_explain_and_ex = True
                distinct_explain_positions.add(w_start + exp_m.start())
                distinct_example_positions.add(w_start + ex_m.start())
                break
        if has_explain_and_ex:
            explained_with_example += 1
        else:
            missing_examples.append(cname)

    concept_score = explained_with_example / len(_CONCEPTS)
    if explained_with_example >= 5 and (
        len(distinct_explain_positions) < 5 or len(distinct_example_positions) < 5
    ):
        failures.append(
            "Glossary concepts appear crammed into too few shared explanation/example sentences "
            f"(distinct_explains={len(distinct_explain_positions)}, "
            f"distinct_examples={len(distinct_example_positions)})"
        )
        concept_score = min(
            concept_score,
            min(len(distinct_explain_positions), len(distinct_example_positions)) / float(len(_CONCEPTS)),
        )
    if concept_score < 0.90:
        failures.append(
            f"Plain-language concept+example score {concept_score:.2f} < 0.90 "
            f"(missing_concepts={missing_concepts}, missing_examples={missing_examples})"
        )

    # Dimension C: Actionable Without Reading Code (weight 0.20)
    step_bodies = [
        re.sub(r"\s+", " ", m.group(1).strip().lower())
        for m in re.finditer(r"(?:^|\n)\s*(?:bước\s+\d+[.:]?|\d+\.)\s+([^\n]+)", combined, re.IGNORECASE)
    ]
    unique_substantive_steps = {s for s in step_bodies if len(s.split()) >= 4}
    has_cli_cmds = bool(re.search(r"studio\.cli", combined))
    has_ui_actions = bool(re.search(r"(?:nhấn|bấm|chọn\s+tab|mở\s+trình\s+duyệt|nút)", combined, re.IGNORECASE))

    code_edit_antipatterns: list[str] = []
    _code_edit_re = re.compile(
        r"(?:"
        r"(?:chỉnh\s+sửa|sửa(?:\s+đổi)?|biên\s+tập|viết\s+lại|cập\s+nhật\s+(?:file|tệp|mã(?:\s+nguồn)?|code)|edit|modify)\s+[^\n]{0,100}?(?:\.py\b|\bstudio/[A-Za-z0-9_./-]+)"
        r"|mở\s+[^\n]{0,100}?(?:\.py\b|\bstudio/[A-Za-z0-9_./-]+)[^\n]{0,100}?(?:chỉnh\s+sửa|sửa(?:\s+đổi)?|biên\s+tập|edit|modify)"
        r"|(?:\b[A-Za-z0-9_.-]+\.py\b|\bstudio/[A-Za-z0-9_./-]+)[^\n]{0,80}?(?:để|rồi|và)\s+(?:chỉnh\s+sửa|sửa(?:\s+đổi)?|biên\s+tập|edit|modify)"
        r"|(?:chỉnh\s+sửa|chỉnh|sửa(?:\s+đổi)?|edit|modify)\s+[^\n]{0,40}?(?:mã\s+nguồn|code|file|tệp)\s+python\b"
        r")",
        re.IGNORECASE,
    )
    for m in _code_edit_re.finditer(combined):
        ctx_start = max(0, m.start() - 50)
        snippet = combined[ctx_start : m.end() + 40]
        if not re.search(r"không\s+cần|tuyệt\s+đối\s+không|tránh|không\s+phải|đừng|không\s+được", snippet, re.IGNORECASE):
            code_edit_antipatterns.append(m.group(0))

    action_score = 0.0
    if len(unique_substantive_steps) >= 10:
        action_score += 0.4
    elif unique_substantive_steps:
        action_score += 0.2
    if has_cli_cmds and has_ui_actions:
        action_score += 0.4
    elif has_cli_cmds or has_ui_actions:
        action_score += 0.2
    if not code_edit_antipatterns:
        action_score += 0.2
    else:
        failures.append(f"Docs instruct end-users to edit Python code: {code_edit_antipatterns}")

    if len(unique_substantive_steps) < 10:
        failures.append(
            f"Insufficient unique substantive step-by-step instructions ({len(unique_substantive_steps)} < 10)"
        )

    # Dimension D: Consistent PROJECT.md References (weight 0.20)
    invalid_references: list[str] = []
    cli_subcmds_found: list[str] = []
    for m in re.finditer(r"-m\s+studio\.cli\s+([a-z][a-z0-9-]+)", combined):
        cli_subcmds_found.append(m.group(1))
    for span in re.findall(r"```[\s\S]*?```|`[^`\n]+`", combined):
        for m in re.finditer(r"\bstudio\.cli\s+([a-z][a-z0-9-]+)", span):
            cli_subcmds_found.append(m.group(1))
    seen_bad_subs: set[str] = set()
    for sub in cli_subcmds_found:
        if sub not in _CANONICAL_CLI_SUBCOMMANDS and sub not in seen_bad_subs:
            seen_bad_subs.add(sub)
            invalid_references.append(f"unknown CLI subcommand: {sub}")

    for m in re.finditer(r"\bstudio/([A-Za-z0-9_.-]+)", combined):
        subpkg = m.group(1).rstrip(".")
        if subpkg and subpkg not in _CANONICAL_STUDIO_SUBPACKAGES:
            invalid_references.append(f"unknown studio/ path: studio/{subpkg}")

    canonical_hits = sum(1 for cp in _CANONICAL_PATHS if cp in combined)
    ref_ratio = canonical_hits / len(_CANONICAL_PATHS)
    ref_score = max(0.0, ref_ratio - 0.25 * len(invalid_references))

    if invalid_references:
        failures.append(f"Broken/invented PROJECT.md references: {invalid_references}")
    if canonical_hits < 4:
        failures.append(f"Missing canonical PROJECT.md paths (found {canonical_hits}/{len(_CANONICAL_PATHS)})")

    overall_score = round(
        0.30 * stage_score + 0.30 * concept_score + 0.20 * action_score + 0.20 * ref_score,
        4,
    )
    if overall_score < 0.85:
        failures.append(f"Overall documentation rubric score {overall_score:.3f} < 0.85")

    return {
        "passed": len(failures) == 0 and overall_score >= 0.85,
        "overall_score": overall_score,
        "total_words": total_words,
        "dimension_scores": {
            "lifecycle_stages": round(stage_score, 4),
            "plain_concepts_examples": round(concept_score, 4),
            "actionable_no_code": round(action_score, 4),
            "project_references": round(ref_score, 4),
        },
        "missing_stages": missing_stages,
        "missing_concepts": missing_concepts,
        "missing_examples": missing_examples,
        "code_edit_antipatterns": code_edit_antipatterns,
        "invalid_references": invalid_references,
        "per_file_stats": per_file_stats,
        "failures": failures,
    }
