"""Unit tests for M6 Step 1 features: 3-table overview report, Markdown export, and 1-click launcher."""

from __future__ import annotations

from pathlib import Path

from studio.ops.overview import build_studio_overview, export_overview_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_start_studio_bat_exists_and_calls_run_studio() -> None:
    bat = REPO_ROOT / "Start_Studio.bat"
    assert bat.is_file()
    text = bat.read_text(encoding="utf-8")
    assert "scripts\\run_studio.ps1" in text
    assert "-ExecutionPolicy Bypass" in text


def test_build_studio_overview_returns_all_three_tables() -> None:
    ov = build_studio_overview(repo_root=REPO_ROOT)
    assert ov["ok"] is True
    assert ov["active_version"].startswith("v")
    assert ov["weights_count"] == 6
    assert ov["train_sources_count"] >= 11
    assert ov["github_refs_count"] >= 8
    assert 90.0 <= ov["total_mb"] <= 110.0
    assert ov["total_params"] > 20_000_000
    for w in ov["weights"]:
        assert w["trainable_from_scratch"] is True
        assert len(w["sha256_short"]) == 8


def test_export_overview_markdown_writes_readable_vietnamese_report(tmp_path: Path) -> None:
    out_md = tmp_path / "OVERVIEW_VN.md"
    res = export_overview_markdown(out_path=out_md, repo_root=REPO_ROOT)
    assert res["ok"] is True
    assert out_md.is_file()
    content = out_md.read_text(encoding="utf-8")
    assert "Bảng Tổng Hợp Trọng Số & Nguồn Dữ Liệu Hợp Pháp" in content
    assert "image_gen.pt" in content
    assert "seed_img_scenery_far_1" in content
    assert "ref_karpathy_nanogpt" in content
