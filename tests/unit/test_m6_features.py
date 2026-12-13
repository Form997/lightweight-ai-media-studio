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


def test_quick_image_edit_multiturn_and_upscale(tmp_path: Path) -> None:
    from PIL import Image
    from studio.pipeline.quick_edit import run_quick_image_edit

    src = tmp_path / "base.png"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(src)
    r1 = run_quick_image_edit(src, instruction="tông ấm hoàng hôn", style_preset="cinematic_warm", out_dir=tmp_path)
    assert r1["ok"] is True
    assert Path(r1["output_path"]).is_file()
    assert r1["width"] == 64

    # Turn 2: iterative edit on Turn 1 output with 2x upscale
    r2 = run_quick_image_edit(r1["output_path"], instruction="tăng độ sắc nét 2x", style_preset="sharp_2x", out_dir=tmp_path)
    assert r2["ok"] is True
    assert r2["width"] == 128 and r2["height"] == 128


def test_compose_character_and_scenery_depths(tmp_path: Path) -> None:
    from PIL import Image
    from studio.pipeline.quick_edit import compose_character_and_scenery

    char_img = tmp_path / "char.png"
    scen_img = tmp_path / "scen.png"
    Image.new("RGB", (120, 160), (200, 150, 120)).save(char_img)
    Image.new("RGB", (320, 240), (40, 90, 160)).save(scen_img)

    for depth in ("near", "mid", "far"):
        res = compose_character_and_scenery(char_img, scen_img, depth=depth, match_lighting=True, out_dir=tmp_path)
        assert res["ok"] is True
        assert res["depth"] == depth
        assert Path(res["output_path"]).is_file()


def test_v8_edge_gradient_loss_present_in_train_from_scratch() -> None:
    src = (REPO_ROOT / "studio" / "train" / "train_from_scratch.py").read_text(encoding="utf-8")
    assert "edge_loss" in src
    assert "0.25 * edge_loss" in src
    assert "CosineAnnealingLR" in src
    assert "ema_vae" in src


def test_local_pin_and_unified_internal_tokens(tmp_path: Path) -> None:
    from studio.ops.security_tokens import change_and_save_pin, get_token_wallet, mint_and_topup_tokens, verify_pin

    # Ensure .gitignore protects local PIN & token files from ever being pushed to GitHub
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "configs/admin_pin.local.json" in gi
    assert "configs/local_tokens.json" in gi

    # Setup minimal isolated config dir
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "studio_config.json").write_text(
        (REPO_ROOT / "configs" / "studio_config.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    assert verify_pin("1234", repo_root=tmp_path)["ok"] is True
    changed = change_and_save_pin("1234", "9988", repo_root=tmp_path)
    assert changed["ok"] is True
    assert Path(changed["saved_path"]).is_file()
    assert verify_pin("1234", repo_root=tmp_path)["ok"] is False
    assert verify_pin("9988", repo_root=tmp_path)["ok"] is True

    w0 = get_token_wallet(repo_root=tmp_path)
    assert w0["unit"] == "LMS-TOKEN"
    w1 = mint_and_topup_tokens(amount=500, repo_root=tmp_path)
    assert w1["ok"] is True
    assert w1["balance"] == w0["balance"] + 500
    assert w1["minted_code"].startswith("LMS-")
