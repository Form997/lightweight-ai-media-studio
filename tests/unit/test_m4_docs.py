"""Unit tests verifying Vietnamese non-coder documentation completeness and cross-link integrity."""

from __future__ import annotations

import re
from pathlib import Path

from studio.core.config import find_repo_root

_EXPECTED_DOCS: tuple[str, ...] = (
    "00_BAT_DAU_TU_CON_SO_0.md",
    "01_CHUAN_BI_NGUON_VA_PHAP_LY.md",
    "02_HUAN_LUYEN_TRONG_SO_TU_DAU.md",
    "03_HUONG_DAN_SU_DUNG_WEB_UI_VA_CLI.md",
    "04_CHINH_SUA_KHUNG_HINH_VA_GIAO_DIEN.md",
    "05_SAO_LUU_KHOI_PHUC_VA_XU_LY_SU_CO.md",
    "06_TU_DIEN_BINH_DAN_VA_VI_DU.md",
)

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def test_readme_and_docs_vi_exist_and_have_no_dead_relative_links() -> None:
    root = find_repo_root()
    readme = root / "README.md"
    docs_dir = root / "docs_vi"

    assert readme.is_file()
    assert docs_dir.is_dir()

    all_doc_files = [readme] + [docs_dir / name for name in _EXPECTED_DOCS]
    for doc in all_doc_files:
        assert doc.is_file(), f"Missing doc file: {doc}"
        text = doc.read_text(encoding="utf-8")
        assert len(text.strip()) > 600, f"Doc file unexpectedly short: {doc}"

        for target in _MD_LINK_RE.findall(text):
            cleaned = target.split("#", 1)[0].strip()
            if not cleaned or "://" in cleaned or cleaned.startswith("mailto:"):
                continue
            resolved = (doc.parent / cleaned).resolve()
            assert resolved.exists(), f"Dead relative link '{target}' in {doc}"


def test_docs_cover_exact_weights_presets_traps_cli_and_glossary() -> None:
    root = find_repo_root()
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    combined = readme_text + "\n" + "\n".join(
        (root / "docs_vi" / name).read_text(encoding="utf-8") for name in _EXPECTED_DOCS
    )

    for required_token in (
        "99.12 MB",
        "24,736,418",
        "110.0 MB",
        "v1",
        "v2",
        "MAESTRO",
        "MTG-Jamendo",
        "dSprites",
        "GTZAN",
        "vertical_9_16",
        "ig_square_1_1",
        "ig_portrait_4_5",
        "youtube_16_9",
        "audio_master",
        "bootstrap.ps1",
        "offline_check.ps1",
        "run_studio.ps1",
        "verify-offline",
        "verify-sources",
        "check-originality",
        "train-scratch",
        "edit-frames",
        "backup",
        "restore",
        "serve",
        "127.0.0.1",
        "SHA-256",
        "LUFS",
        "Copy-on-Write",
        "ui_layout.json",
        "ui_layout.schema.json",
    ):
        assert required_token in combined, f"Missing documented token '{required_token}'"

    glossary_text = (root / "docs_vi" / "06_TU_DIEN_BINH_DAN_VA_VI_DU.md").read_text(encoding="utf-8")
    for glossary_term in (
        "Trọng số",
        "Tham số",
        "Latent Space",
        "ImgVAE",
        "ImgFlowUNet",
        "z_id",
        "Scenery Parallax",
        "Temporal Motion",
        "MelGenerator",
        "init_mode=\"scratch\"",
        "Seed",
        "FPS",
        "LUFS",
        "Social Presets",
        "SHA-256",
        "Schema",
        "Rollback",
        "SPDX",
        "AST",
        "Loopback",
        "Copy-on-Write",
        "dry-run",
        "Pure-Python Fallback",
        "Peak RSS",
    ):
        assert glossary_term in glossary_text, f"Missing glossary term '{glossary_term}'"
