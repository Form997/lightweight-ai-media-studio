"""Unit tests for M1 legal source verification, code originality, and data preparation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from studio.core.config import find_repo_root
from studio.data.check_code_originality import (
    build_reference_signature_from_sources,
    check_code_originality,
)
from studio.data.prepare_data import prepare_dataset
from studio.data.verify_sources import filter_aggregator_items, verify_manifest


def test_verify_sources_passes_valid_manifest() -> None:
    root = find_repo_root()
    report = verify_manifest("sources/manifest.json", offline=True, repo_root=root)
    assert report["ok"] is True, f"Failures: {report['failures']}"
    assert report["checked_count"] >= 18
    assert report["failures"] == []


def test_verify_sources_blocks_fake_urls_and_placeholders(tmp_path: Path) -> None:
    root = find_repo_root()
    base = json.loads((root / "sources" / "manifest.json").read_text(encoding="utf-8"))
    bad_urls = [
        "https://example.com/a.zip",
        "mock://data/fake.wav",
        "local://synth/audio.wav",
        "https://github.com/placeholder_url/repo",
    ]
    mutated = copy.deepcopy(base)
    ref_template = next(e for e in mutated["entries"] if e["kind"] == "reference_repo")
    mutated["entries"] = []
    for idx, url in enumerate(bad_urls):
        item = copy.deepcopy(ref_template)
        item["id"] = f"bad_url_{idx}"
        item["canonical_url"] = url
        mutated["entries"].append(item)

    m_file = tmp_path / "bad_manifest.json"
    m_file.write_text(json.dumps(mutated), encoding="utf-8")
    report = verify_manifest(m_file, offline=True, repo_root=root)
    assert report["ok"] is False
    codes = {f["code"] for f in report["failures"]}
    assert "BLOCKED_URL_PATTERN" in codes or "DISALLOWED_DOMAIN" in codes
    assert len({f["id"] for f in report["failures"]}) == len(bad_urls)


def test_verify_sources_blocks_nc_nd_and_trap_datasets(tmp_path: Path) -> None:
    root = find_repo_root()
    base = json.loads((root / "sources" / "manifest.json").read_text(encoding="utf-8"))
    ref_template = next(e for e in base["entries"] if e["kind"] == "reference_repo")

    traps = [
        ("trap_maestro", "https://magenta.tensorflow.org/datasets/maestro", "CC-BY-NC-SA-4.0"),
        ("trap_mtg_jamendo", "https://github.com/MTG/mtg-jamendo-dataset", "CC-BY-NC-SA-4.0"),
        ("trap_dsprites", "https://github.com/google-deepmind/dsprites-dataset", "CC-BY-NC-ND-4.0"),
        ("trap_gtzan", "https://archive.org/details/gtzan_genre_collection", "NOASSERTION"),
        ("bad_nc", "https://github.com/org/clean_name", "CC-BY-NC-4.0"),
        ("bad_nd", "https://github.com/org/clean_name2", "CC-BY-ND-4.0"),
        ("bad_noassert", "https://github.com/org/clean_name3", "NOASSERTION"),
    ]
    entries = []
    for eid, url, lic in traps:
        item = copy.deepcopy(ref_template)
        item["id"] = eid
        item["canonical_url"] = url
        item["license_spdx"] = lic
        entries.append(item)

    m_file = tmp_path / "trap_manifest.json"
    m_file.write_text(json.dumps({"schema_version": "1.0", "entries": entries}), encoding="utf-8")
    report = verify_manifest(m_file, offline=True, repo_root=root)
    assert report["ok"] is False
    failed_ids = {f["id"] for f in report["failures"]}
    assert failed_ids == {t[0] for t in traps}


def test_per_item_aggregator_filter_drops_disallowed() -> None:
    items = [
        {"id": "ov_cc0", "license": "cc0", "license_version": "1.0"},
        {"id": "ov_by4", "license": "by", "license_version": "4.0"},
        {"id": "ov_by2", "license": "by", "license_version": "2.0"},
        {"id": "ov_nc4", "license": "by-nc", "license_version": "4.0"},
        {"id": "wm_cc0", "extmetadata": {"LicenseShortName": {"value": "CC0"}}},
        {"id": "wm_nd", "extmetadata": {"LicenseShortName": {"value": "CC BY-ND 4.0"}}},
    ]
    accepted, quarantined = filter_aggregator_items(items)
    assert [a["id"] for a in accepted] == ["ov_cc0", "ov_by4", "wm_cc0"]
    assert [q["id"] for q in quarantined] == ["ov_by2", "ov_nc4", "wm_nd"]


def test_verify_sources_detects_sha256_tamper_and_missing_receipt(tmp_path: Path) -> None:
    root = find_repo_root()
    raw_dir = tmp_path / "data" / "verified_raw"
    raw_dir.mkdir(parents=True)
    sample = raw_dir / "sample.wav"
    sample.write_bytes(b"RIFF0000WAVEfmt ")

    from studio.core.manifest import sha256_file

    real_sha = sha256_file(sample)
    # Copy configs and blocked_patterns into tmp_path so repo_root=tmp_path works standalone
    (tmp_path / "configs").mkdir()
    (tmp_path / "sources").mkdir()
    (tmp_path / "configs" / "source_manifest.schema.json").write_text(
        (root / "configs" / "source_manifest.schema.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "sources" / "blocked_patterns.json").write_text(
        (root / "sources" / "blocked_patterns.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    manifest_obj = {
        "schema_version": "1.0",
        "entries": [
            {
                "id": "seed_test_wav",
                "kind": "dataset_audio",
                "modality": "audio",
                "canonical_url": "https://upload.wikimedia.org/wikipedia/commons/b/b6/Alaa1.wav",
                "license_spdx": "CC0-1.0",
                "per_item_license_rule": "extmetadata_check",
                "attribution_text": "Public domain CC0 audio sample",
                "retrieved_at_utc": "2026-11-27T11:00:00Z",
                "sha256": real_sha,
                "local_cache_path": "data/verified_raw/sample.wav",
                "usage_scope": "train_data",
            }
        ],
    }
    m_path = tmp_path / "sources" / "manifest.json"
    m_path.write_text(json.dumps(manifest_obj), encoding="utf-8")

    # 1. Missing receipt fails
    r_path = tmp_path / "sources" / "ingest_receipt.json"
    r_path.write_text(json.dumps({"receipts": {}}), encoding="utf-8")
    rep_no_rec = verify_manifest(m_path, receipt_path=r_path, offline=True, repo_root=tmp_path)
    assert rep_no_rec["ok"] is False
    assert any(f["code"] == "MISSING_RECEIPT" for f in rep_no_rec["failures"])

    # 2. Valid receipt passes
    r_path.write_text(
        json.dumps(
            {
                "receipts": {
                    "seed_test_wav": {
                        "id": "seed_test_wav",
                        "canonical_url": "https://upload.wikimedia.org/wikipedia/commons/b/b6/Alaa1.wav",
                        "http_status": 200,
                        "etag": "abc123",
                        "retrieved_at_utc": "2026-11-27T11:00:00Z",
                        "sha256": real_sha,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep_ok = verify_manifest(m_path, receipt_path=r_path, offline=True, repo_root=tmp_path)
    assert rep_ok["ok"] is True

    # 3. Tamper 1 byte -> SHA256_MISMATCH
    sample.write_bytes(b"XIFF0000WAVEfmt ")
    rep_tamper = verify_manifest(m_path, receipt_path=r_path, offline=True, repo_root=tmp_path)
    assert rep_tamper["ok"] is False
    assert any(f["code"] == "SHA256_MISMATCH" for f in rep_tamper["failures"])


def test_check_code_originality_passes_clean_studio_and_catches_clone(tmp_path: Path) -> None:
    root = find_repo_root()
    clean_rep = check_code_originality(src_dir="studio", repo_root=root)
    assert clean_rep["ok"] is True, f"Violations: {clean_rep['violations']} {clean_rep['doc_issues']}"
    assert clean_rep["attribution_ok"] is True
    assert clean_rep["provenance_ok"] is True

    # Synthetic reference fixture + renamed clone test
    ref_code = (
        "def compute_schedule(steps, beta_start, beta_end):\n"
        "    betas = []\n"
        "    for idx in range(steps):\n"
        "        alpha = idx / max(1, steps - 1)\n"
        "        val = beta_start * (1.0 - alpha) + beta_end * alpha\n"
        "        betas.append(val * val + 0.001)\n"
        "    return betas\n"
    )
    sig = build_reference_signature_from_sources(
        repo_id="synthetic_ref",
        canonical_url="https://github.com/org/repo",
        commit_sha="0" * 40,
        license_spdx="MIT",
        file_sources={"sched.py": ref_code},
    )
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    (ref_dir / "synthetic_ref.json").write_text(json.dumps(sig), encoding="utf-8")

    # Cloned function with renamed variables should be caught
    src_dir = tmp_path / "src_clone"
    src_dir.mkdir()
    (src_dir / "clone.py").write_text(
        "def make_betas(n_steps, lo, hi):\n"
        "    out = []\n"
        "    for k in range(n_steps):\n"
        "        frac = k / max(1, n_steps - 1)\n"
        "        cur = lo * (1.0 - frac) + hi * frac\n"
        "        out.append(cur * cur + 0.001)\n"
        "    return out\n",
        encoding="utf-8",
    )
    clone_rep = check_code_originality(
        src_dir=src_dir, ref_dir=ref_dir, repo_root=root, check_docs=False
    )
    assert clone_rep["ok"] is False
    assert len(clone_rep["violations"]) >= 1

    # Short standard nn.Module boilerplate must NOT false-positive
    bp_dir = tmp_path / "src_boilerplate"
    bp_dir.mkdir()
    (bp_dir / "bp.py").write_text(
        "class TinyBlock:\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "    def forward(self, x):\n"
        "        return self.net(x)\n",
        encoding="utf-8",
    )
    bp_rep = check_code_originality(
        src_dir=bp_dir, ref_dir=ref_dir, repo_root=root, check_docs=False
    )
    assert bp_rep["ok"] is True


def test_prepare_data_deterministic_fingerprint(tmp_path: Path) -> None:
    root = find_repo_root()
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    fp1 = prepare_dataset("sources/manifest.json", out1, seed=42, version="v1", repo_root=root)
    fp2 = prepare_dataset("sources/manifest.json", out2, seed=42, version="v1", repo_root=root)

    assert fp1["dataset_sha256"] == fp2["dataset_sha256"]
    assert fp1["file_count"] == fp2["file_count"] > 0
    assert (out1 / "dataset_fingerprint.json").is_file()
    assert any((out1 / "images").iterdir())
    assert any((out1 / "audio").iterdir())

    meta = json.loads((out1 / "metadata.json").read_text(encoding="utf-8"))
    splits = {it["split"] for it in meta["items"]}
    assert "train" in splits and "val" in splits


# --- M1 Iteration 2 Regression Tests ---

def test_aggregator_filter_blocks_cc0_restrictive_substrings() -> None:
    items = [
        {"id": "ok_cc0", "license_spdx": "CC0-1.0"},
        {"id": "ok_cc0_short", "license": "cc0", "license_version": "1.0"},
        {"id": "tricky_cc0_nc", "license_spdx": "CC0 (non-commercial)"},
        {"id": "tricky_cc0_minus_nc", "license_spdx": "CC0-1.0-NC"},
        {"id": "tricky_cc0_nd", "license_spdx": "CC0-ND"},
        {"id": "tricky_not_cc0", "license_spdx": "Not CC0 - All Rights Reserved"},
    ]
    accepted, quarantined = filter_aggregator_items(items)
    assert [a["id"] for a in accepted] == ["ok_cc0", "ok_cc0_short"]
    assert [q["id"] for q in quarantined] == [
        "tricky_cc0_nc",
        "tricky_cc0_minus_nc",
        "tricky_cc0_nd",
        "tricky_not_cc0",
    ]


def test_verify_sources_requires_existing_reference_repo_cache(tmp_path: Path) -> None:
    root = find_repo_root()
    base = json.loads((root / "sources" / "manifest.json").read_text(encoding="utf-8"))
    ref_entry = copy.deepcopy(next(e for e in base["entries"] if e["kind"] == "reference_repo"))
    ref_entry["local_cache_path"] = "sources/reference_signatures/does_not_exist.json"
    m_file = tmp_path / "missing_ref_cache.json"
    m_file.write_text(json.dumps({"schema_version": "1.0", "entries": [ref_entry]}), encoding="utf-8")

    rep = verify_manifest(m_file, offline=True, repo_root=root)
    assert rep["ok"] is False
    assert any(f["code"] == "MISSING_CACHED_FILE" for f in rep["failures"])


def test_code_originality_allows_clean_nn_module_init_and_catches_disguised_clones(tmp_path: Path) -> None:
    root = find_repo_root()

    clean_dir = tmp_path / "clean_nn"
    clean_dir.mkdir()
    (clean_dir / "blocks.py").write_text(
        "import torch.nn as nn\n"
        "class ResidualGatedConvBlock(nn.Module):\n"
        "    def __init__(self, channels: int, groups: int = 8, dilation: int = 1):\n"
        "        super().__init__()\n"
        "        self.norm_in = nn.GroupNorm(groups, channels)\n"
        "        self.conv = nn.Conv2d(channels, channels * 2, 3, padding=dilation, dilation=dilation)\n"
        "    def forward(self, x):\n"
        "        return x + self.conv(self.norm_in(x))[:, :x.shape[1]]\n"
        "class LinearHead(nn.Module):\n"
        "    def __init__(self, dim: int):\n"
        "        super().__init__()\n"
        "        self.proj = nn.Linear(dim, dim * 2)\n",
        encoding="utf-8",
    )
    clean_rep = check_code_originality(src_dir=clean_dir, repo_root=root, check_docs=False)
    assert clean_rep["ok"] is True, f"False positive violations: {clean_rep['violations']}"

    # Disguised one_hot clone inside a function (against ref_unnir_cvae)
    fn_clone_dir = tmp_path / "fn_clone"
    fn_clone_dir.mkdir()
    (fn_clone_dir / "ind.py").write_text(
        "import torch\n"
        "def build_sparse_indicator(seq_labels, num_classes):\n"
        "    ind = torch.zeros(seq_labels.size(0), num_classes)\n"
        "    for r, v in enumerate(seq_labels):\n"
        "        ind[r, v] = 99\n"
        "    return ind.to(seq_labels.device)\n",
        encoding="utf-8",
    )
    fn_rep = check_code_originality(src_dir=fn_clone_dir, repo_root=root, check_docs=False)
    assert fn_rep["ok"] is False
    assert len(fn_rep["violations"]) >= 1

    # Disguised one_hot clone at module top-level (outside def)
    top_clone_dir = tmp_path / "top_clone"
    top_clone_dir.mkdir()
    (top_clone_dir / "top_ind.py").write_text(
        "import torch\n"
        "ind = torch.zeros(seq_labels.size(0), num_classes)\n"
        "for r, v in enumerate(seq_labels):\n"
        "    ind[r, v] = 99\n"
        "res = ind.to(seq_labels.device)\n",
        encoding="utf-8",
    )
    top_rep = check_code_originality(src_dir=top_clone_dir, repo_root=root, check_docs=False)
    assert top_rep["ok"] is False
    assert any(v["local_unit"] == "<module>" for v in top_rep["violations"])
