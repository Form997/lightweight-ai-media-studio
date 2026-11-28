"""Tier 1 E2E tests (E2E-M1): Legal Source Gate, Clean-Room Originality, Ingestion & Retraining Governance.

Covers 21 happy-path/functional tests across F2 (6), F3 (5), F4 (5), and F6-governance (5).
Strictly opaque-box: invokes CLI (`python -m studio.cli ...`), HTTP API, and checks on-disk schemas
using only Python 3.11 stdlib and `tests.e2e.harness` (zero `studio.*` imports).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from typing import Any

from tests.e2e import harness


MANDATORY_MANIFEST_FIELDS = (
    "id",
    "kind",
    "modality",
    "canonical_url",
    "license_spdx",
    "per_item_license_rule",
    "attribution_text",
    "retrieved_at_utc",
    "local_cache_path",
    "usage_scope",
)

BLOCKED_URL_MARKERS = (
    "example.com",
    "example.org",
    "placeholder",
    "fake",
    "synthetic_url",
    "todo",
    "tbd",
    "dummy",
)

BLOCKED_LICENSE_OR_TRAP_MARKERS = (
    "CC-BY-NC",
    "CC-BY-ND",
    "PROPRIETARY",
    "NOASSERTION",
    "UNKNOWN",
    "UNLICENSED",
    "MAESTRO",
    "MTG-JAMENDO",
    "DSPRITES",
    "GTZAN",
)


def _extract_entries(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [e for e in data if isinstance(e, dict)]
    if isinstance(data, dict):
        for key in ("entries", "sources", "items", "manifest"):
            val = data.get(key)
            if isinstance(val, list):
                return [e for e in val if isinstance(e, dict)]
    return []


def _report_is_valid(report: Any) -> bool:
    if not isinstance(report, dict):
        return False
    if "valid" in report:
        return bool(report["valid"])
    if "passed" in report:
        return bool(report["passed"])
    if "ok" in report:
        return bool(report["ok"])
    if "status" in report and str(report["status"]).lower() in {"ok", "valid", "passed", "verified"}:
        return True
    blocked = report.get("blocked") or report.get("rejected") or report.get("errors")
    if blocked is not None:
        return len(blocked) == 0
    return False


def _build_synthetic_valid_manifest(base_dir: Path) -> Path:
    """Create a schema-compliant manifest covering allowlisted SPDX licenses with real local files."""
    cache_dir = base_dir / "verified_raw"
    cache_dir.mkdir(parents=True, exist_ok=True)

    img1 = harness.make_synthetic_png(cache_dir / "img_cc0.png", 64, 64, pattern="character_a")
    img2 = harness.make_synthetic_png(cache_dir / "img_pdm.png", 64, 64, pattern="near")
    img3 = harness.make_synthetic_png(cache_dir / "img_ccby.png", 64, 64, pattern="far")
    wav1 = harness.make_synthetic_wav(cache_dir / "aud_cc0.wav", duration_sec=0.5, sample_rate=16000)
    ref_doc = cache_dir / "ref_note.txt"
    ref_doc.write_text("Architecture study metadata note.\n", encoding="utf-8")

    entries = [
        {
            "id": "seed_img_cc0",
            "kind": "dataset_image",
            "modality": "image",
            "canonical_url": "https://upload.wikimedia.org/wikipedia/commons/sample_cc0.png",
            "license_spdx": "CC0-1.0",
            "per_item_license_rule": "extmetadata_check",
            "attribution_text": "Public Domain CC0 seed sample",
            "retrieved_at_utc": "2026-11-27T10:00:00Z",
            "sha256": harness.sha256_file(img1),
            "local_cache_path": str(img1),
            "usage_scope": "train_data",
        },
        {
            "id": "seed_img_pdm",
            "kind": "dataset_image",
            "modality": "image",
            "canonical_url": "https://commons.wikimedia.org/wiki/File:Sample_PDM.png",
            "license_spdx": "PDM-1.0",
            "per_item_license_rule": "extmetadata_check",
            "attribution_text": "Public Domain Mark 1.0 seed sample",
            "retrieved_at_utc": "2026-11-27T10:01:00Z",
            "sha256": harness.sha256_file(img2),
            "local_cache_path": str(img2),
            "usage_scope": "train_data",
        },
        {
            "id": "seed_img_ccby",
            "kind": "dataset_image",
            "modality": "image",
            "canonical_url": "https://kenney.nl/assets/sample-ccby-pack",
            "license_spdx": "CC-BY-4.0",
            "per_item_license_rule": "uniform_pack",
            "attribution_text": "Kenney CC-BY-4.0 attribution preserved",
            "retrieved_at_utc": "2026-11-27T10:02:00Z",
            "sha256": harness.sha256_file(img3),
            "local_cache_path": str(img3),
            "usage_scope": "eval_data",
        },
        {
            "id": "seed_aud_cc0",
            "kind": "dataset_audio",
            "modality": "audio",
            "canonical_url": "https://cdn.freesound.org/previews/sample_cc0.wav",
            "license_spdx": "CC0-1.0",
            "per_item_license_rule": "api_filter_param",
            "attribution_text": "Freesound CC0 audio stem",
            "retrieved_at_utc": "2026-11-27T10:03:00Z",
            "sha256": harness.sha256_file(wav1),
            "local_cache_path": str(wav1),
            "usage_scope": "train_data",
        },
        {
            "id": "ref_repo_mit",
            "kind": "reference_repo",
            "modality": "architecture",
            "canonical_url": "https://github.com/unnir/cVAE",
            "license_spdx": "MIT",
            "per_item_license_rule": "repo_license_file",
            "attribution_text": "unnir/cVAE (MIT) architecture study only",
            "retrieved_at_utc": "2026-11-27T10:04:00Z",
            "commit_sha": "8451c61770b3fd47bd9b166b1061f00606c25d39",
            "local_cache_path": str(ref_doc),
            "usage_scope": "architecture_study_only",
        },
        {
            "id": "ref_repo_apache",
            "kind": "reference_repo",
            "modality": "architecture",
            "canonical_url": "https://github.com/magenta/ddsp",
            "license_spdx": "Apache-2.0",
            "per_item_license_rule": "repo_license_file",
            "attribution_text": "magenta/ddsp (Apache-2.0) architecture study only",
            "retrieved_at_utc": "2026-11-27T10:05:00Z",
            "commit_sha": "676aa9d8016e9b0e962d02cb9133081439e4a435",
            "local_cache_path": str(ref_doc),
            "usage_scope": "architecture_study_only",
        },
        {
            "id": "ref_repo_bsd3",
            "kind": "reference_repo",
            "modality": "architecture",
            "canonical_url": "https://github.com/pytorch/examples",
            "license_spdx": "BSD-3-Clause",
            "per_item_license_rule": "repo_license_file",
            "attribution_text": "pytorch/examples (BSD-3-Clause) architecture study only",
            "retrieved_at_utc": "2026-11-27T10:06:00Z",
            "commit_sha": "acc295dc7b90714f1bf47f06004fc19a7fe235c4",
            "local_cache_path": str(ref_doc),
            "usage_scope": "architecture_study_only",
        },
    ]

    manifest_path = base_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": "1.0", "entries": entries}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def _snapshot_and_register_weights_cleanup(
    testcase: unittest.TestCase,
    created_versions: list[str],
) -> None:
    """Snapshot canonical weights metadata files and restore them in addCleanup."""
    weights_dir = harness.REPO_ROOT / "weights"
    tracked_files = (
        weights_dir / "registry.json",
        weights_dir / "comparison_log.json",
        weights_dir / "CHANGELOG_VN.md",
        weights_dir / "active_manifest.json",
    )
    snapshots: dict[Path, bytes | None] = {}
    for fp in tracked_files:
        snapshots[fp] = fp.read_bytes() if fp.is_file() else None

    def _restore() -> None:
        for fp, raw in snapshots.items():
            if raw is None:
                if fp.is_file():
                    fp.unlink()
            else:
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(raw)
        for ver in created_versions:
            vdir = weights_dir / "versions" / ver
            if vdir.exists():
                shutil.rmtree(vdir, ignore_errors=True)

    testcase.addCleanup(_restore)


class TestTier1LegalSourceGate(unittest.TestCase):
    """F2 — Legal Source Verification Gate (6 Tier 1 tests)."""

    def test_t1_f2_01_verify_sources_default_manifest(self) -> None:
        res = harness.run_cli(
            ["verify-sources", "--manifest", "sources/manifest.json", "--offline"]
        )
        self.assertEqual(
            res.returncode,
            0,
            msg=f"verify-sources failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIsNotNone(res.json_output, msg=f"Expected JSON output, got:\n{res.stdout}")
        self.assertTrue(_report_is_valid(res.json_output), msg=f"Report not valid: {res.json_output}")

    def test_t1_f2_02_verify_sources_allowlisted_spdx_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = _build_synthetic_valid_manifest(Path(tmp))
            res = harness.run_cli(
                ["verify-sources", "--manifest", str(manifest_path), "--offline"]
            )
            self.assertEqual(
                res.returncode,
                0,
                msg=f"Allowlisted SPDX manifest failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            self.assertIsNotNone(res.json_output, msg=f"Expected JSON report, got:\n{res.stdout}")
            self.assertTrue(_report_is_valid(res.json_output), msg=res.json_output)

    def test_t1_f2_03_per_item_license_filter_preserves_attribution_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            img = harness.make_synthetic_png(tdir / "item_ccby.png", 48, 48, pattern="character_b")
            sha = harness.sha256_file(img)
            manifest = {
                "schema_version": "1.0",
                "entries": [
                    {
                        "id": "wikimedia_per_item_ccby",
                        "kind": "dataset_image",
                        "modality": "image",
                        "canonical_url": "https://upload.wikimedia.org/wikipedia/commons/per_item_ccby.png",
                        "license_spdx": "CC-BY-4.0",
                        "per_item_license_rule": "extmetadata_check",
                        "attribution_text": "Author Name (CC-BY-4.0)",
                        "retrieved_at_utc": "2026-11-27T10:15:00Z",
                        "sha256": sha,
                        "local_cache_path": str(img),
                        "usage_scope": "train_data",
                        "items": [
                            {"item_id": "sub_1", "license_spdx": "CC-BY-4.0", "attribution_text": "Author Name"},
                            {"item_id": "sub_2", "license_spdx": "CC0-1.0", "attribution_text": "Public Domain"},
                        ],
                    }
                ],
            }
            mpath = tdir / "per_item_manifest.json"
            mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            res = harness.run_cli(["verify-sources", "--manifest", str(mpath), "--offline"])
            self.assertEqual(
                res.returncode,
                0,
                msg=f"Per-item clean manifest failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            loaded = json.loads(mpath.read_text(encoding="utf-8"))
            entry = loaded["entries"][0]
            self.assertEqual(entry["attribution_text"], "Author Name (CC-BY-4.0)")
            self.assertEqual(entry["sha256"], sha)

    def test_t1_f2_04_http_get_sources_matches_manifest(self) -> None:
        manifest_path = harness.REPO_ROOT / "sources" / "manifest.json"
        self.assertTrue(manifest_path.is_file(), msg=f"Missing {manifest_path}")
        disk_entries = _extract_entries(json.loads(manifest_path.read_text(encoding="utf-8")))
        disk_ids = {e["id"] for e in disk_entries if "id" in e}
        self.assertGreater(len(disk_ids), 0, msg="Disk manifest must contain entries")

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            resp = harness.http_request(srv.base_url, "GET", "/api/sources")
            self.assertEqual(resp.status, 200, msg=f"GET /api/sources returned {resp.status}: {resp.body_bytes!r}")
            self.assertIsNotNone(resp.json_data)
            api_entries = _extract_entries(resp.json_data)
            api_ids = {e["id"] for e in api_entries if "id" in e}
            self.assertTrue(
                disk_ids.issubset(api_ids),
                msg=f"API sources {api_ids} missing disk manifest IDs {disk_ids - api_ids}",
            )

    def test_t1_f2_05_http_post_sources_verify_valid(self) -> None:
        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            resp = harness.http_request(
                srv.base_url,
                "POST",
                "/api/sources/verify",
                body={"manifest_path": "sources/manifest.json"},
            )
            self.assertEqual(resp.status, 200, msg=f"POST /api/sources/verify failed: {resp.status} {resp.body_bytes!r}")
            self.assertIsNotNone(resp.json_data)
            self.assertTrue(_report_is_valid(resp.json_data), msg=f"Unexpected verify response: {resp.json_data}")

    def test_t1_f2_06_repo_manifest_schema_and_no_placeholders(self) -> None:
        manifest_path = harness.REPO_ROOT / "sources" / "manifest.json"
        self.assertTrue(manifest_path.is_file(), msg=f"Missing {manifest_path}")
        raw_text = manifest_path.read_text(encoding="utf-8")
        upper_text = raw_text.upper()

        for marker in BLOCKED_URL_MARKERS:
            self.assertNotIn(marker.upper(), upper_text, msg=f"Found placeholder marker {marker!r} in manifest.json")
        for trap in BLOCKED_LICENSE_OR_TRAP_MARKERS:
            self.assertNotIn(trap, upper_text, msg=f"Found disallowed/trap marker {trap!r} in manifest.json")

        data = json.loads(raw_text)
        entries = _extract_entries(data)
        self.assertGreater(len(entries), 0, msg="sources/manifest.json must have at least 1 entry")

        for idx, entry in enumerate(entries):
            for field in MANDATORY_MANIFEST_FIELDS:
                self.assertIn(field, entry, msg=f"Entry {idx} missing field {field!r}")
                self.assertTrue(str(entry[field]).strip(), msg=f"Entry {idx} has empty {field!r}")
            self.assertTrue(
                str(entry["canonical_url"]).startswith("https://"),
                msg=f"Entry {entry['id']} canonical_url must use https://: {entry['canonical_url']}",
            )
            has_sha = bool(re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))))
            has_commit = bool(re.fullmatch(r"[0-9a-f]{40}", str(entry.get("commit_sha", ""))))
            self.assertTrue(
                has_sha or has_commit,
                msg=f"Entry {entry['id']} must include valid 64-hex sha256 or 40-hex commit_sha",
            )


class TestTier1CleanRoomOriginality(unittest.TestCase):
    """F3 — Clean-Room Code Originality Checker (5 Tier 1 tests)."""

    def test_t1_f3_01_check_originality_repo_studio(self) -> None:
        res = harness.run_cli(["check-originality", "--src", "studio/"])
        self.assertEqual(
            res.returncode,
            0,
            msg=f"check-originality failed on studio/:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )

    def test_t1_f3_02_check_originality_clean_room_python_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "clean_src"
            src_dir.mkdir(parents=True, exist_ok=True)
            (src_dir / "clean_math.py").write_text(
                '"""Original clean-room signal helper."""\n\n'
                "def harmonic_envelope(steps: int, decay: float = 0.85) -> list[float]:\n"
                "    values: list[float] = []\n"
                "    current = 1.0\n"
                "    for idx in range(max(steps, 1)):\n"
                "        offset = (idx % 5) * 0.03\n"
                "        values.append(round(current + offset, 6))\n"
                "        current *= decay\n"
                "    return values\n",
                encoding="utf-8",
            )
            res = harness.run_cli(["check-originality", "--src", str(src_dir)])
            self.assertEqual(
                res.returncode,
                0,
                msg=f"Clean-room file failed check-originality:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )

    def test_t1_f3_03_attribution_md_exists_and_valid(self) -> None:
        attr_path = harness.REPO_ROOT / "ATTRIBUTION.md"
        self.assertTrue(attr_path.is_file(), msg=f"Missing {attr_path}")
        text = attr_path.read_text(encoding="utf-8")
        self.assertGreater(len(text.strip()), 100, msg="ATTRIBUTION.md is unexpectedly short")
        self.assertIn("https://", text, msg="ATTRIBUTION.md must list canonical HTTPS reference URLs")
        for marker in ("example.com", "placeholder", "TODO", "TBD"):
            self.assertNotIn(marker.lower(), text.lower(), msg=f"Found placeholder {marker!r} in ATTRIBUTION.md")
        self.assertTrue(
            any(lic in text for lic in ("MIT", "Apache-2.0", "BSD-3-Clause", "CC0", "CC-BY")),
            msg="ATTRIBUTION.md must document permissive licenses",
        )

    def test_t1_f3_04_provenance_md_exists_and_clean_room_policy(self) -> None:
        prov_path = harness.REPO_ROOT / "PROVENANCE.md"
        self.assertTrue(prov_path.is_file(), msg=f"Missing {prov_path}")
        text = prov_path.read_text(encoding="utf-8")
        self.assertGreater(len(text.strip()), 100, msg="PROVENANCE.md is unexpectedly short")
        lower = text.lower()
        self.assertIn("clean-room", lower, msg="PROVENANCE.md must state clean-room policy")
        self.assertTrue(
            "verbatim" in lower or "5-gram" in lower or "ast" in lower,
            msg="PROVENANCE.md must document verbatim copy prohibition / AST checks",
        )

    def test_t1_f3_05_check_originality_structured_report(self) -> None:
        res = harness.run_cli(["check-originality", "--src", "studio/"])
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}")
        self.assertIsInstance(res.json_output, dict, msg=f"Expected JSON dict report, got:\n{res.stdout}")
        report_keys = {k.lower() for k in res.json_output.keys()}
        metric_indicators = (
            "passed",
            "valid",
            "max_jaccard",
            "jaccard",
            "similarity",
            "max_similarity",
            "thresholds",
            "files_checked",
            "scanned_files",
        )
        self.assertTrue(
            any(ind in key for key in report_keys for ind in metric_indicators),
            msg=f"Originality report missing similarity/threshold metrics: {res.json_output}",
        )


class TestTier1VerifiedDatasetIngestion(unittest.TestCase):
    """F4 — Real Verified Seed Dataset Ingestion (5 Tier 1 tests)."""

    def test_t1_f4_01_ingest_receipt_and_verified_raw_checksums(self) -> None:
        receipt_path = harness.REPO_ROOT / "sources" / "ingest_receipt.json"
        manifest_path = harness.REPO_ROOT / "sources" / "manifest.json"
        raw_dir = harness.REPO_ROOT / "data" / "verified_raw"
        self.assertTrue(receipt_path.is_file(), msg=f"Missing {receipt_path}")
        self.assertTrue(manifest_path.is_file(), msg=f"Missing {manifest_path}")
        self.assertTrue(raw_dir.is_dir(), msg=f"Missing {raw_dir}")

        receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
        manifest_entries = _extract_entries(json.loads(manifest_path.read_text(encoding="utf-8")))
        dataset_entries = [e for e in manifest_entries if str(e.get("kind", "")).startswith("dataset")]
        self.assertGreater(len(dataset_entries), 0, msg="Expected dataset entries in manifest.json")

        receipt_items = _extract_entries(receipt_data)
        if not receipt_items and isinstance(receipt_data, dict):
            receipt_items = [v for v in receipt_data.values() if isinstance(v, dict)]
        self.assertGreater(len(receipt_items), 0, msg="ingest_receipt.json must contain receipt records")

        for entry in dataset_entries:
            local_path = Path(entry["local_cache_path"])
            if not local_path.is_absolute():
                local_path = harness.REPO_ROOT / local_path
            self.assertTrue(local_path.is_file(), msg=f"Missing cached raw dataset file: {local_path}")
            if "sha256" in entry:
                actual_sha = harness.sha256_file(local_path)
                self.assertEqual(
                    actual_sha,
                    entry["sha256"],
                    msg=f"SHA-256 mismatch for {local_path}",
                )

    def test_t1_f4_02_prepare_data_creates_splits_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "processed_v1"
            res = harness.run_cli(
                ["prepare-data", "--manifest", "sources/manifest.json", "--out", str(out_dir)]
            )
            self.assertEqual(
                res.returncode,
                0,
                msg=f"prepare-data failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            fp_path = out_dir / "dataset_fingerprint.json"
            self.assertTrue(fp_path.is_file(), msg=f"Missing {fp_path}")
            fp_data = json.loads(fp_path.read_text(encoding="utf-8"))
            self.assertIsInstance(fp_data, dict)
            created_files = [p for p in out_dir.rglob("*") if p.is_file()]
            self.assertGreater(len(created_files), 1, msg="Expected processed split artifacts alongside fingerprint")

    def test_t1_f4_03_prepare_data_deterministic_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "proc_a"
            out_b = Path(tmp) / "proc_b"
            res_a = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(out_a)])
            res_b = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(out_b)])
            self.assertEqual(res_a.returncode, 0, msg=res_a.stderr)
            self.assertEqual(res_b.returncode, 0, msg=res_b.stderr)

            fp_a = json.loads((out_a / "dataset_fingerprint.json").read_text(encoding="utf-8"))
            fp_b = json.loads((out_b / "dataset_fingerprint.json").read_text(encoding="utf-8"))
            for volatile_key in ("created_at", "created_at_utc", "timestamp", "generated_at_utc", "out_dir"):
                fp_a.pop(volatile_key, None)
                fp_b.pop(volatile_key, None)
            self.assertEqual(fp_a, fp_b, msg="Deterministic prepare-data produced differing fingerprints")

    def test_t1_f4_04_prepare_data_multimodal_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "proc_multi"
            res = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(out_dir)])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            fp = json.loads((out_dir / "dataset_fingerprint.json").read_text(encoding="utf-8"))
            fp_text = json.dumps(fp).lower()
            self.assertTrue(
                "image" in fp_text and "audio" in fp_text,
                msg=f"Expected multimodal (image + audio) metadata in fingerprint: {fp}",
            )

    def test_t1_f4_05_dataset_fingerprint_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "proc_schema"
            res = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(out_dir)])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            fp = json.loads((out_dir / "dataset_fingerprint.json").read_text(encoding="utf-8"))
            fp_keys_str = " ".join(fp.keys()).lower()
            self.assertTrue(
                any(k in fp_keys_str for k in ("count", "samples", "splits", "modalities")),
                msg=f"Fingerprint missing sample count / split info: {fp}",
            )
            self.assertTrue(
                any(k in fp_keys_str for k in ("hash", "sha256", "fingerprint")),
                msg=f"Fingerprint missing split/dataset hash: {fp}",
            )
            self.assertTrue(
                any(k in fp_keys_str for k in ("manifest", "source")),
                msg=f"Fingerprint missing source manifest reference: {fp}",
            )


class TestTier1RetrainingGovernance(unittest.TestCase):
    """F6-Governance — Reproducible Scratch Retraining & Registry (5 Tier 1 tests)."""

    def _prepare_temp_dataset(self, tmp_path: Path) -> Path:
        data_out = tmp_path / "prepared_data"
        res = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(data_out)])
        self.assertEqual(res.returncode, 0, msg=f"prepare-data setup failed:\n{res.stderr}")
        return data_out

    def test_t1_f6g_01_train_scratch_creates_version_dir(self) -> None:
        ver = "v_e2e_a"
        _snapshot_and_register_weights_cleanup(self, [ver])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            res = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(data_dir),
                    "--modules",
                    "all",
                    "--seed",
                    "42",
                    "--epochs",
                    "1",
                    "--out-version",
                    ver,
                ],
                timeout=180,
            )
            self.assertEqual(
                res.returncode,
                0,
                msg=f"train-scratch failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            vdir = harness.REPO_ROOT / "weights" / "versions" / ver
            self.assertTrue(vdir.is_dir(), msg=f"Missing version dir {vdir}")
            self.assertGreater(len(list(vdir.rglob("*"))), 0, msg=f"Version dir {vdir} is empty")

    def test_t1_f6g_02_registry_records_scratch_metadata(self) -> None:
        ver = "v_e2e_reg"
        _snapshot_and_register_weights_cleanup(self, [ver])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            res = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(data_dir),
                    "--modules",
                    "all",
                    "--seed",
                    "42",
                    "--epochs",
                    "1",
                    "--out-version",
                    ver,
                ],
                timeout=180,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            reg_path = harness.REPO_ROOT / "weights" / "registry.json"
            self.assertTrue(reg_path.is_file(), msg=f"Missing {reg_path}")
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            versions = reg.get("versions", reg) if isinstance(reg, dict) else reg
            entry = None
            if isinstance(versions, dict):
                entry = versions.get(ver)
            elif isinstance(versions, list):
                entry = next((v for v in versions if isinstance(v, dict) and v.get("version") == ver), None)
            self.assertIsInstance(entry, dict, msg=f"Registry missing version {ver}: {reg}")
            self.assertEqual(entry.get("init_mode"), "scratch", msg=f"Expected init_mode='scratch': {entry}")
            self.assertEqual(int(entry["seed"]), 42)
            self.assertEqual(int(entry["epochs"]), 1)
            self.assertTrue(
                any(k in entry for k in ("created_at", "created_at_utc", "timestamp", "trained_at_utc")),
                msg=f"Registry entry missing timestamp: {entry}",
            )

    def test_t1_f6g_03_comparison_log_records_before_after_metrics(self) -> None:
        v1, v2 = "v_e2e_cmp1", "v_e2e_cmp2"
        _snapshot_and_register_weights_cleanup(self, [v1, v2])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            for ver, seed in ((v1, "42"), (v2, "43")):
                res = harness.run_cli(
                    [
                        "train-scratch",
                        "--data",
                        str(data_dir),
                        "--modules",
                        "all",
                        "--seed",
                        seed,
                        "--epochs",
                        "1",
                        "--out-version",
                        ver,
                    ],
                    timeout=180,
                )
                self.assertEqual(res.returncode, 0, msg=f"{ver} failed: {res.stderr}")

            cmp_path = harness.REPO_ROOT / "weights" / "comparison_log.json"
            self.assertTrue(cmp_path.is_file(), msg=f"Missing {cmp_path}")
            cmp_data = json.loads(cmp_path.read_text(encoding="utf-8"))
            cmp_text = json.dumps(cmp_data)
            self.assertIn(v2, cmp_text, msg=f"comparison_log.json missing {v2}: {cmp_data}")
            self.assertTrue(
                any(k in cmp_text.lower() for k in ("before", "after", "delta", "loss", "metric")),
                msg=f"comparison_log.json missing before/after evaluation metrics: {cmp_data}",
            )

    def test_t1_f6g_04_changelog_vn_updated(self) -> None:
        ver = "v_e2e_vn"
        _snapshot_and_register_weights_cleanup(self, [ver])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            res = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(data_dir),
                    "--modules",
                    "all",
                    "--seed",
                    "42",
                    "--epochs",
                    "1",
                    "--out-version",
                    ver,
                ],
                timeout=180,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            changelog_path = harness.REPO_ROOT / "weights" / "CHANGELOG_VN.md"
            self.assertTrue(changelog_path.is_file(), msg=f"Missing {changelog_path}")
            content = changelog_path.read_text(encoding="utf-8")
            self.assertIn(ver, content, msg=f"CHANGELOG_VN.md missing entry for {ver}")
            self.assertGreater(len(content.strip()), 20)

    def test_t1_f6g_05_train_scratch_deterministic_same_seed(self) -> None:
        va, vb = "v_e2e_det_a", "v_e2e_det_b"
        _snapshot_and_register_weights_cleanup(self, [va, vb])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            for ver in (va, vb):
                res = harness.run_cli(
                    [
                        "train-scratch",
                        "--data",
                        str(data_dir),
                        "--modules",
                        "all",
                        "--seed",
                        "42",
                        "--epochs",
                        "1",
                        "--out-version",
                        ver,
                    ],
                    timeout=180,
                )
                self.assertEqual(res.returncode, 0, msg=f"{ver} failed: {res.stderr}")

            dir_a = harness.REPO_ROOT / "weights" / "versions" / va
            dir_b = harness.REPO_ROOT / "weights" / "versions" / vb
            weight_exts = {".pt", ".pth", ".safetensors", ".bin"}
            files_a = {
                str(p.relative_to(dir_a)): harness.sha256_file(p)
                for p in sorted(dir_a.rglob("*"))
                if p.is_file() and p.suffix.lower() in weight_exts
            }
            files_b = {
                str(p.relative_to(dir_b)): harness.sha256_file(p)
                for p in sorted(dir_b.rglob("*"))
                if p.is_file() and p.suffix.lower() in weight_exts
            }
            self.assertGreater(len(files_a), 0, msg="Expected weight files in trained version directory")
            self.assertEqual(files_a, files_b, msg="Same seed train-scratch produced non-deterministic weights")


if __name__ == "__main__":
    unittest.main()
