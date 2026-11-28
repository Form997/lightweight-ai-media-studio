"""Tier 2 E2E tests (E2E-M1): Boundary, Negative & Error Handling for Legal & Retraining Governance.

Covers 21 negative/boundary tests across F2 (6), F3 (5), F4 (5), and F6-governance (5).
Strictly opaque-box: invokes CLI (`python -m studio.cli ...`), HTTP API, and checks on-disk schemas
using only Python 3.11 stdlib and `tests.e2e.harness` (zero `studio.*` imports).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from typing import Any

from tests.e2e import harness


def _assert_no_cli_crash_or_argparse_error(
    testcase: unittest.TestCase,
    res: harness.CLIResult,
    context: str,
    allowed_invalid_choices: tuple[str, ...] = (),
) -> None:
    """Ensure CLI did not fail via unhandled traceback, unknown flag, or unimplemented subcommand."""
    stderr_lower = res.stderr.lower()
    testcase.assertNotIn(
        "unrecognized arguments",
        stderr_lower,
        msg=f"Rejected due to unknown CLI flag instead of domain rule ({context}):\n{res.stderr}",
    )
    if "invalid choice:" in stderr_lower:
        if not allowed_invalid_choices or not any(
            f"invalid choice: '{val.lower()}'" in stderr_lower for val in allowed_invalid_choices
        ):
            testcase.fail(
                f"Rejected due to unimplemented subcommand or unexpected argparse choice error ({context}):\n{res.stderr}"
            )
    testcase.assertNotIn(
        "traceback (most recent call last):",
        stderr_lower,
        msg=f"Unhandled Python traceback during {context}:\n{res.stderr}",
    )


def _assert_clean_cli_rejection(
    testcase: unittest.TestCase,
    res: harness.CLIResult,
    context: str,
    allowed_invalid_choices: tuple[str, ...] = (),
) -> None:
    """Ensure CLI rejected invalid input genuinely (not via argparse usage crash or unhandled traceback)."""
    testcase.assertNotEqual(
        res.returncode,
        0,
        msg=f"Expected non-zero exit for {context}, got 0.\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
    )
    _assert_no_cli_crash_or_argparse_error(
        testcase,
        res,
        context,
        allowed_invalid_choices=allowed_invalid_choices,
    )


def _make_manifest_file(
    tdir: Path,
    entries: list[dict[str, Any]],
    filename: str = "manifest.json",
) -> Path:
    path = tdir / filename
    path.write_text(
        json.dumps({"schema_version": "1.0", "entries": entries}, indent=2),
        encoding="utf-8",
    )
    return path


def _valid_entry(tdir: Path, entry_id: str = "valid_seed_img") -> dict[str, Any]:
    img = harness.make_synthetic_png(tdir / f"{entry_id}.png", 48, 48, pattern="near")
    return {
        "id": entry_id,
        "kind": "dataset_image",
        "modality": "image",
        "canonical_url": "https://upload.wikimedia.org/wikipedia/commons/clean_seed.png",
        "license_spdx": "CC0-1.0",
        "per_item_license_rule": "extmetadata_check",
        "attribution_text": "Clean CC0 seed sample",
        "retrieved_at_utc": "2026-11-27T10:00:00Z",
        "sha256": harness.sha256_file(img),
        "local_cache_path": str(img),
        "usage_scope": "train_data",
    }


def _snapshot_and_register_weights_cleanup(
    testcase: unittest.TestCase,
    created_versions: list[str],
) -> None:
    weights_dir = harness.REPO_ROOT / "weights"
    tracked_files = (
        weights_dir / "registry.json",
        weights_dir / "comparison_log.json",
        weights_dir / "CHANGELOG_VN.md",
        weights_dir / "active_manifest.json",
    )
    snapshots: dict[Path, bytes | None] = {
        fp: (fp.read_bytes() if fp.is_file() else None) for fp in tracked_files
    }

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


class TestTier2LegalSourceGateNegative(unittest.TestCase):
    """F2 — Legal Source Verification Gate Negative/Boundary (6 Tier 2 tests)."""

    def test_t2_f2_01_rejects_placeholder_fake_urls(self) -> None:
        bad_urls = (
            "https://example.com/dataset.tar.gz",
            "https://placeholder.org/media.png",
            "TODO",
            "http://localhost/fake-dataset.png",
        )
        for idx, url in enumerate(bad_urls):
            with self.subTest(url=url):
                with tempfile.TemporaryDirectory() as tmp:
                    tdir = Path(tmp)
                    entry = _valid_entry(tdir, f"bad_url_{idx}")
                    entry["canonical_url"] = url
                    mpath = _make_manifest_file(tdir, [entry])
                    res = harness.run_cli(["verify-sources", "--manifest", str(mpath), "--offline"])
                    _assert_clean_cli_rejection(self, res, f"placeholder URL {url}")

    def test_t2_f2_02_rejects_disallowed_nc_nd_proprietary_licenses(self) -> None:
        bad_licenses = ("CC-BY-NC-4.0", "CC-BY-ND-4.0", "Proprietary", "UNKNOWN")
        for idx, lic in enumerate(bad_licenses):
            with self.subTest(license=lic):
                with tempfile.TemporaryDirectory() as tmp:
                    tdir = Path(tmp)
                    entry = _valid_entry(tdir, f"bad_lic_{idx}")
                    entry["license_spdx"] = lic
                    mpath = _make_manifest_file(tdir, [entry])
                    res = harness.run_cli(["verify-sources", "--manifest", str(mpath), "--offline"])
                    _assert_clean_cli_rejection(self, res, f"disallowed license {lic}")

    def test_t2_f2_03_rejects_trap_datasets(self) -> None:
        traps = (
            ("maestro_piano", "https://magenta.tensorflow.org/datasets/maestro"),
            ("mtg_jamendo_audio", "https://github.com/MTG/mtg-jamendo-dataset"),
            ("dsprites_shapes", "https://github.com/deepmind/dsprites-dataset"),
            ("gtzan_music_genre", "https://archive.org/details/gtzan-dataset"),
        )
        for trap_id, trap_url in traps:
            with self.subTest(trap=trap_id):
                with tempfile.TemporaryDirectory() as tmp:
                    tdir = Path(tmp)
                    entry = _valid_entry(tdir, trap_id)
                    entry["canonical_url"] = trap_url
                    entry["license_spdx"] = "CC-BY-4.0"  # Even if mislabeled permissive
                    mpath = _make_manifest_file(tdir, [entry])
                    res = harness.run_cli(["verify-sources", "--manifest", str(mpath), "--offline"])
                    _assert_clean_cli_rejection(self, res, f"trap dataset {trap_id}")

    def test_t2_f2_04_rejects_missing_mandatory_schema_fields(self) -> None:
        required_subsets = ("sha256", "canonical_url", "license_spdx", "local_cache_path")
        for missing_key in required_subsets:
            with self.subTest(missing_key=missing_key):
                with tempfile.TemporaryDirectory() as tmp:
                    tdir = Path(tmp)
                    entry = _valid_entry(tdir, f"missing_{missing_key}")
                    entry.pop(missing_key, None)
                    mpath = _make_manifest_file(tdir, [entry])
                    res = harness.run_cli(["verify-sources", "--manifest", str(mpath), "--offline"])
                    _assert_clean_cli_rejection(self, res, f"missing field {missing_key}")

    def test_t2_f2_05_per_item_filter_blocks_tainted_mixed_license_item(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            clean = _valid_entry(tdir, "clean_item")
            tainted = _valid_entry(tdir, "tainted_nc_item")
            tainted["license_spdx"] = "CC-BY-NC-SA-4.0"
            tainted["canonical_url"] = "https://upload.wikimedia.org/wikipedia/commons/tainted_nc.png"
            mpath = _make_manifest_file(tdir, [clean, tainted])

            res = harness.run_cli(["verify-sources", "--manifest", str(mpath), "--offline"])
            _assert_no_cli_crash_or_argparse_error(self, res, "per-item mixed-license manifest")
            if isinstance(res.json_output, dict):
                report = res.json_output
                passed_ids = report.get("passed_ids")
                if isinstance(passed_ids, list):
                    self.assertNotIn(
                        "tainted_nc_item",
                        [str(x) for x in passed_ids],
                        msg=f"Mixed-license tainted item appeared in passed_ids: {report}",
                    )
                rejection_containers = [
                    report.get(k)
                    for k in (
                        "failures",
                        "blocked",
                        "rejected",
                        "excluded",
                        "failed",
                        "errors",
                        "blocked_ids",
                        "rejected_ids",
                        "excluded_ids",
                    )
                    if report.get(k) is not None
                ]
                tainted_in_rejected = "tainted_nc_item" in json.dumps(rejection_containers)
                status_rejected = report.get("ok") is False or report.get("valid") is False
                clean_filtered = (
                    isinstance(passed_ids, list)
                    and "clean_item" in [str(x) for x in passed_ids]
                    and tainted_in_rejected
                )
                self.assertTrue(
                    tainted_in_rejected and (status_rejected or clean_filtered),
                    msg=(
                        f"Mixed-license tainted item was not structured-rejected:\n"
                        f"REPORT:\n{report}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                    ),
                )
            else:
                _assert_clean_cli_rejection(self, res, "per-item mixed-license manifest")

    def test_t2_f2_06_http_post_sources_verify_invalid_manifest_no_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bad_entry = _valid_entry(tdir, "bad_http_verify")
            bad_entry["canonical_url"] = "https://example.com/fake_item.png"
            bad_entry["license_spdx"] = "CC-BY-NC-4.0"
            mpath = _make_manifest_file(tdir, [bad_entry])

            with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
                resp = harness.http_request(
                    srv.base_url,
                    "POST",
                    "/api/sources/verify",
                    body={"manifest_path": str(mpath), "entries": [bad_entry]},
                )
                is_rejected_status = resp.status in (400, 422)
                is_rejected_payload = (
                    resp.status == 200
                    and isinstance(resp.json_data, dict)
                    and resp.json_data.get("valid") is False
                )
                self.assertTrue(
                    is_rejected_status or is_rejected_payload,
                    msg=f"Expected rejection on tainted manifest, got HTTP {resp.status}: {resp.body_bytes!r}",
                )
                health = harness.http_request(srv.base_url, "GET", "/api/health")
                self.assertEqual(health.status, 200, msg="Server failed health check after invalid verify")


class TestTier2CleanRoomOriginalityNegative(unittest.TestCase):
    """F3 — Clean-Room Code Originality Checker Negative/Boundary (5 Tier 2 tests)."""

    @staticmethod
    def _detect_ref_flag() -> str | None:
        help_res = harness.run_cli(["check-originality", "--help"])
        text = (help_res.stdout + "\n" + help_res.stderr).lower()
        for flag in ("--ref-dir", "--reference-dir", "--reference", "--ref"):
            if flag in text:
                return flag
        return None

    @staticmethod
    def _substantive_original_code(renamed: bool = False) -> str:
        if not renamed:
            return (
                "def compute_spectral_band_energies(samples: list[float], bands: int) -> list[float]:\n"
                "    if bands <= 0 or not samples:\n"
                "        return []\n"
                "    stride = max(len(samples) // bands, 1)\n"
                "    energies: list[float] = []\n"
                "    for band_idx in range(bands):\n"
                "        start = band_idx * stride\n"
                "        end = min(start + stride, len(samples))\n"
                "        acc = 0.0\n"
                "        for pos in range(start, end):\n"
                "            val = samples[pos]\n"
                "            if val >= 0.0:\n"
                "                acc += val * val\n"
                "            else:\n"
                "                acc += (val * val) * 1.05\n"
                "        mean_val = acc / max(end - start, 1)\n"
                "        energies.append(round(mean_val, 6))\n"
                "    return energies\n"
            )
        return (
            "def calc_renamed_bucket_power(signal_arr: list[float], num_bins: int) -> list[float]:\n"
            "    if num_bins <= 0 or not signal_arr:\n"
            "        return []\n"
            "    step_sz = max(len(signal_arr) // num_bins, 1)\n"
            "    out_list: list[float] = []\n"
            "    for bin_k in range(num_bins):\n"
            "        lo = bin_k * step_sz\n"
            "        hi = min(lo + step_sz, len(signal_arr))\n"
            "        total = 0.0\n"
            "        for cursor in range(lo, hi):\n"
            "            elem = signal_arr[cursor]\n"
            "            if elem >= 0.0:\n"
            "                total += elem * elem\n"
            "            else:\n"
            "                total += (elem * elem) * 1.05\n"
            "        avg = total / max(hi - lo, 1)\n"
            "        out_list.append(round(avg, 6))\n"
            "    return out_list\n"
        )

    def test_t2_f3_01_fails_on_verbatim_ast_5gram_clone(self) -> None:
        ref_flag = self._detect_ref_flag()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_dir = tdir / "src"
            src_dir.mkdir()
            code = self._substantive_original_code(renamed=False)
            (src_dir / "cloned_module.py").write_text(code, encoding="utf-8")

            cmd = ["check-originality", "--src", str(src_dir)]
            if ref_flag:
                ref_dir = tdir / "ref"
                ref_dir.mkdir()
                (ref_dir / "ref_module.py").write_text(code, encoding="utf-8")
                cmd.extend([ref_flag, str(ref_dir)])
            else:
                (src_dir / "dup_module.py").write_text(code, encoding="utf-8")

            res = harness.run_cli(cmd)
            _assert_clean_cli_rejection(self, res, "verbatim AST 5-gram clone")

    def test_t2_f3_02_detects_renamed_variable_ast_clone(self) -> None:
        ref_flag = self._detect_ref_flag()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_dir = tdir / "src"
            src_dir.mkdir()
            base_code = self._substantive_original_code(renamed=False)
            renamed_code = self._substantive_original_code(renamed=True)
            (src_dir / "obfuscated_clone.py").write_text(renamed_code, encoding="utf-8")

            cmd = ["check-originality", "--src", str(src_dir)]
            if ref_flag:
                ref_dir = tdir / "ref"
                ref_dir.mkdir()
                (ref_dir / "ref_module.py").write_text(base_code, encoding="utf-8")
                cmd.extend([ref_flag, str(ref_dir)])
            else:
                (src_dir / "base_module.py").write_text(base_code, encoding="utf-8")

            res = harness.run_cli(cmd)
            _assert_clean_cli_rejection(self, res, "renamed-variable AST clone")

    def test_t2_f3_03_fails_on_nonexistent_src_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "does_not_exist_src"
            res = harness.run_cli(["check-originality", "--src", str(missing_dir)])
            _assert_clean_cli_rejection(self, res, "non-existent --src directory")

    def test_t2_f3_04_handles_syntax_error_python_file_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "broken_src"
            src_dir.mkdir()
            (src_dir / "broken.py").write_text("def invalid_syntax(:\n    return 1\n", encoding="utf-8")
            res = harness.run_cli(["check-originality", "--src", str(src_dir)])
            _assert_clean_cli_rejection(self, res, "SyntaxError file in --src")

    def test_t2_f3_05_rejects_empty_src_dir_no_python_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty_src"
            empty_dir.mkdir()
            (empty_dir / "notes.txt").write_text("Not a Python file.\n", encoding="utf-8")
            res = harness.run_cli(["check-originality", "--src", str(empty_dir)])
            _assert_clean_cli_rejection(self, res, "empty --src directory with zero .py files")


class TestTier2VerifiedDatasetIngestionNegative(unittest.TestCase):
    """F4 — Real Verified Seed Dataset Ingestion Negative/Boundary (5 Tier 2 tests)."""

    def test_t2_f4_01_prepare_data_rejects_disallowed_license_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            entry = _valid_entry(tdir, "nc_disallowed")
            entry["license_spdx"] = "CC-BY-NC-4.0"
            mpath = _make_manifest_file(tdir, [entry])
            out_dir = tdir / "out"
            res = harness.run_cli(["prepare-data", "--manifest", str(mpath), "--out", str(out_dir)])
            _assert_clean_cli_rejection(self, res, "prepare-data with CC-BY-NC-4.0 manifest")

    def test_t2_f4_02_prepare_data_fails_when_raw_file_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            entry = _valid_entry(tdir, "missing_raw_file")
            Path(entry["local_cache_path"]).unlink()
            mpath = _make_manifest_file(tdir, [entry])
            out_dir = tdir / "out"
            res = harness.run_cli(["prepare-data", "--manifest", str(mpath), "--out", str(out_dir)])
            _assert_clean_cli_rejection(self, res, "prepare-data with missing local_cache_path")

    def test_t2_f4_03_prepare_data_fails_on_sha256_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            entry = _valid_entry(tdir, "bad_sha_file")
            entry["sha256"] = "0" * 64
            mpath = _make_manifest_file(tdir, [entry])
            out_dir = tdir / "out"
            res = harness.run_cli(["prepare-data", "--manifest", str(mpath), "--out", str(out_dir)])
            _assert_clean_cli_rejection(self, res, "prepare-data with SHA-256 mismatch")

    def test_t2_f4_04_prepare_data_fails_on_corrupt_media_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            corrupt_png = tdir / "corrupt_img.png"
            corrupt_png.write_bytes(b"CORRUPT_NOT_A_PNG_BYTES_1234567890" * 4)
            entry = {
                "id": "corrupt_media_item",
                "kind": "dataset_image",
                "modality": "image",
                "canonical_url": "https://upload.wikimedia.org/wikipedia/commons/corrupt.png",
                "license_spdx": "CC0-1.0",
                "per_item_license_rule": "extmetadata_check",
                "attribution_text": "Corrupt media test",
                "retrieved_at_utc": "2026-11-27T10:00:00Z",
                "sha256": harness.sha256_file(corrupt_png),
                "local_cache_path": str(corrupt_png),
                "usage_scope": "train_data",
            }
            mpath = _make_manifest_file(tdir, [entry])
            out_dir = tdir / "out"
            res = harness.run_cli(["prepare-data", "--manifest", str(mpath), "--out", str(out_dir)])
            _assert_clean_cli_rejection(self, res, "prepare-data with corrupt media bytes")

    def test_t2_f4_05_prepare_data_fails_on_malformed_json_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bad_json = tdir / "bad_manifest.json"
            bad_json.write_text('{"schema_version": "1.0", "entries": [BROKEN_JSON', encoding="utf-8")
            out_dir = tdir / "out"
            res = harness.run_cli(["prepare-data", "--manifest", str(bad_json), "--out", str(out_dir)])
            _assert_clean_cli_rejection(self, res, "prepare-data with malformed JSON manifest")


class TestTier2RetrainingGovernanceNegative(unittest.TestCase):
    """F6-Governance — Reproducible Scratch Retraining & Registry Negative/Boundary (5 Tier 2 tests)."""

    def _prepare_temp_dataset(self, tmp_path: Path) -> Path:
        data_out = tmp_path / "prepared_data"
        res = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(data_out)])
        self.assertEqual(res.returncode, 0, msg=f"prepare-data setup failed:\n{res.stderr}")
        return data_out

    def test_t2_f6g_01_train_scratch_rejects_missing_data_or_fingerprint(self) -> None:
        _snapshot_and_register_weights_cleanup(self, ["v_e2e_bad_data1", "v_e2e_bad_data2"])
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            missing_dir = tdir / "nonexistent_data"
            res_missing = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(missing_dir),
                    "--modules",
                    "all",
                    "--seed",
                    "42",
                    "--epochs",
                    "1",
                    "--out-version",
                    "v_e2e_bad_data1",
                ]
            )
            _assert_clean_cli_rejection(self, res_missing, "train-scratch with missing --data dir")

            empty_data_dir = tdir / "no_fp_data"
            empty_data_dir.mkdir()
            res_no_fp = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(empty_data_dir),
                    "--modules",
                    "all",
                    "--seed",
                    "42",
                    "--epochs",
                    "1",
                    "--out-version",
                    "v_e2e_bad_data2",
                ]
            )
            _assert_clean_cli_rejection(self, res_no_fp, "train-scratch without dataset_fingerprint.json")

    def test_t2_f6g_02_train_scratch_rejects_zero_or_negative_epochs(self) -> None:
        _snapshot_and_register_weights_cleanup(self, ["v_e2e_ep0", "v_e2e_ep_neg"])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            for epochs_val, ver in (("0", "v_e2e_ep0"), ("-2", "v_e2e_ep_neg")):
                with self.subTest(epochs=epochs_val):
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
                            epochs_val,
                            "--out-version",
                            ver,
                        ]
                    )
                    _assert_clean_cli_rejection(self, res, f"train-scratch with --epochs {epochs_val}")

    def test_t2_f6g_03_train_scratch_rejects_unknown_module_name(self) -> None:
        _snapshot_and_register_weights_cleanup(self, ["v_e2e_bad_mod"])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            res = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(data_dir),
                    "--modules",
                    "NonExistentModuleXYZ",
                    "--seed",
                    "42",
                    "--epochs",
                    "1",
                    "--out-version",
                    "v_e2e_bad_mod",
                ]
            )
            _assert_clean_cli_rejection(self, res, "train-scratch with unknown module name")

    def test_t2_f6g_04_train_scratch_refuses_overwrite_existing_version(self) -> None:
        ver = "v_e2e_immut"
        _snapshot_and_register_weights_cleanup(self, [ver])
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = self._prepare_temp_dataset(Path(tmp))
            first = harness.run_cli(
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
            self.assertEqual(first.returncode, 0, msg=f"Initial train-scratch failed: {first.stderr}")

            vdir = harness.REPO_ROOT / "weights" / "versions" / ver
            before_hashes = {
                str(p.relative_to(vdir)): harness.sha256_file(p)
                for p in sorted(vdir.rglob("*"))
                if p.is_file()
            }

            second = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(data_dir),
                    "--modules",
                    "all",
                    "--seed",
                    "99",
                    "--epochs",
                    "1",
                    "--out-version",
                    ver,
                ]
            )
            _assert_clean_cli_rejection(self, second, "train-scratch overwriting immutable existing version")

            after_hashes = {
                str(p.relative_to(vdir)): harness.sha256_file(p)
                for p in sorted(vdir.rglob("*"))
                if p.is_file()
            }
            self.assertEqual(before_hashes, after_hashes, msg="Immutable version files were modified on rejected overwrite")

    def test_t2_f6g_05_http_post_weights_train_invalid_payload_preserves_registry(self) -> None:
        reg_path = harness.REPO_ROOT / "weights" / "registry.json"
        reg_before = reg_path.read_bytes() if reg_path.is_file() else None

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            resp = harness.http_request(
                srv.base_url,
                "POST",
                "/api/weights/train",
                body={
                    "data": "data/processed/nonexistent_e2e_dir",
                    "modules": "UnknownModule99",
                    "seed": 42,
                    "epochs": 0,
                    "out_version": "v_e2e_http_invalid",
                },
            )
            self.assertIn(
                resp.status,
                (400, 404, 422),
                msg=f"Expected 4xx on invalid /api/weights/train payload, got {resp.status}: {resp.body_bytes!r}",
            )
            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)

        reg_after = reg_path.read_bytes() if reg_path.is_file() else None
        self.assertEqual(reg_before, reg_after, msg="Invalid /api/weights/train mutated weights/registry.json")


if __name__ == "__main__":
    unittest.main()
