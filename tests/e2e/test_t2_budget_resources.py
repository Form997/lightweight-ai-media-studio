"""Tier 2 opaque-box E2E tests (E2E-M2): Negative & boundary tests for F1, F5, F6-resources."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tests.e2e import harness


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


def _create_isolated_repo_copy(dst_root: Path, copy_active_weights: bool = True) -> Path:
    """Copy minimal repo runtime directories into an isolated temp root without touching canonical state."""
    for rel in ("configs", "sources", "docs_vi"):
        src = harness.REPO_ROOT / rel
        if src.is_dir():
            shutil.copytree(src, dst_root / rel, dirs_exist_ok=True)

    ui_src = harness.REPO_ROOT / "studio" / "ui"
    if ui_src.is_dir():
        shutil.copytree(ui_src, dst_root / "studio" / "ui", dirs_exist_ok=True)

    weights_dst = dst_root / "weights"
    (weights_dst / "versions").mkdir(parents=True, exist_ok=True)
    active_dst = weights_dst / "active"
    active_dst.mkdir(parents=True, exist_ok=True)

    for fname in ("active_manifest.json", "registry.json", "comparison_log.json", "CHANGELOG_VN.md"):
        src_file = harness.REPO_ROOT / "weights" / fname
        if src_file.is_file():
            shutil.copy2(src_file, weights_dst / fname)

    if copy_active_weights:
        active_src = harness.REPO_ROOT / "weights" / "active"
        if active_src.is_dir():
            shutil.copytree(active_src, active_dst, dirs_exist_ok=True)

    for fname in ("README.md", "ATTRIBUTION.md", "PROVENANCE.md"):
        src_file = harness.REPO_ROOT / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst_root / fname)

    return dst_root


def _write_sized_dummy_file(path: Path, size_bytes: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        if size_bytes > 0:
            fh.seek(size_bytes - 1)
            fh.write(b"\x00")
    return path


class TestT2BudgetAndResources(unittest.TestCase):
    """15 Tier 2 negative & boundary tests for F1, F5, and F6-resources."""

    # ------------------------------------------------------------------
    # F1 — Offline Guard & Environment Negative Tests (5 tests)
    # ------------------------------------------------------------------

    def test_t2_f1_01_verify_offline_rejects_external_cdn_url_in_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = _create_isolated_repo_copy(Path(tmp), copy_active_weights=True)
            index_html = tmp_root / "studio" / "ui" / "index.html"
            index_html.parent.mkdir(parents=True, exist_ok=True)
            if index_html.is_file():
                orig = index_html.read_text(encoding="utf-8", errors="replace")
            else:
                orig = "<html><head></head><body></body></html>"
            injected = orig + '\n<script src="https://cdn.example.com/malicious.js"></script>\n'
            index_html.write_text(injected, encoding="utf-8")

            with self.assertRaises(AssertionError):
                harness.assert_no_external_urls(injected)

            res = harness.run_cli(
                ["verify-offline"],
                cwd=tmp_root,
                env_overrides={"STUDIO_ROOT": str(tmp_root)},
                timeout=60,
            )
            _assert_clean_cli_rejection(self, res, "verify-offline with external CDN URL in UI")

    def test_t2_f1_02_verify_offline_rejects_active_manifest_sha256_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = _create_isolated_repo_copy(Path(tmp), copy_active_weights=True)
            manifest_path = tmp_root / "weights" / "active_manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            else:
                manifest = {
                    "active_version": "v1",
                    "weights_dir": "weights/active",
                    "total_bytes": 16,
                    "total_mb": 0.0,
                    "sha256_map": {"SharedConditioner.pt": "0" * 64},
                }

            sha_map = manifest.get("sha256_map") or {}
            if not sha_map:
                dummy = tmp_root / "weights" / "active" / "SharedConditioner.pt"
                dummy.write_bytes(b"corrupted_payload")
                sha_map = {"SharedConditioner.pt": "f" * 64}
            else:
                first_key = next(iter(sha_map))
                sha_map[first_key] = ("0" * 64) if sha_map[first_key] != ("0" * 64) else ("f" * 64)
            manifest["sha256_map"] = sha_map
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            res = harness.run_cli(
                ["verify-offline"],
                cwd=tmp_root,
                env_overrides={"STUDIO_ROOT": str(tmp_root)},
                timeout=60,
            )
            _assert_clean_cli_rejection(self, res, "verify-offline with active_manifest SHA-256 mismatch")

    def test_t2_f1_03_verify_offline_rejects_malformed_studio_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = _create_isolated_repo_copy(Path(tmp), copy_active_weights=True)
            cfg_path = tmp_root / "configs" / "studio_config.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text("{malformed_json: [1, 2,", encoding="utf-8")

            res = harness.run_cli(
                ["verify-offline"],
                cwd=tmp_root,
                env_overrides={"STUDIO_ROOT": str(tmp_root)},
                timeout=60,
            )
            _assert_clean_cli_rejection(self, res, "verify-offline with malformed studio_config.json")

    def test_t2_f1_04_offline_mode_blocks_outbound_network_socket(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            remote_manifest = tdir / "remote_only_manifest.json"
            remote_manifest.write_text(
                json.dumps(
                    [
                        {
                            "id": "uncached_remote_item",
                            "kind": "dataset",
                            "modality": "image",
                            "canonical_url": "https://zenodo.org/records/99999999/files/missing.zip",
                            "license_spdx": "CC0-1.0",
                            "per_item_license_rule": "all_cc0",
                            "attribution_text": "Test uncached item",
                            "retrieved_at_utc": "2026-11-27T00:00:00Z",
                            "sha256": "a" * 64,
                            "local_cache_path": str(tdir / "does_not_exist.zip"),
                            "usage_scope": "train",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            poisoned = {
                "OFFLINE_MODE": "1",
                "HTTP_PROXY": "http://127.0.0.1:9",
                "HTTPS_PROXY": "http://127.0.0.1:9",
                "ALL_PROXY": "http://127.0.0.1:9",
            }
            src_res = harness.run_cli(
                ["verify-sources", "--manifest", str(remote_manifest), "--offline"],
                env_overrides=poisoned,
                timeout=30,
            )
            _assert_clean_cli_rejection(self, src_res, "verify-sources on uncached remote manifest in offline mode")

            off_res = harness.run_cli(["verify-offline"], env_overrides=poisoned, timeout=60)
            self.assertEqual(off_res.returncode, 0, msg=f"verify-offline failed under poisoned proxy: {off_res.stderr}")

    def test_t2_f1_05_verify_offline_rejects_missing_active_weights_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = _create_isolated_repo_copy(Path(tmp), copy_active_weights=False)
            active_dir = tmp_root / "weights" / "active"
            if active_dir.exists():
                shutil.rmtree(active_dir)

            res = harness.run_cli(
                ["verify-offline"],
                cwd=tmp_root,
                env_overrides={"STUDIO_ROOT": str(tmp_root)},
                timeout=60,
            )
            _assert_clean_cli_rejection(self, res, "verify-offline with missing weights/active directory")
            combined = (res.stdout + "\n" + res.stderr).strip()
            self.assertTrue(len(combined) > 0, "Expected clear diagnostic output for missing weights/active")

    # ------------------------------------------------------------------
    # F5 — 6-Module ~100 MB Model Budget Negative Tests (5 tests)
    # ------------------------------------------------------------------

    def test_t2_f5_01_audit_weights_rejects_oversized_dir_over_110mb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            oversized_dir = Path(tmp) / "oversized_weights"
            oversized_dir.mkdir(parents=True, exist_ok=True)
            # 6 modules totaling 115 MB (> 110.0 MB hard ceiling)
            per_file_bytes = 20 * 1024 * 1024  # 20 MB * 6 = 120 MB
            names = (
                "SharedConditioner.pt",
                "ImgFlowUNet.pt",
                "CharEncoder.pt",
                "SceneryLayerNet.pt",
                "TemporalMotionNet.pt",
                "MelGenerator.pt",
            )
            for fname in names:
                _write_sized_dummy_file(oversized_dir / fname, per_file_bytes)

            res = harness.run_cli(["audit-weights", "--weights-dir", str(oversized_dir)], timeout=60)
            _assert_clean_cli_rejection(self, res, "audit-weights for >110 MB weights")
            if isinstance(res.json_output, dict):
                self.assertIs(res.json_output.get("within_budget"), False)
                self.assertGreater(float(res.json_output.get("total_mb", 0.0)), 110.0)

    def test_t2_f5_02_audit_weights_rejects_nonexistent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "nonexistent_weights_dir"
            res = harness.run_cli(["audit-weights", "--weights-dir", str(missing_dir)], timeout=30)
            _assert_clean_cli_rejection(self, res, "audit-weights on nonexistent directory")

    def test_t2_f5_03_audit_weights_rejects_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty_weights_dir"
            empty_dir.mkdir(parents=True, exist_ok=True)
            res = harness.run_cli(["audit-weights", "--weights-dir", str(empty_dir)], timeout=30)
            _assert_clean_cli_rejection(self, res, "audit-weights on empty directory")
            if isinstance(res.json_output, dict) and "within_budget" in res.json_output:
                if res.json_output.get("total_bytes", 0) == 0:
                    # Completeness / missing weights check must still trigger non-zero exit (asserted above)
                    self.assertEqual(int(res.json_output["total_bytes"]), 0)

    def test_t2_f5_04_api_activate_nonexistent_version_preserves_active_manifest(self) -> None:
        manifest_path = harness.REPO_ROOT / "weights" / "active_manifest.json"
        orig_manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            health_before = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health_before.status, 200)
            orig_ver = health_before.json_data["active_version"]

            res = harness.http_request(
                srv.base_url,
                "POST",
                "/api/weights/activate",
                body={"version": "v_does_not_exist_9999"},
            )
            self.assertIn(res.status, (400, 404, 422), msg=f"Unexpected status {res.status}")

            health_after = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health_after.status, 200)
            self.assertEqual(health_after.json_data["active_version"], orig_ver)

        if orig_manifest_bytes is not None:
            self.assertEqual(manifest_path.read_bytes(), orig_manifest_bytes)

    def test_t2_f5_05_corrupted_truncated_weight_file_caught_by_audit_or_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corrupt_dir = Path(tmp) / "corrupt_weights"
            corrupt_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("SharedConditioner.pt", "ImgFlowUNet.pt"):
                (corrupt_dir / fname).write_bytes(b"NOT_A_VALID_PYTORCH_ZIP_OR_SAFETENSORS")

            res = harness.run_cli(["audit-weights", "--weights-dir", str(corrupt_dir)], timeout=30)
            _assert_clean_cli_rejection(self, res, "audit-weights on corrupt/truncated weight files")

    # ------------------------------------------------------------------
    # F6 — Resource Bounds, RAM & Guardrails Negative Tests (5 tests)
    # ------------------------------------------------------------------

    def test_t2_f6r_01_train_scratch_rejects_corrupted_dataset_without_hang(self) -> None:
        bad_ver = "v_e2e_t2_bad_data"
        ver_dir = harness.REPO_ROOT / "weights" / "versions" / bad_ver
        self.addCleanup(lambda: shutil.rmtree(ver_dir, ignore_errors=True))

        with tempfile.TemporaryDirectory() as tmp:
            bad_data = Path(tmp) / "corrupt_processed"
            bad_data.mkdir(parents=True, exist_ok=True)
            (bad_data / "dataset_fingerprint.json").write_text("{broken_json", encoding="utf-8")
            (bad_data / "train.json").write_bytes(b"\x00\xff\xfe\xfd_corrupt_bytes")
            (bad_data / "bad_sample.png").write_bytes(b"INVALID_PNG_HEADER")
            (bad_data / "bad_audio.wav").write_bytes(b"INVALID_WAV_HEADER")

            res = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    str(bad_data),
                    "--modules",
                    "all",
                    "--seed",
                    "42",
                    "--epochs",
                    "1",
                    "--out-version",
                    bad_ver,
                ],
                timeout=60,
            )
            _assert_clean_cli_rejection(self, res, "train-scratch on corrupted dataset")
            self.assertLess(res.elapsed_sec, 60.0)
            self.assertFalse(ver_dir.exists(), "Failed training must not leave partial output version")

    def test_t2_f6r_02_budget_guard_blocks_activating_oversized_version(self) -> None:
        oversized_ver = "v_e2e_t2_oversized"
        ver_dir = harness.REPO_ROOT / "weights" / "versions" / oversized_ver
        manifest_path = harness.REPO_ROOT / "weights" / "active_manifest.json"
        orig_manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
        orig_active = (
            json.loads(orig_manifest_bytes.decode("utf-8")).get("active_version")
            if orig_manifest_bytes
            else None
        )

        def _cleanup() -> None:
            if orig_active:
                try:
                    with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
                        harness.http_request(
                            srv.base_url,
                            "POST",
                            "/api/weights/activate",
                            body={"version": orig_active},
                        )
                except Exception:
                    pass
            if orig_manifest_bytes is not None:
                manifest_path.write_bytes(orig_manifest_bytes)
            shutil.rmtree(ver_dir, ignore_errors=True)

        self.addCleanup(_cleanup)

        _write_sized_dummy_file(ver_dir / "oversized_bundle.pt", 115 * 1024 * 1024)

        audit_res = harness.run_cli(["audit-weights", "--weights-dir", str(ver_dir)], timeout=60)
        _assert_clean_cli_rejection(self, audit_res, "audit-weights on oversized version dir")

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            act_res = harness.http_request(
                srv.base_url,
                "POST",
                "/api/weights/activate",
                body={"version": oversized_ver},
            )
            self.assertIn(act_res.status, (400, 404, 422), msg=f"Oversized version activation was not blocked: {act_res.status}")
            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)
            self.assertNotEqual(health.json_data.get("active_version"), oversized_ver)

    def test_t2_f6r_03_run_image_fails_cleanly_when_active_weights_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = _create_isolated_repo_copy(Path(tmp), copy_active_weights=False)
            empty_active = tmp_root / "weights" / "active"
            empty_active.mkdir(parents=True, exist_ok=True)
            manifest_path = tmp_root / "weights" / "active_manifest.json"
            if manifest_path.is_file():
                manifest_path.unlink()
            out_dir = tmp_root / "out_img"

            res = harness.run_cli(
                ["run-image", "--mode", "generate", "--prompt", "test", "--count", "1", "--out", str(out_dir)],
                cwd=tmp_root,
                env_overrides={"STUDIO_ROOT": str(tmp_root)},
                timeout=60,
            )
            _assert_clean_cli_rejection(self, res, "run-image when active weights are empty")
            self.assertTrue((res.stdout + res.stderr).strip(), "Expected actionable error message")

    def test_t2_f6r_04_invalid_thread_config_override_rejected_or_clamped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = _create_isolated_repo_copy(Path(tmp), copy_active_weights=True)
            cfg_path = tmp_root / "configs" / "studio_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["runtime"]["num_threads"] = -4
            cfg["runtime"]["interop_threads"] = -1
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            res = harness.run_cli(
                ["audit-weights", "--weights-dir", str(tmp_root / "weights" / "active")],
                cwd=tmp_root,
                env_overrides={
                    "STUDIO_ROOT": str(tmp_root),
                    "OMP_NUM_THREADS": "-4",
                    "STUDIO_NUM_THREADS": "-4",
                },
                timeout=60,
            )
            # Either cleanly rejected (non-zero without unhandled crash) or clamped safely (returncode == 0)
            if res.returncode == 0:
                self.assertIsInstance(res.json_output, dict)
            else:
                _assert_clean_cli_rejection(self, res, "invalid thread config override")
                self.assertNotIn("AssertionError", res.stderr)
                self.assertTrue((res.stdout + res.stderr).strip())

    def test_t2_f6r_05_repeated_sequential_inference_no_leak_or_failure_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rss_samples: list[float] = []
            byte_samples: list[int] = []

            for idx in range(3):
                out_dir = tdir / f"run_{idx}"
                res = harness.run_cli(
                    [
                        "run-image",
                        "--mode",
                        "generate",
                        "--prompt",
                        f"sequential test {idx}",
                        "--count",
                        "1",
                        "--out",
                        str(out_dir),
                    ],
                    timeout=120,
                    offline=True,
                )
                self.assertEqual(res.returncode, 0, msg=f"Run {idx} failed: {res.stderr}")
                pngs = sorted(out_dir.rglob("*.png"))
                self.assertGreaterEqual(len(pngs), 1, f"Run {idx} produced no PNG")
                info = harness.validate_png_file(pngs[0])
                self.assertTrue(info["valid"], msg=info)
                byte_samples.append(harness.measure_dir_bytes(out_dir))
                if res.peak_rss_mb is not None:
                    self.assertLess(res.peak_rss_mb, 1200.0)
                    rss_samples.append(res.peak_rss_mb)

            if len(rss_samples) >= 2:
                self.assertLessEqual(max(rss_samples), min(rss_samples) * 2.0 + 100.0)
            self.assertTrue(all(b > 0 for b in byte_samples))


if __name__ == "__main__":
    unittest.main()
