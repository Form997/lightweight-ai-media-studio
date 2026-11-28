"""Tier 1 opaque-box E2E tests (E2E-M2): F1 (Bootstrap/Offline), F5 (~100 MB Models), F6 (Resources/Bounds)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.e2e import harness


SIX_MODULE_KEYS = (
    "SharedConditioner",
    "ImgVAE",
    "ImgFlowUNet",
    "CharEncoder",
    "CharCrossAdapter",
    "SceneryLayerNet",
    "TemporalMotionNet",
    "MelGenerator",
    "MelToWaveVocoder",
)

SIX_LOGICAL_GROUPS = (
    ("SharedConditioner",),
    ("ImgVAE", "ImgFlowUNet"),
    ("CharEncoder", "CharCrossAdapter"),
    ("SceneryLayerNet",),
    ("TemporalMotionNet",),
    ("MelGenerator", "MelToWaveVocoder"),
)


def _snapshot_weight_metadata(repo_root: Path) -> dict[Path, bytes | None]:
    targets = [
        repo_root / "weights" / "active_manifest.json",
        repo_root / "weights" / "registry.json",
        repo_root / "weights" / "comparison_log.json",
        repo_root / "weights" / "CHANGELOG_VN.md",
    ]
    return {p: (p.read_bytes() if p.is_file() else None) for p in targets}


def _restore_weight_metadata(snapshot: dict[Path, bytes | None]) -> None:
    for path, content in snapshot.items():
        if content is None:
            if path.exists():
                path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


class TestT1BudgetAndResources(unittest.TestCase):
    """15 Tier 1 happy-path tests for F1, F5, and F6-resources."""

    def _register_version_cleanup(self, test_version: str) -> None:
        weights_dir = harness.REPO_ROOT / "weights"
        manifest_path = weights_dir / "active_manifest.json"
        orig_active: str | None = None
        if manifest_path.is_file():
            try:
                orig_active = json.loads(manifest_path.read_text(encoding="utf-8")).get("active_version")
            except Exception:
                orig_active = None
        meta_snapshot = _snapshot_weight_metadata(harness.REPO_ROOT)

        active_dir = weights_dir / "active"
        active_existed = active_dir.is_dir()
        active_backup_td: tempfile.TemporaryDirectory[str] | None = None
        if active_existed:
            active_backup_td = tempfile.TemporaryDirectory()
            shutil.copytree(active_dir, Path(active_backup_td.name) / "active")

        def _cleanup() -> None:
            try:
                activated_ok = False
                if orig_active:
                    try:
                        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
                            res = harness.http_request(
                                srv.base_url,
                                "POST",
                                "/api/weights/activate",
                                body={"version": orig_active},
                            )
                            activated_ok = res.status == 200
                    except Exception:
                        activated_ok = False

                if not activated_ok:
                    if active_dir.exists():
                        shutil.rmtree(active_dir, ignore_errors=True)
                    if active_existed and active_backup_td is not None:
                        backup_active = Path(active_backup_td.name) / "active"
                        if backup_active.is_dir():
                            shutil.copytree(backup_active, active_dir)
                elif active_existed and active_backup_td is not None:
                    backup_active = Path(active_backup_td.name) / "active"
                    expected_names = {p.name for p in backup_active.iterdir()} if backup_active.is_dir() else set()
                    if active_dir.is_dir():
                        for item in active_dir.iterdir():
                            if item.name not in expected_names:
                                if item.is_dir():
                                    shutil.rmtree(item, ignore_errors=True)
                                else:
                                    item.unlink(missing_ok=True)

                _restore_weight_metadata(meta_snapshot)
                ver_dir = weights_dir / "versions" / test_version
                if ver_dir.exists():
                    shutil.rmtree(ver_dir, ignore_errors=True)
            finally:
                if active_backup_td is not None:
                    active_backup_td.cleanup()

        self.addCleanup(_cleanup)

    # ------------------------------------------------------------------
    # F1 — Environment Bootstrap & Offline Guard (5 tests)
    # ------------------------------------------------------------------

    def test_t1_f1_01_venv_python311_and_core_imports(self) -> None:
        venv_py = harness.REPO_ROOT / ".venv" / "Scripts" / "python.exe"
        self.assertTrue(venv_py.is_file(), f"Expected .venv Python at {venv_py}")

        resolved = Path(harness.find_python_executable(harness.REPO_ROOT)).resolve()
        self.assertEqual(resolved, venv_py.resolve())
        self.assertNotIn("windowsapps", str(resolved).lower())

        env = harness.build_offline_env(harness.REPO_ROOT)
        proc = subprocess.run(
            [
                str(resolved),
                "-c",
                (
                    "import json, sys, torch, numpy, PIL; "
                    "from PIL import Image; "
                    "print(json.dumps({"
                    "'version': list(sys.version_info[:2]), "
                    "'cuda': torch.cuda.is_available(), "
                    "'torch': torch.__version__, "
                    "'numpy': numpy.__version__, "
                    "'pil': PIL.__version__"
                    "}))"
                ),
            ],
            cwd=str(harness.REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(tuple(info["version"]), (3, 11))
        self.assertFalse(info["cuda"], "Expected CPU-only PyTorch runtime")

    def test_t1_f1_02_verify_offline_succeeds_under_poisoned_proxy(self) -> None:
        res = harness.run_cli(
            ["verify-offline"],
            cwd=harness.REPO_ROOT,
            env_overrides={
                "OFFLINE_MODE": "1",
                "HTTP_PROXY": "http://127.0.0.1:9",
                "HTTPS_PROXY": "http://127.0.0.1:9",
                "ALL_PROXY": "http://127.0.0.1:9",
                "http_proxy": "http://127.0.0.1:9",
                "https_proxy": "http://127.0.0.1:9",
            },
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        if res.json_output is not None and isinstance(res.json_output, dict):
            if "passed" in res.json_output:
                self.assertTrue(res.json_output["passed"])
            if "offline_mode" in res.json_output:
                self.assertTrue(res.json_output["offline_mode"])

    def test_t1_f1_03_api_health_reports_ok_and_offline_mode(self) -> None:
        poisoned_env = {
            "OFFLINE_MODE": "1",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        }
        with harness.StudioServerContext(cwd=harness.REPO_ROOT, env_overrides=poisoned_env) as srv:
            res = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(res.status, 200, msg=res.body_bytes.decode("utf-8", errors="replace"))
            self.assertIsInstance(res.json_data, dict)
            self.assertEqual(res.json_data.get("status"), "ok")
            self.assertIs(res.json_data.get("offline_mode"), True)
            self.assertTrue(res.json_data.get("active_version"))
            self.assertIsInstance(res.json_data.get("total_weight_mb"), (int, float))
            self.assertLessEqual(float(res.json_data["total_weight_mb"]), 110.0)

    def test_t1_f1_04_bootstrap_run_and_offline_scripts_present(self) -> None:
        scripts_dir = harness.REPO_ROOT / "scripts"
        bootstrap_ps1 = scripts_dir / "bootstrap.ps1"
        run_studio_ps1 = scripts_dir / "run_studio.ps1"
        offline_check_ps1 = scripts_dir / "offline_check.ps1"

        for script in (bootstrap_ps1, run_studio_ps1, offline_check_ps1):
            self.assertTrue(script.is_file(), f"Missing required script: {script}")
            content = script.read_text(encoding="utf-8")
            self.assertGreater(len(content.strip()), 20, f"Script is empty: {script}")

        bootstrap_text = bootstrap_ps1.read_text(encoding="utf-8")
        self.assertIn(".venv", bootstrap_text)
        self.assertIn("--no-index", bootstrap_text)
        self.assertIn("OMP_NUM_THREADS", bootstrap_text)

        run_text = run_studio_ps1.read_text(encoding="utf-8")
        self.assertIn("OFFLINE_MODE", run_text)
        harness.assert_no_external_urls(run_text)

        offline_text = offline_check_ps1.read_text(encoding="utf-8")
        self.assertIn("OFFLINE_MODE", offline_text)
        harness.assert_no_external_urls(offline_text)

    def test_t1_f1_05_cli_cpu_only_thread_and_ram_ceiling(self) -> None:
        cfg_path = harness.REPO_ROOT / "configs" / "studio_config.json"
        self.assertTrue(cfg_path.is_file(), f"Missing config: {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertIs(cfg["runtime"]["offline_mode"], True)
        self.assertLessEqual(int(cfg["runtime"]["num_threads"]), 2)

        res = harness.run_cli(["audit-weights", "--weights-dir", "weights/active"], offline=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertLess(res.elapsed_sec, 30.0)
        if res.peak_rss_mb is not None:
            self.assertGreater(res.peak_rss_mb, 0.0)
            self.assertLess(res.peak_rss_mb, 1200.0)

    # ------------------------------------------------------------------
    # F5 — 6-Module ~100 MB Clean-Room Models (5 tests)
    # ------------------------------------------------------------------

    def test_t1_f5_01_audit_weights_cli_contract(self) -> None:
        res = harness.run_cli(["audit-weights", "--weights-dir", "weights/active"])
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertIsInstance(res.json_output, dict, msg=f"Expected JSON output, got: {res.stdout}")
        for key in ("total_bytes", "total_mb", "total_params", "within_budget"):
            self.assertIn(key, res.json_output)
        self.assertGreater(int(res.json_output["total_bytes"]), 0)
        self.assertGreater(float(res.json_output["total_mb"]), 0.0)
        self.assertGreater(int(res.json_output["total_params"]), 0)
        self.assertIs(res.json_output["within_budget"], True)

    def test_t1_f5_02_active_weights_size_near_100mb_target_and_within_110mb_ceiling(self) -> None:
        active_dir = harness.REPO_ROOT / "weights" / "active"
        self.assertTrue(active_dir.is_dir(), f"Missing active weights dir: {active_dir}")
        disk_bytes = harness.measure_dir_bytes(active_dir)
        disk_mb = disk_bytes / (1024.0 * 1024.0)

        res = harness.run_cli(["audit-weights", "--weights-dir", "weights/active"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIsInstance(res.json_output, dict)

        total_mb = float(res.json_output["total_mb"])
        total_params = int(res.json_output["total_params"])
        self.assertLessEqual(total_mb, 110.0)
        self.assertGreaterEqual(total_mb, 85.0, msg="Active weights unexpectedly far below ~100 MB target")
        self.assertLessEqual(disk_mb, 110.0)
        self.assertAlmostEqual(disk_mb, total_mb, delta=2.0)
        self.assertGreaterEqual(total_params, 20_000_000)
        self.assertLessEqual(total_params, 27_500_000)

    def test_t1_f5_03_all_six_modules_accounted_in_active_manifest(self) -> None:
        manifest_path = harness.REPO_ROOT / "weights" / "active_manifest.json"
        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        for field in ("active_version", "weights_dir", "total_bytes", "total_mb", "sha256_map"):
            self.assertIn(field, manifest)
        sha_map = manifest["sha256_map"]
        self.assertIsInstance(sha_map, dict)
        self.assertGreaterEqual(len(sha_map), 6)

        active_dir = harness.REPO_ROOT / "weights" / "active"
        serialized_keys = " ".join(sha_map.keys()).lower()
        if "modules" in manifest:
            serialized_keys += " " + json.dumps(manifest["modules"]).lower()

        for group in SIX_LOGICAL_GROUPS:
            self.assertTrue(
                any(name.lower() in serialized_keys for name in group),
                msg=f"Module group {group} missing from active_manifest.json",
            )

        for rel_name, expected_sha in sha_map.items():
            weight_file = active_dir / Path(rel_name).name
            if not weight_file.is_file():
                weight_file = harness.REPO_ROOT / rel_name
            self.assertTrue(weight_file.is_file(), f"Missing active weight file for {rel_name}")
            self.assertEqual(harness.sha256_file(weight_file), expected_sha)

    def test_t1_f5_04_api_get_weights_matches_active_manifest(self) -> None:
        manifest = json.loads((harness.REPO_ROOT / "weights" / "active_manifest.json").read_text(encoding="utf-8"))
        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            res = harness.http_request(srv.base_url, "GET", "/api/weights")
            self.assertEqual(res.status, 200)
            self.assertIsInstance(res.json_data, dict)
            self.assertEqual(res.json_data.get("active_version"), manifest["active_version"])
            versions = res.json_data.get("versions")
            self.assertIsInstance(versions, list)
            self.assertGreaterEqual(len(versions), 1)
            if "total_mb" in res.json_data:
                self.assertAlmostEqual(float(res.json_data["total_mb"]), float(manifest["total_mb"]), delta=0.5)

    def test_t1_f5_05_api_post_weights_activate_switches_atomically_and_restores(self) -> None:
        test_ver = "v_e2e_f5_switch"
        self._register_version_cleanup(test_ver)

        # Ensure an alternate version exists for switching
        train_res = harness.run_cli(
            [
                "train-scratch",
                "--data",
                "data/processed/v1",
                "--modules",
                "all",
                "--seed",
                "42",
                "--epochs",
                "1",
                "--out-version",
                test_ver,
            ],
            timeout=180,
        )
        self.assertEqual(train_res.returncode, 0, msg=f"stdout={train_res.stdout}\nstderr={train_res.stderr}")

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            health_before = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health_before.status, 200)
            orig_ver = health_before.json_data["active_version"]

            act_res = harness.http_request(
                srv.base_url,
                "POST",
                "/api/weights/activate",
                body={"version": test_ver},
            )
            self.assertEqual(act_res.status, 200, msg=act_res.body_bytes.decode("utf-8", errors="replace"))

            health_after = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health_after.status, 200)
            self.assertEqual(health_after.json_data.get("active_version"), test_ver)

            # Switch back explicitly as well as via addCleanup
            restore_res = harness.http_request(
                srv.base_url,
                "POST",
                "/api/weights/activate",
                body={"version": orig_ver},
            )
            self.assertEqual(restore_res.status, 200)

    # ------------------------------------------------------------------
    # F6 — Resource Bounds, RAM, Timing & Benchmarks (5 tests)
    # ------------------------------------------------------------------

    def test_t1_f6r_01_train_scratch_single_epoch_runtime_and_benchmark_metrics(self) -> None:
        test_ver = "v_e2e_f6r_bench"
        self._register_version_cleanup(test_ver)

        res = harness.run_cli(
            [
                "train-scratch",
                "--data",
                "data/processed/v1",
                "--modules",
                "all",
                "--seed",
                "42",
                "--epochs",
                "1",
                "--out-version",
                test_ver,
            ],
            timeout=180,
        )
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertLess(res.elapsed_sec, 120.0)

        reg_path = harness.REPO_ROOT / "weights" / "registry.json"
        comp_path = harness.REPO_ROOT / "weights" / "comparison_log.json"
        self.assertTrue(reg_path.is_file())
        self.assertTrue(comp_path.is_file())
        reg_text = reg_path.read_text(encoding="utf-8")
        comp_text = comp_path.read_text(encoding="utf-8")
        self.assertIn(test_ver, reg_text)
        self.assertIn(test_ver, comp_text)

    def test_t1_f6r_02_train_scratch_peak_rss_under_lightweight_ceiling(self) -> None:
        test_ver = "v_e2e_f6r_ram"
        self._register_version_cleanup(test_ver)

        res = harness.run_cli(
            [
                "train-scratch",
                "--data",
                "data/processed/v1",
                "--modules",
                "all",
                "--seed",
                "42",
                "--epochs",
                "1",
                "--out-version",
                test_ver,
            ],
            timeout=180,
        )
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertGreater(res.elapsed_sec, 0.0)
        if res.peak_rss_mb is not None:
            self.assertGreater(res.peak_rss_mb, 0.0)
            self.assertLess(res.peak_rss_mb, 1500.0, msg="Training peak RSS exceeded lightweight ceiling")

    def test_t1_f6r_03_inference_peak_rss_under_lightweight_ceiling(self) -> None:
        proj_id = "e2e_f6r_vid_ram"
        proj_dir = harness.REPO_ROOT / "workspace" / "projects" / proj_id
        self.addCleanup(lambda: shutil.rmtree(proj_dir, ignore_errors=True))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            img_out = tdir / "img_out"
            vid_out = tdir / "vid_out"
            mus_out = tdir / "mus_out"

            r_img = harness.run_cli(
                ["run-image", "--mode", "generate", "--prompt", "calm forest", "--count", "1", "--out", str(img_out)],
                timeout=120,
            )
            self.assertEqual(r_img.returncode, 0, msg=r_img.stderr)
            if r_img.peak_rss_mb is not None:
                self.assertLess(r_img.peak_rss_mb, 1200.0)

            r_vid = harness.run_cli(
                [
                    "run-video",
                    "--mode",
                    "generate",
                    "--prompt",
                    "character walking",
                    "--frames",
                    "2",
                    "--fps",
                    "2",
                    "--project",
                    proj_id,
                    "--out",
                    str(vid_out),
                ],
                timeout=120,
            )
            self.assertEqual(r_vid.returncode, 0, msg=r_vid.stderr)
            if r_vid.peak_rss_mb is not None:
                self.assertLess(r_vid.peak_rss_mb, 1200.0)

            r_mus = harness.run_cli(
                [
                    "run-music",
                    "--mode",
                    "generate",
                    "--prompt",
                    "soft piano",
                    "--bpm",
                    "90",
                    "--duration-sec",
                    "1.0",
                    "--out",
                    str(mus_out),
                ],
                timeout=120,
            )
            self.assertEqual(r_mus.returncode, 0, msg=r_mus.stderr)
            if r_mus.peak_rss_mb is not None:
                self.assertLess(r_mus.peak_rss_mb, 1200.0)

    def test_t1_f6r_04_train_scratch_single_module_within_budget(self) -> None:
        test_ver = "v_e2e_f6r_single_mod"
        self._register_version_cleanup(test_ver)

        res = harness.run_cli(
            [
                "train-scratch",
                "--data",
                "data/processed/v1",
                "--modules",
                "ImgFlowUNet",
                "--seed",
                "42",
                "--epochs",
                "1",
                "--out-version",
                test_ver,
            ],
            timeout=180,
        )
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")

        ver_dir = harness.REPO_ROOT / "weights" / "versions" / test_ver
        self.assertTrue(ver_dir.is_dir(), f"Missing version dir: {ver_dir}")
        audit = harness.run_cli(["audit-weights", "--weights-dir", str(ver_dir)])
        self.assertEqual(audit.returncode, 0, msg=audit.stderr)
        self.assertIsInstance(audit.json_output, dict)
        self.assertIs(audit.json_output.get("within_budget"), True)
        self.assertLessEqual(float(audit.json_output["total_mb"]), 110.0)

    def test_t1_f6r_05_trained_version_and_active_manifest_byte_parity(self) -> None:
        test_ver = "v_e2e_f6r_parity"
        self._register_version_cleanup(test_ver)

        train_res = harness.run_cli(
            [
                "train-scratch",
                "--data",
                "data/processed/v1",
                "--modules",
                "all",
                "--seed",
                "42",
                "--epochs",
                "1",
                "--out-version",
                test_ver,
            ],
            timeout=180,
        )
        self.assertEqual(train_res.returncode, 0, msg=train_res.stderr)

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            act = harness.http_request(
                srv.base_url,
                "POST",
                "/api/weights/activate",
                body={"version": test_ver},
            )
            self.assertEqual(act.status, 200, msg=act.body_bytes.decode("utf-8", errors="replace"))

        manifest = json.loads((harness.REPO_ROOT / "weights" / "active_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["active_version"], test_ver)

        active_bytes = harness.measure_dir_bytes(harness.REPO_ROOT / "weights" / "active")
        audit_active = harness.run_cli(["audit-weights", "--weights-dir", "weights/active"])
        self.assertEqual(audit_active.returncode, 0, msg=audit_active.stderr)
        self.assertIsInstance(audit_active.json_output, dict)
        self.assertIs(audit_active.json_output["within_budget"], True)
        self.assertEqual(int(manifest["total_bytes"]), int(audit_active.json_output["total_bytes"]))
        self.assertLessEqual(int(manifest["total_bytes"]), active_bytes)
        self.assertAlmostEqual(
            float(manifest["total_mb"]),
            float(audit_active.json_output["total_mb"]),
            delta=0.1,
        )


if __name__ == "__main__":
    unittest.main()
