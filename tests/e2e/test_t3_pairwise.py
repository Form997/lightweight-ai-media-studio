"""Tier 3 opaque-box E2E tests (E2E-M5): 16 Cross-Feature Pairwise Interaction Tests across F1-F13.

Derived strictly from ORIGINAL_REQUEST.md, PROJECT.md, TEST_INFRA.md, and tests/e2e/harness.py + rubrics.py.
Zero imports from or inspection of studio/.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any
import unittest
import uuid

from tests.e2e import harness, rubrics


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _find_mutable_ui_field(obj: object) -> tuple[list[object], object] | None:
    skip_keys = {"id", "version", "schema_version", "route", "path", "endpoint", "method", "type", "kind"}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip_keys:
                continue
            if isinstance(v, str) and v.strip():
                return [k], v
            if isinstance(v, bool):
                return [k], v
        for k, v in obj.items():
            found = _find_mutable_ui_field(v)
            if found is not None:
                sub_path, val = found
                return [k, *sub_path], val
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found = _find_mutable_ui_field(item)
            if found is not None:
                sub_path, val = found
                return [idx, *sub_path], val
    return None


def _get_at_path(obj: object, path: list[object]) -> object:
    cur = obj
    for key in path:
        cur = cur[key]  # type: ignore[index]
    return cur


def _set_at_path(obj: object, path: list[object], value: object) -> None:
    cur = obj
    for key in path[:-1]:
        cur = cur[key]  # type: ignore[index]
    cur[path[-1]] = value  # type: ignore[index]


def _collect_files(directory: Path, suffix: str) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob(f"*{suffix}") if p.is_file())


class _PairwiseTestBase(unittest.TestCase):
    """Shared isolated fixture and cleanup helpers for Tier 3 pairwise tests."""

    def _tmpdir(self) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return Path(td.name)

    def _register_project(self, prefix: str) -> tuple[str, Path]:
        pid = _uid(prefix)
        proj_dir = harness.REPO_ROOT / "workspace" / "projects" / pid
        self.addCleanup(shutil.rmtree, proj_dir, True)
        return pid, proj_dir

    def _register_backups_cleanup(self) -> Path:
        backups_dir = harness.REPO_ROOT / "backups"
        before = {p.name for p in backups_dir.iterdir()} if backups_dir.is_dir() else set()

        def _cleanup() -> None:
            if not backups_dir.is_dir():
                return
            for item in backups_dir.iterdir():
                if item.name not in before:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)

        self.addCleanup(_cleanup)
        return backups_dir

    def _register_weights_cleanup(self, created_versions: list[str]) -> None:
        weights_dir = harness.REPO_ROOT / "weights"
        manifest_path = weights_dir / "active_manifest.json"
        orig_active: str | None = None
        if manifest_path.is_file():
            try:
                orig_active = json.loads(manifest_path.read_text(encoding="utf-8")).get("active_version")
            except Exception:
                orig_active = None

        tracked = (
            weights_dir / "active_manifest.json",
            weights_dir / "registry.json",
            weights_dir / "comparison_log.json",
            weights_dir / "CHANGELOG_VN.md",
        )
        snapshots: dict[Path, bytes | None] = {
            p: (p.read_bytes() if p.is_file() else None) for p in tracked
        }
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

                for p, raw in snapshots.items():
                    if raw is None:
                        p.unlink(missing_ok=True)
                    else:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(raw)
                for ver in created_versions:
                    vdir = weights_dir / "versions" / ver
                    if vdir.exists():
                        shutil.rmtree(vdir, ignore_errors=True)
            finally:
                if active_backup_td is not None:
                    active_backup_td.cleanup()

        self.addCleanup(_cleanup)

    def _build_clean_manifest(self, base_dir: Path) -> Path:
        raw_dir = base_dir / "verified_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        img1 = harness.make_synthetic_png(raw_dir / "seed_char.png", 64, 64, pattern="character_a")
        img2 = harness.make_synthetic_png(raw_dir / "seed_far.png", 64, 64, pattern="far")
        wav1 = harness.make_synthetic_wav(raw_dir / "seed_audio.wav", duration_sec=0.5, sample_rate=16000)
        entries = [
            {
                "id": "t3_img_cc0",
                "kind": "dataset_image",
                "modality": "image",
                "canonical_url": "https://upload.wikimedia.org/wikipedia/commons/t3_seed_char.png",
                "license_spdx": "CC0-1.0",
                "per_item_license_rule": "extmetadata_check",
                "attribution_text": "CC0 character seed",
                "retrieved_at_utc": "2026-11-27T10:00:00Z",
                "sha256": harness.sha256_file(img1),
                "local_cache_path": str(img1),
                "usage_scope": "train_data",
            },
            {
                "id": "t3_img_ccby",
                "kind": "dataset_image",
                "modality": "image",
                "canonical_url": "https://kenney.nl/assets/t3-seed-far",
                "license_spdx": "CC-BY-4.0",
                "per_item_license_rule": "uniform_pack",
                "attribution_text": "Kenney CC-BY-4.0 scenery seed",
                "retrieved_at_utc": "2026-11-27T10:01:00Z",
                "sha256": harness.sha256_file(img2),
                "local_cache_path": str(img2),
                "usage_scope": "train_data",
            },
            {
                "id": "t3_aud_cc0",
                "kind": "dataset_audio",
                "modality": "audio",
                "canonical_url": "https://cdn.freesound.org/previews/t3_seed_audio.wav",
                "license_spdx": "CC0-1.0",
                "per_item_license_rule": "api_filter_param",
                "attribution_text": "Freesound CC0 audio seed",
                "retrieved_at_utc": "2026-11-27T10:02:00Z",
                "sha256": harness.sha256_file(wav1),
                "local_cache_path": str(wav1),
                "usage_scope": "train_data",
            },
        ]
        mpath = base_dir / "manifest.json"
        mpath.write_text(json.dumps({"schema_version": "1.0", "entries": entries}, indent=2), encoding="utf-8")
        return mpath


class TestTier3Pairwise(_PairwiseTestBase):
    """16 cross-feature pairwise tests (T3-01 through T3-16)."""

    def test_t3_01_f2_x_f4_verified_manifest_to_deterministic_prepare_data_and_block(self) -> None:
        """T3-01 (F2 x F4): Verified source -> prepare-data determinism; tampered manifest blocked."""
        tmp = self._tmpdir()
        clean_manifest = self._build_clean_manifest(tmp / "clean")

        v_res = harness.run_cli(["verify-sources", "--manifest", str(clean_manifest), "--offline"])
        self.assertEqual(
            v_res.returncode,
            0,
            msg=f"verify-sources failed (rc={v_res.returncode}):\nSTDOUT:\n{v_res.stdout}\nSTDERR:\n{v_res.stderr}",
        )

        out1 = tmp / "proc_1"
        out2 = tmp / "proc_2"
        p1 = harness.run_cli(["prepare-data", "--manifest", str(clean_manifest), "--out", str(out1)])
        self.assertEqual(p1.returncode, 0, msg=f"prepare-data #1 failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}")
        p2 = harness.run_cli(["prepare-data", "--manifest", str(clean_manifest), "--out", str(out2)])
        self.assertEqual(p2.returncode, 0, msg=f"prepare-data #2 failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}")

        fp1 = out1 / "dataset_fingerprint.json"
        fp2 = out2 / "dataset_fingerprint.json"
        self.assertTrue(fp1.is_file() and fp2.is_file())
        fp1_data = json.loads(fp1.read_text(encoding="utf-8"))
        fp2_data = json.loads(fp2.read_text(encoding="utf-8"))
        for volatile_key in ("created_at", "created_at_utc", "timestamp", "generated_at_utc", "out_dir"):
            fp1_data.pop(volatile_key, None)
            fp2_data.pop(volatile_key, None)
        self.assertEqual(fp1_data, fp2_data)

        # Tamper manifest with disallowed license + placeholder URL -> prepare-data must block
        bad_data = json.loads(clean_manifest.read_text(encoding="utf-8"))
        bad_data["entries"][0]["license_spdx"] = "CC-BY-NC-4.0"
        bad_data["entries"][0]["canonical_url"] = "https://example.com/blocked.png"
        bad_manifest = tmp / "bad_manifest.json"
        bad_manifest.write_text(json.dumps(bad_data, indent=2), encoding="utf-8")

        bad_out = tmp / "proc_blocked"
        p_bad = harness.run_cli(["prepare-data", "--manifest", str(bad_manifest), "--out", str(bad_out)])
        self.assertNotEqual(p_bad.returncode, 0, msg="Tampered manifest must be blocked before prepare-data succeeds")
        self.assertFalse((bad_out / "dataset_fingerprint.json").exists())

    def test_t3_02_f4_x_f6_prepared_dataset_to_scratch_retrain_and_logs(self) -> None:
        """T3-02 (F4 x F6): Prepared dataset -> train-scratch creates version, registry & comparison_log."""
        tmp = self._tmpdir()
        ver = _uid("v_t3_02")
        self._register_weights_cleanup([ver])

        data_dir = tmp / "processed_t3"
        prep = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(data_dir)])
        self.assertEqual(prep.returncode, 0, msg=prep.stderr)
        fp_path = data_dir / "dataset_fingerprint.json"
        self.assertTrue(fp_path.is_file())

        train = harness.run_cli(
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
        self.assertEqual(train.returncode, 0, msg=f"STDOUT:\n{train.stdout}\nSTDERR:\n{train.stderr}")
        self.assertTrue((harness.REPO_ROOT / "weights" / "versions" / ver).is_dir())

        reg = json.loads((harness.REPO_ROOT / "weights" / "registry.json").read_text(encoding="utf-8"))
        reg_str = json.dumps(reg)
        self.assertIn(ver, reg_str)
        self.assertIn("scratch", reg_str.lower())

        comp = json.loads((harness.REPO_ROOT / "weights" / "comparison_log.json").read_text(encoding="utf-8"))
        self.assertIn(ver, json.dumps(comp))

    def test_t3_03_f5_x_f6_train_scratch_to_audit_weights_and_active_manifest_parity(self) -> None:
        """T3-03 (F5 x F6): train-scratch -> audit-weights <= 110 MB & active_manifest SHA-256 parity."""
        ver = _uid("v_t3_03")
        self._register_weights_cleanup([ver])

        train = harness.run_cli(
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
                ver,
            ],
            timeout=180,
        )
        self.assertEqual(train.returncode, 0, msg=train.stderr)

        ver_dir = harness.REPO_ROOT / "weights" / "versions" / ver
        audit_ver = harness.run_cli(["audit-weights", "--weights-dir", str(ver_dir)])
        self.assertEqual(audit_ver.returncode, 0, msg=audit_ver.stderr)
        self.assertIsInstance(audit_ver.json_output, dict)
        self.assertIs(audit_ver.json_output.get("within_budget"), True)
        self.assertLessEqual(float(audit_ver.json_output["total_mb"]), 110.0)

        with harness.StudioServerContext() as srv:
            act = harness.http_request(srv.base_url, "POST", "/api/weights/activate", body={"version": ver})
            self.assertEqual(act.status, 200, msg=act.body_bytes.decode("utf-8", "replace"))

        active_manifest = json.loads((harness.REPO_ROOT / "weights" / "active_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(active_manifest["active_version"], ver)
        audit_active = harness.run_cli(["audit-weights", "--weights-dir", "weights/active"])
        self.assertEqual(audit_active.returncode, 0, msg=audit_active.stderr)
        self.assertEqual(int(active_manifest["total_bytes"]), int(audit_active.json_output["total_bytes"]))

        active_dir = harness.REPO_ROOT / "weights" / "active"
        for rel_name, expected_sha in active_manifest["sha256_map"].items():
            cand = active_dir / Path(rel_name).name
            if not cand.is_file():
                cand = harness.REPO_ROOT / rel_name
            self.assertTrue(cand.is_file(), f"Missing active weight file {cand}")
            self.assertEqual(harness.sha256_file(cand), expected_sha)

    def test_t3_04_f6_x_f11_version_switch_backup_and_restore_recovers_active_version(self) -> None:
        """T3-04 (F6 x F11): Train v1+v2 -> activate v2 -> backup -> switch to v1 -> restore recovers v2."""
        ver1 = _uid("v_t3_04a")
        ver2 = _uid("v_t3_04b")
        self._register_weights_cleanup([ver1, ver2])
        backups_dir = self._register_backups_cleanup()

        for ver, seed in ((ver1, "41"), (ver2, "42")):
            res = harness.run_cli(
                [
                    "train-scratch",
                    "--data",
                    "data/processed/v1",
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
            self.assertEqual(res.returncode, 0, msg=res.stderr)

        with harness.StudioServerContext() as srv:
            r2 = harness.http_request(srv.base_url, "POST", "/api/weights/activate", body={"version": ver2})
            self.assertEqual(r2.status, 200)

        bak_zip = backups_dir / f"t3_04_{ver2}.zip"
        bak = harness.run_cli(["backup", "--out", str(bak_zip)])
        self.assertEqual(bak.returncode, 0, msg=bak.stderr)

        with harness.StudioServerContext() as srv:
            r1 = harness.http_request(srv.base_url, "POST", "/api/weights/activate", body={"version": ver1})
            self.assertEqual(r1.status, 200)
            h1 = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(h1.json_data["active_version"], ver1)

        rest = harness.run_cli(["restore", "--archive", str(bak_zip)])
        self.assertEqual(rest.returncode, 0, msg=rest.stderr)

        active_manifest = json.loads((harness.REPO_ROOT / "weights" / "active_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(active_manifest["active_version"], ver2)
        self.assertTrue(any(p.name.startswith("auto_pre_restore_") for p in backups_dir.iterdir()))

    def test_t3_05_f7_x_f8_generated_character_ref_drives_video_z_id_consistency(self) -> None:
        """T3-05 (F7 x F8): run-image generated character refs -> run-video preserves z_id consistency."""
        tmp = self._tmpdir()
        seed_a = harness.make_synthetic_png(tmp / "seed_a.png", 64, 64, pattern="character_a")
        seed_b = harness.make_synthetic_png(tmp / "seed_b.png", 64, 64, pattern="character_b")
        img_out_a = tmp / "gen_char_a"
        img_out_b = tmp / "gen_char_b"

        ra = harness.run_cli(
            [
                "run-image",
                "--mode",
                "generate",
                "--prompt",
                "crimson traveler portrait",
                "--character-ref",
                str(seed_a),
                "--scenery",
                "near",
                "--count",
                "1",
                "--out",
                str(img_out_a),
            ]
        )
        self.assertEqual(ra.returncode, 0, msg=ra.stderr)
        rb = harness.run_cli(
            [
                "run-image",
                "--mode",
                "generate",
                "--prompt",
                "emerald traveler portrait",
                "--character-ref",
                str(seed_b),
                "--scenery",
                "near",
                "--count",
                "1",
                "--out",
                str(img_out_b),
            ]
        )
        self.assertEqual(rb.returncode, 0, msg=rb.stderr)

        char_ref_a = _collect_files(img_out_a, ".png")[0]
        char_ref_b = _collect_files(img_out_b, ".png")[0]

        pid_a, proj_a = self._register_project("t3_05a")
        pid_b, proj_b = self._register_project("t3_05b")
        va = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "traveler walking",
                "--character-ref",
                str(char_ref_a),
                "--scenery",
                "near",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid_a,
                "--out",
                str(tmp / "vid_a"),
            ]
        )
        self.assertEqual(va.returncode, 0, msg=va.stderr)
        vb = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "traveler walking",
                "--character-ref",
                str(char_ref_b),
                "--scenery",
                "near",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid_b,
                "--out",
                str(tmp / "vid_b"),
            ]
        )
        self.assertEqual(vb.returncode, 0, msg=vb.stderr)

        tl_a = json.loads((proj_a / "timeline.json").read_text(encoding="utf-8"))
        tl_b = json.loads((proj_b / "timeline.json").read_text(encoding="utf-8"))
        self.assertNotEqual(tl_a.get("character_id_seed"), tl_b.get("character_id_seed"))

        frames_a = [proj_a / "frames" / f["filename"] for f in tl_a["frames"]]
        frames_b = [proj_b / "frames" / f["filename"] for f in tl_b["frames"]]
        rubric = rubrics.evaluate_character_consistency(frames_a, diff_char_frames=frames_b)
        self.assertTrue(rubric["passed"], msg=f"Character consistency failed: {rubric}")

    def test_t3_06_f8_x_f10_near_far_scenery_across_social_presets(self) -> None:
        """T3-06 (F8 x F10): near/far scenery across vertical_9_16 & youtube_16_9 preserves ratio & rubric."""
        tmp = self._tmpdir()
        char_ref = harness.make_synthetic_png(tmp / "char.png", 64, 64, pattern="character_a")
        pid_n, proj_n = self._register_project("t3_06n")
        pid_f, proj_f = self._register_project("t3_06f")

        rn = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "close-up street portrait",
                "--character-ref",
                str(char_ref),
                "--scenery",
                "near",
                "--preset",
                "vertical_9_16",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid_n,
                "--out",
                str(tmp / "out_9_16"),
            ]
        )
        self.assertEqual(rn.returncode, 0, msg=rn.stderr)

        rf = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "distant mountain valley",
                "--character-ref",
                str(char_ref),
                "--scenery",
                "far",
                "--preset",
                "youtube_16_9",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid_f,
                "--out",
                str(tmp / "out_16_9"),
            ]
        )
        self.assertEqual(rf.returncode, 0, msg=rf.stderr)

        tl_n = json.loads((proj_n / "timeline.json").read_text(encoding="utf-8"))
        tl_f = json.loads((proj_f / "timeline.json").read_text(encoding="utf-8"))
        frames_n = [proj_n / "frames" / f["filename"] for f in tl_n["frames"]]
        frames_f = [proj_f / "frames" / f["filename"] for f in tl_f["frames"]]

        for fp in frames_n:
            info = harness.validate_png_file(fp)
            self.assertAlmostEqual(info["width"] / float(info["height"]), 9.0 / 16.0, delta=0.03)
        for fp in frames_f:
            info = harness.validate_png_file(fp)
            self.assertAlmostEqual(info["width"] / float(info["height"]), 16.0 / 9.0, delta=0.03)

        scenery_res = rubrics.evaluate_scenery_mode(frames_n, frames_f)
        self.assertTrue(scenery_res["passed"], msg=f"Scenery rubric failed: {scenery_res}")

    def test_t3_07_f9_x_f10_dual_mode_music_with_audio_master_lufs(self) -> None:
        """T3-07 (F9 x F10): run-music generate & input with --preset audio_master hits -14 LUFS window."""
        tmp = self._tmpdir()
        quiet_in = harness.make_synthetic_wav(tmp / "quiet.wav", duration_sec=1.5, sample_rate=16000, amplitude=0.04)

        for mode, extra, out_sub in (
            ("generate", [], "gen_master"),
            ("input", ["--input-paths", str(quiet_in)], "in_master"),
        ):
            out_dir = tmp / out_sub
            res = harness.run_cli(
                [
                    "run-music",
                    "--mode",
                    mode,
                    *extra,
                    "--prompt",
                    "warm ambient groove",
                    "--bpm",
                    "100",
                    "--duration-sec",
                    "1.5",
                    "--preset",
                    "audio_master",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(res.returncode, 0, msg=f"{mode} failed: {res.stderr}")
            wavs = _collect_files(out_dir, ".wav")
            self.assertGreaterEqual(len(wavs), 1)
            info = harness.validate_wav_file(wavs[0], min_duration_sec=1.0)
            self.assertTrue(info["valid"] and info["non_silent"] and not info["clipped"], msg=info)
            self.assertGreaterEqual(info["approx_lufs"], -18.5, msg=info)
            self.assertLessEqual(info["approx_lufs"], -9.5, msg=info)

    def test_t3_08_f8_x_f11_video_project_to_edit_frames_and_render(self) -> None:
        """T3-08 (F8 x F11): run-video -> edit-frames duplicate/replace/reorder -> render updates timeline."""
        tmp = self._tmpdir()
        pid, proj_dir = self._register_project("t3_08")
        rv = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "storybook animation",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "vid_init"),
            ]
        )
        self.assertEqual(rv.returncode, 0, msg=rv.stderr)
        tl0 = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
        idx0 = tl0["frames"][0]["index"]

        self.assertEqual(
            harness.run_cli(["edit-frames", "--project", pid, "--action", "duplicate", "--index", str(idx0)]).returncode,
            0,
        )
        tl_dup = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tl_dup["frames"]), 4)

        rep_src = harness.make_synthetic_png(
            tmp / "rep.png", width=int(tl_dup["width"]), height=int(tl_dup["height"]), pattern="custom"
        )
        rep_idx = tl_dup["frames"][0]["index"]
        self.assertEqual(
            harness.run_cli(
                ["edit-frames", "--project", pid, "--action", "replace", "--index", str(rep_idx), "--src", str(rep_src)]
            ).returncode,
            0,
        )
        tl_rep = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
        rev_order = ",".join(str(f["index"]) for f in reversed(tl_rep["frames"]))
        self.assertEqual(
            harness.run_cli(["edit-frames", "--project", pid, "--action", "reorder", "--order", rev_order]).returncode,
            0,
        )
        rend = harness.run_cli(["edit-frames", "--project", pid, "--action", "render"])
        self.assertEqual(rend.returncode, 0, msg=rend.stderr)
        tl_end = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tl_end["frames"]), 4)
        for entry in tl_end["frames"]:
            fpath = proj_dir / "frames" / entry["filename"]
            self.assertTrue(fpath.is_file())
            if entry.get("sha256"):
                self.assertEqual(harness.sha256_file(fpath), entry["sha256"])

    def test_t3_09_f11_x_f12_cli_and_http_frame_edits_bidirectional_sync(self) -> None:
        """T3-09 (F11 x F12): CLI edit-frames visible via HTTP GET; HTTP edit visible via CLI list."""
        tmp = self._tmpdir()
        pid, proj_dir = self._register_project("t3_09")
        rv = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "sync check scene",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "vid_sync"),
            ]
        )
        self.assertEqual(rv.returncode, 0, msg=rv.stderr)
        tl0 = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
        idx0 = tl0["frames"][0]["index"]

        # CLI duplicate -> HTTP GET observes 4 frames
        self.assertEqual(
            harness.run_cli(["edit-frames", "--project", pid, "--action", "duplicate", "--index", str(idx0)]).returncode,
            0,
        )
        with harness.StudioServerContext() as srv:
            g1 = harness.http_request(srv.base_url, "GET", f"/api/projects/{pid}/frames")
            self.assertEqual(g1.status, 200)
            frames_http = g1.json_data["frames"]
            self.assertEqual(len(frames_http), 4)

            # HTTP delete -> CLI list observes 3 frames
            del_idx = frames_http[-1]["index"]
            p_del = harness.http_request(
                srv.base_url, "POST", f"/api/projects/{pid}/frames/edit", body={"action": "delete", "index": del_idx}
            )
            self.assertEqual(p_del.status, 200)

        cli_list = harness.run_cli(["edit-frames", "--project", pid, "--action", "list"])
        self.assertEqual(cli_list.returncode, 0)
        self.assertEqual(len(json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))["frames"]), 3)

    def test_t3_10_f1_x_f12_offline_server_under_poisoned_proxy_and_verify_offline(self) -> None:
        """T3-10 (F1 x F12): StudioServerContext under OFFLINE_MODE=1 + poisoned proxy passes verify-offline."""
        poisoned = {
            "OFFLINE_MODE": "1",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        }
        v_res = harness.run_cli(["verify-offline"], env_overrides=poisoned, timeout=60)
        self.assertEqual(v_res.returncode, 0, msg=v_res.stderr)

        with harness.StudioServerContext(env_overrides=poisoned) as srv:
            root = harness.http_request(srv.base_url, "GET", "/")
            self.assertEqual(root.status, 200)
            harness.assert_no_external_urls(root.body_bytes.decode("utf-8"))
            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)
            self.assertEqual(health.json_data.get("status"), "ok")
            self.assertIs(health.json_data.get("offline_mode"), True)

    def test_t3_11_f12_x_f11_ui_config_edit_backup_overwrite_and_restore(self) -> None:
        """T3-11 (F12 x F11): Edit ui_layout.json via HTTP -> backup -> overwrite -> restore recovers edit."""
        backups_dir = self._register_backups_cleanup()
        with harness.StudioServerContext() as srv:
            orig_res = harness.http_request(srv.base_url, "GET", "/api/ui/config")
            self.assertEqual(orig_res.status, 200)
            orig_cfg = copy.deepcopy(orig_res.json_data)

            found = _find_mutable_ui_field(orig_cfg)
            self.assertIsNotNone(found)
            fpath, orig_val = found  # type: ignore[misc]
            custom_val = (not orig_val) if isinstance(orig_val, bool) else f"{orig_val} [T3-11]"
            custom_cfg = copy.deepcopy(orig_cfg)
            _set_at_path(custom_cfg, fpath, custom_val)

            try:
                p1 = harness.http_request(srv.base_url, "POST", "/api/ui/config", body=custom_cfg)
                self.assertEqual(p1.status, 200)

                bak_zip = backups_dir / f"t3_11_{_uid('ui')}.zip"
                bak = harness.http_request(srv.base_url, "POST", "/api/ops/backup", body={"out": str(bak_zip)})
                self.assertEqual(bak.status, 200)

                # Overwrite back to original config
                p2 = harness.http_request(srv.base_url, "POST", "/api/ui/config", body=orig_cfg)
                self.assertEqual(p2.status, 200)
                self.assertEqual(
                    _get_at_path(harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data, fpath),
                    orig_val,
                )

                # Restore from backup -> recovers custom_val
                rest = harness.http_request(srv.base_url, "POST", "/api/ops/restore", body={"archive": str(bak_zip)})
                self.assertEqual(rest.status, 200)
                recovered = harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data
                self.assertEqual(_get_at_path(recovered, fpath), custom_val)
            finally:
                harness.http_request(srv.base_url, "POST", "/api/ui/config", body=orig_cfg)

    def test_t3_12_f2_x_f12_http_sources_verify_matches_cli_blocklist_rules(self) -> None:
        """T3-12 (F2 x F12): HTTP /api/sources & /api/sources/verify enforce same rules as CLI verify-sources."""
        tmp = self._tmpdir()
        clean_manifest = self._build_clean_manifest(tmp / "clean")
        bad_data = json.loads(clean_manifest.read_text(encoding="utf-8"))
        bad_data["entries"][0]["canonical_url"] = "https://github.com/MTG/mtg-jamendo-dataset"
        bad_data["entries"][0]["id"] = "mtg_jamendo_trap"
        bad_manifest = tmp / "trap_manifest.json"
        bad_manifest.write_text(json.dumps(bad_data, indent=2), encoding="utf-8")

        cli_ok = harness.run_cli(["verify-sources", "--manifest", str(clean_manifest), "--offline"])
        cli_bad = harness.run_cli(["verify-sources", "--manifest", str(bad_manifest), "--offline"])
        self.assertEqual(cli_ok.returncode, 0)
        self.assertNotEqual(cli_bad.returncode, 0)

        with harness.StudioServerContext() as srv:
            g_src = harness.http_request(srv.base_url, "GET", "/api/sources")
            self.assertEqual(g_src.status, 200)
            self.assertIsNotNone(g_src.json_data)

            p_ok = harness.http_request(
                srv.base_url, "POST", "/api/sources/verify", body={"manifest_path": str(clean_manifest)}
            )
            self.assertEqual(p_ok.status, 200)

            p_bad = harness.http_request(
                srv.base_url, "POST", "/api/sources/verify", body={"manifest_path": str(bad_manifest)}
            )
            bad_rejected = p_bad.status >= 400 or (
                isinstance(p_bad.json_data, dict)
                and (
                    p_bad.json_data.get("valid") is False
                    or p_bad.json_data.get("passed") is False
                    or p_bad.json_data.get("ok") is False
                )
            )
            self.assertTrue(bad_rejected, msg=f"HTTP verify did not reject trap manifest: {p_bad}")

    def test_t3_13_f3_x_f1_check_originality_offline_and_governance_docs(self) -> None:
        """T3-13 (F3 x F1): check-originality passes under OFFLINE_MODE=1 alongside verify-offline."""
        poisoned = {
            "OFFLINE_MODE": "1",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
        }
        orig_res = harness.run_cli(["check-originality", "--src", "studio/"], env_overrides=poisoned, timeout=60)
        self.assertEqual(orig_res.returncode, 0, msg=f"check-originality failed: {orig_res.stderr}\n{orig_res.stdout}")
        off_res = harness.run_cli(["verify-offline"], env_overrides=poisoned, timeout=60)
        self.assertEqual(off_res.returncode, 0, msg=off_res.stderr)
        self.assertTrue((harness.REPO_ROOT / "ATTRIBUTION.md").is_file())
        self.assertTrue((harness.REPO_ROOT / "PROVENANCE.md").is_file())

    def test_t3_14_f7_x_f11_generated_image_replaces_timeline_frame(self) -> None:
        """T3-14 (F7 x F11): run-image generated PNG -> edit-frames replace updates project frame & SHA-256."""
        tmp = self._tmpdir()
        img_dir = tmp / "gen_img"
        ri = harness.run_cli(
            [
                "run-image",
                "--mode",
                "generate",
                "--prompt",
                "vibrant lantern festival",
                "--count",
                "1",
                "--out",
                str(img_dir),
            ]
        )
        self.assertEqual(ri.returncode, 0, msg=ri.stderr)
        gen_png = _collect_files(img_dir, ".png")[0]
        self.assertTrue(harness.validate_png_file(gen_png)["valid"])

        pid, proj_dir = self._register_project("t3_14")
        rv = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "night street scene",
                "--frames",
                "2",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "vid_out"),
            ]
        )
        self.assertEqual(rv.returncode, 0, msg=rv.stderr)
        tl0 = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
        idx0 = tl0["frames"][0]["index"]
        old_hash = harness.sha256_file(proj_dir / "frames" / tl0["frames"][0]["filename"])

        rep = harness.run_cli(
            [
                "edit-frames",
                "--project",
                pid,
                "--action",
                "replace",
                "--index",
                str(idx0),
                "--src",
                str(gen_png),
            ]
        )
        self.assertEqual(rep.returncode, 0, msg=rep.stderr)
        tl1 = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
        new_frame_path = proj_dir / "frames" / tl1["frames"][0]["filename"]
        self.assertTrue(harness.validate_png_file(new_frame_path)["valid"])
        new_hash = harness.sha256_file(new_frame_path)
        self.assertNotEqual(new_hash, old_hash)
        if tl1["frames"][0].get("sha256"):
            self.assertEqual(tl1["frames"][0]["sha256"], new_hash)

    def test_t3_15_f13_x_f1_documented_cli_commands_and_scripts_resolve_offline(self) -> None:
        """T3-15 (F13 x F1): CLI subcommands & scripts referenced in docs_vi/ & README.md resolve offline."""
        docs_dir = harness.REPO_ROOT / "docs_vi"
        readme = harness.REPO_ROOT / "README.md"
        report = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertTrue(report["passed"], msg=f"Docs rubric failed: {report}")

        combined = readme.read_text(encoding="utf-8") + "\n" + "\n".join(
            p.read_text(encoding="utf-8") for p in sorted(docs_dir.glob("*.md"))
        )
        referenced_cmds = sorted(set(re.findall(r"studio\.cli\s+([a-z][a-z0-9-]+)", combined)))
        self.assertTrue(referenced_cmds, "Expected documented studio.cli subcommands in docs_vi/README")
        for subcmd in referenced_cmds:
            h_res = harness.run_cli([subcmd, "--help"], timeout=30)
            self.assertEqual(h_res.returncode, 0, msg=f"Documented subcommand `{subcmd} --help` failed: {h_res.stderr}")

        for script_rel in set(re.findall(r"scripts/([A-Za-z0-9_.-]+\.ps1)", combined)):
            self.assertTrue(
                (harness.REPO_ROOT / "scripts" / script_rel).is_file(),
                msg=f"Documented script scripts/{script_rel} missing",
            )

    def test_t3_16_f5_x_f7_f8_f9_weight_activation_supports_multimodal_inference_within_ram(self) -> None:
        """T3-16 (F5 x F7/F8/F9): Activate newly trained weights -> run image, video & music within RAM bounds."""
        ver = _uid("v_t3_16")
        self._register_weights_cleanup([ver])
        tmp = self._tmpdir()
        pid, _ = self._register_project("t3_16")

        train = harness.run_cli(
            [
                "train-scratch",
                "--data",
                "data/processed/v1",
                "--modules",
                "all",
                "--seed",
                "77",
                "--epochs",
                "1",
                "--out-version",
                ver,
            ],
            timeout=180,
        )
        self.assertEqual(train.returncode, 0, msg=train.stderr)

        with harness.StudioServerContext() as srv:
            act = harness.http_request(srv.base_url, "POST", "/api/weights/activate", body={"version": ver})
            self.assertEqual(act.status, 200, msg=act.body_bytes.decode("utf-8", "replace"))
            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.json_data["active_version"], ver)

        ri = harness.run_cli(
            ["run-image", "--mode", "generate", "--prompt", "sunrise hill", "--count", "1", "--out", str(tmp / "img")]
        )
        self.assertEqual(ri.returncode, 0, msg=ri.stderr)
        if ri.peak_rss_mb is not None:
            self.assertLess(ri.peak_rss_mb, 1200.0)

        rv = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "river walk",
                "--frames",
                "2",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "vid"),
            ]
        )
        self.assertEqual(rv.returncode, 0, msg=rv.stderr)
        if rv.peak_rss_mb is not None:
            self.assertLess(rv.peak_rss_mb, 1200.0)

        rm = harness.run_cli(
            [
                "run-music",
                "--mode",
                "generate",
                "--prompt",
                "soft chimes",
                "--bpm",
                "90",
                "--duration-sec",
                "1.0",
                "--out",
                str(tmp / "mus"),
            ]
        )
        self.assertEqual(rm.returncode, 0, msg=rm.stderr)
        if rm.peak_rss_mb is not None:
            self.assertLess(rm.peak_rss_mb, 1200.0)


if __name__ == "__main__":
    unittest.main()
