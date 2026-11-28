"""Tier 4 opaque-box E2E tests (E2E-M5): 8 Real-World Application Scenarios (T4-S1 through T4-S8).

Derived strictly from ORIGINAL_REQUEST.md, PROJECT.md, TEST_INFRA.md, and tests/e2e/harness.py + rubrics.py.
Zero imports from or inspection of studio/.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import socket
import tempfile
from typing import Any
import unittest
import uuid
import zipfile

from tests.e2e import harness, rubrics


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _collect_files(directory: Path, suffix: str) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob(f"*{suffix}") if p.is_file())


def _extract_local_asset_refs(html: str) -> list[str]:
    pattern = re.compile(r"""<(?:script[^>]+src|link[^>]+href)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
    refs: list[str] = []
    seen: set[str] = set()
    for raw in pattern.findall(html):
        clean = raw.split("?", 1)[0].split("#", 1)[0].strip()
        if not clean or clean.startswith(("data:", "http://", "https://", "//")):
            continue
        norm = "/" + clean.lstrip("./").lstrip("/")
        if norm not in seen:
            seen.add(norm)
            refs.append(norm)
    return refs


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


def _write_sized_dummy_file(path: Path, size_bytes: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        if size_bytes > 0:
            fh.seek(size_bytes - 1)
            fh.write(b"\x00")
    return path


class _ScenarioTestBase(unittest.TestCase):
    """Shared isolated fixture and cleanup helpers for Tier 4 scenarios."""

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

    def _assert_clean_cli_rejection(
        self,
        res: harness.CLIResult,
        subcommand: str,
        context: str,
    ) -> None:
        """Ensure CLI rejected invalid input cleanly (no traceback, invalid choice, or argparse flag error)."""
        self.assertNotEqual(
            res.returncode,
            0,
            msg=f"Expected non-zero exit for {context}, got 0.\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        combined_lower = f"{res.stdout}\n{res.stderr}".lower()
        self.assertNotIn(
            "traceback (most recent call last):",
            combined_lower,
            msg=f"Unhandled Python traceback during {context}:\n{res.stderr}",
        )
        self.assertNotIn(
            f"invalid choice: '{subcommand.lower()}'",
            combined_lower,
            msg=f"Subcommand '{subcommand}' unimplemented/rejected by argparse ({context}):\n{res.stderr}",
        )
        self.assertNotIn(
            "unrecognized arguments",
            combined_lower,
            msg=f"Rejected due to unknown CLI flag instead of domain rule ({context}):\n{res.stderr}",
        )


class TestTier4RealWorldScenarios(_ScenarioTestBase):
    """8 real-world end-to-end application scenarios (T4-S1 through T4-S8)."""

    def test_t4_s1_clean_room_and_legal_audit_journey(self) -> None:
        """T4-S1: verify-sources + check-originality + ATTRIBUTION/PROVENANCE + deterministic prepare-data."""
        attr_path = harness.REPO_ROOT / "ATTRIBUTION.md"
        prov_path = harness.REPO_ROOT / "PROVENANCE.md"
        self.assertTrue(attr_path.is_file() and attr_path.stat().st_size > 100)
        self.assertTrue(prov_path.is_file() and prov_path.stat().st_size > 100)
        attr_text = attr_path.read_text(encoding="utf-8")
        self.assertIn("https://", attr_text)

        manifest_path = harness.REPO_ROOT / "sources" / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest_raw if isinstance(manifest_raw, list) else manifest_raw.get("entries", [])
        self.assertGreater(len(entries), 0)
        for entry in entries:
            url = str(entry.get("canonical_url", "")).lower()
            self.assertTrue(url.startswith("https://"), msg=f"Non-canonical URL in manifest: {url}")
            for marker in ("example.com", "placeholder", "todo", "fake"):
                self.assertNotIn(marker, url)
            local_cache = entry.get("local_cache_path")
            if local_cache:
                lp = Path(local_cache)
                if not lp.is_absolute():
                    lp = harness.REPO_ROOT / lp
                self.assertTrue(lp.exists(), msg=f"Missing local cache path: {lp}")

        v_src = harness.run_cli(["verify-sources", "--manifest", "sources/manifest.json", "--offline"])
        self.assertEqual(v_src.returncode, 0, msg=f"verify-sources failed: {v_src.stderr}\n{v_src.stdout}")

        orig_res = harness.run_cli(["check-originality", "--src", "studio/"], timeout=60)
        self.assertEqual(orig_res.returncode, 0, msg=f"check-originality failed: {orig_res.stderr}\n{orig_res.stdout}")

        tmp = self._tmpdir()
        out1 = tmp / "prep_a"
        out2 = tmp / "prep_b"
        p1 = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(out1)])
        p2 = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(out2)])
        self.assertEqual(p1.returncode, 0, msg=p1.stderr)
        self.assertEqual(p2.returncode, 0, msg=p2.stderr)

        fp1 = out1 / "dataset_fingerprint.json"
        fp2 = out2 / "dataset_fingerprint.json"
        self.assertTrue(fp1.is_file() and fp2.is_file())
        fp1_data = json.loads(fp1.read_text(encoding="utf-8"))
        fp2_data = json.loads(fp2.read_text(encoding="utf-8"))
        for volatile_key in ("created_at", "created_at_utc", "timestamp", "generated_at_utc", "out_dir"):
            fp1_data.pop(volatile_key, None)
            fp2_data.pop(volatile_key, None)
        self.assertEqual(fp1_data, fp2_data)

    def test_t4_s2_full_scratch_retraining_and_version_promotion(self) -> None:
        """T4-S2: prepare-data -> train-scratch -> audit-weights -> logs/CHANGELOG -> activate -> /api/health."""
        tmp = self._tmpdir()
        ver = _uid("v_t4_s2")
        self._register_weights_cleanup([ver])

        prep_dir = tmp / "processed_s2"
        prep = harness.run_cli(["prepare-data", "--manifest", "sources/manifest.json", "--out", str(prep_dir)])
        self.assertEqual(prep.returncode, 0, msg=prep.stderr)

        train = harness.run_cli(
            [
                "train-scratch",
                "--data",
                str(prep_dir),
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
        self.assertEqual(train.returncode, 0, msg=f"train-scratch failed: {train.stderr}\n{train.stdout}")

        ver_dir = harness.REPO_ROOT / "weights" / "versions" / ver
        audit = harness.run_cli(["audit-weights", "--weights-dir", str(ver_dir)])
        self.assertEqual(audit.returncode, 0, msg=audit.stderr)
        self.assertIs(audit.json_output.get("within_budget"), True)
        self.assertLessEqual(float(audit.json_output["total_mb"]), 110.0)

        registry = json.loads((harness.REPO_ROOT / "weights" / "registry.json").read_text(encoding="utf-8"))
        self.assertIn(ver, json.dumps(registry))
        self.assertIn("scratch", json.dumps(registry).lower())

        comp_log = json.loads((harness.REPO_ROOT / "weights" / "comparison_log.json").read_text(encoding="utf-8"))
        self.assertIn(ver, json.dumps(comp_log))

        changelog = (harness.REPO_ROOT / "weights" / "CHANGELOG_VN.md").read_text(encoding="utf-8")
        self.assertIn(ver, changelog)

        with harness.StudioServerContext() as srv:
            act = harness.http_request(srv.base_url, "POST", "/api/weights/activate", body={"version": ver})
            self.assertEqual(act.status, 200, msg=act.body_bytes.decode("utf-8", "replace"))

            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)
            self.assertEqual(health.json_data.get("active_version"), ver)
            self.assertLessEqual(float(health.json_data.get("total_weight_mb", 999.0)), 110.0)

        off = harness.run_cli(["verify-offline"], timeout=60)
        self.assertEqual(off.returncode, 0, msg=off.stderr)

    def test_t4_s3_dual_mode_content_creator_pipeline_generate_and_input(self) -> None:
        """T4-S3: Generate char -> 9:16 near & 16:9 far videos w/ same z_id -> audio_master -> input restyle/remaster."""
        tmp = self._tmpdir()
        seed_char = harness.make_synthetic_png(tmp / "seed_char.png", 64, 64, pattern="character_a")
        char_out = tmp / "char_gen"

        r_img = harness.run_cli(
            [
                "run-image",
                "--mode",
                "generate",
                "--prompt",
                "heroine in traditional coat",
                "--character-ref",
                str(seed_char),
                "--scenery",
                "near",
                "--count",
                "1",
                "--out",
                str(char_out),
            ]
        )
        self.assertEqual(r_img.returncode, 0, msg=r_img.stderr)
        char_ref = _collect_files(char_out, ".png")[0]
        self.assertTrue(harness.validate_png_file(char_ref)["valid"])

        pid_tt, proj_tt = self._register_project("t4_s3_tt")
        pid_yt, proj_yt = self._register_project("t4_s3_yt")

        r_tt = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "close-up street market walk",
                "--character-ref",
                str(char_ref),
                "--scenery",
                "near",
                "--preset",
                "vertical_9_16",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid_tt,
                "--out",
                str(tmp / "out_tiktok"),
            ]
        )
        self.assertEqual(r_tt.returncode, 0, msg=r_tt.stderr)

        r_yt = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "wide distant highland horizon",
                "--character-ref",
                str(char_ref),
                "--scenery",
                "far",
                "--preset",
                "youtube_16_9",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid_yt,
                "--out",
                str(tmp / "out_youtube"),
            ]
        )
        self.assertEqual(r_yt.returncode, 0, msg=r_yt.stderr)

        tl_tt = json.loads((proj_tt / "timeline.json").read_text(encoding="utf-8"))
        tl_yt = json.loads((proj_yt / "timeline.json").read_text(encoding="utf-8"))
        frames_tt = [proj_tt / "frames" / f["filename"] for f in tl_tt["frames"]]
        frames_yt = [proj_yt / "frames" / f["filename"] for f in tl_yt["frames"]]

        for fp in frames_tt:
            info = harness.validate_png_file(fp)
            self.assertTrue(info["valid"])
            self.assertAlmostEqual(info["width"] / float(info["height"]), 9.0 / 16.0, delta=0.03)
        for fp in frames_yt:
            info = harness.validate_png_file(fp)
            self.assertTrue(info["valid"])
            self.assertAlmostEqual(info["width"] / float(info["height"]), 16.0 / 9.0, delta=0.03)

        if tl_tt.get("character_id_seed") is not None and tl_yt.get("character_id_seed") is not None:
            self.assertEqual(tl_tt["character_id_seed"], tl_yt["character_id_seed"])

        self.assertTrue(rubrics.evaluate_character_consistency(frames_tt)["passed"])
        self.assertTrue(rubrics.evaluate_scenery_mode(frames_tt, frames_yt)["passed"])

        # Generate mastered music
        mus_gen_out = tmp / "mus_gen"
        r_mus_gen = harness.run_cli(
            [
                "run-music",
                "--mode",
                "generate",
                "--prompt",
                "cinematic folk flute",
                "--bpm",
                "96",
                "--duration-sec",
                "2.0",
                "--preset",
                "audio_master",
                "--out",
                str(mus_gen_out),
            ]
        )
        self.assertEqual(r_mus_gen.returncode, 0, msg=r_mus_gen.stderr)
        gen_wav = _collect_files(mus_gen_out, ".wav")[0]
        gen_w_info = harness.validate_wav_file(gen_wav, min_duration_sec=1.5)
        self.assertTrue(gen_w_info["valid"] and gen_w_info["non_silent"])
        self.assertGreaterEqual(gen_w_info["approx_lufs"], -18.5)
        self.assertLessEqual(gen_w_info["approx_lufs"], -9.5)

        # Input mode restyle PNG + remaster WAV
        in_png = harness.make_synthetic_png(tmp / "raw_photo.png", 64, 64, pattern="custom")
        in_wav = harness.make_synthetic_wav(tmp / "raw_audio.wav", duration_sec=1.5, sample_rate=16000, amplitude=0.04)
        restyle_out = tmp / "restyle_out"
        remaster_out = tmp / "remaster_out"

        r_in_img = harness.run_cli(
            [
                "run-image",
                "--mode",
                "input",
                "--input-paths",
                str(in_png),
                "--prompt",
                "warm film grain",
                "--out",
                str(restyle_out),
            ]
        )
        self.assertEqual(r_in_img.returncode, 0, msg=r_in_img.stderr)
        self.assertTrue(harness.validate_png_file(_collect_files(restyle_out, ".png")[0])["valid"])

        r_in_mus = harness.run_cli(
            [
                "run-music",
                "--mode",
                "input",
                "--input-paths",
                str(in_wav),
                "--prompt",
                "normalize master",
                "--duration-sec",
                "1.5",
                "--preset",
                "audio_master",
                "--out",
                str(remaster_out),
            ]
        )
        self.assertEqual(r_in_mus.returncode, 0, msg=r_in_mus.stderr)
        rem_info = harness.validate_wav_file(_collect_files(remaster_out, ".wav")[0], min_duration_sec=1.0)
        self.assertTrue(rem_info["valid"] and rem_info["non_silent"])
        self.assertGreaterEqual(rem_info["approx_lufs"], -18.5)
        self.assertLessEqual(rem_info["approx_lufs"], -9.5)

    def test_t4_s4_frame_level_editing_and_safe_rollback_recovery(self) -> None:
        """T4-S4: Create project -> edit frames & UI config -> backup -> corrupt/delete -> restore + auto_pre_restore_*."""
        tmp = self._tmpdir()
        backups_dir = self._register_backups_cleanup()
        before_backups = {p.name for p in backups_dir.iterdir()} if backups_dir.is_dir() else set()
        pid, proj_dir = self._register_project("t4_s4")

        rv = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "lantern courtyard",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "vid_out"),
            ]
        )
        self.assertEqual(rv.returncode, 0, msg=rv.stderr)

        with harness.StudioServerContext() as srv:
            g_frames = harness.http_request(srv.base_url, "GET", f"/api/projects/{pid}/frames")
            self.assertEqual(g_frames.status, 200)
            idx0 = g_frames.json_data["frames"][0]["index"]

            # Duplicate + reorder via HTTP/CLI
            dup = harness.http_request(
                srv.base_url, "POST", f"/api/projects/{pid}/frames/edit", body={"action": "duplicate", "index": idx0}
            )
            self.assertEqual(dup.status, 200)
            tl_dup = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
            self.assertEqual(len(tl_dup["frames"]), 4)

            rep_png = harness.make_synthetic_png(
                tmp / "rep.png", width=int(tl_dup["width"]), height=int(tl_dup["height"]), pattern="custom"
            )
            self.assertEqual(
                harness.run_cli(
                    [
                        "edit-frames",
                        "--project",
                        pid,
                        "--action",
                        "replace",
                        "--index",
                        str(tl_dup["frames"][0]["index"]),
                        "--src",
                        str(rep_png),
                    ]
                ).returncode,
                0,
            )

            # Edit UI config
            orig_ui = copy.deepcopy(harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data)
            found = _find_mutable_ui_field(orig_ui)
            self.assertIsNotNone(found)
            fpath, orig_val = found  # type: ignore[misc]
            custom_val = (not orig_val) if isinstance(orig_val, bool) else f"{orig_val} [T4-S4]"
            custom_ui = copy.deepcopy(orig_ui)
            _set_at_path(custom_ui, fpath, custom_val)

            try:
                self.assertEqual(harness.http_request(srv.base_url, "POST", "/api/ui/config", body=custom_ui).status, 200)

                saved_tl = (proj_dir / "timeline.json").read_bytes()
                saved_frame0 = proj_dir / "frames" / json.loads(saved_tl.decode("utf-8"))["frames"][0]["filename"]
                saved_f0_hash = harness.sha256_file(saved_frame0)

                bak_zip = backups_dir / f"t4_s4_{pid}.zip"
                self.assertEqual(harness.run_cli(["backup", "--out", str(bak_zip)]).returncode, 0)

                # Intentionally corrupt project frames & revert UI config
                for f in (proj_dir / "frames").glob("*.png"):
                    f.unlink()
                (proj_dir / "timeline.json").write_text("CORRUPTED", encoding="utf-8")
                self.assertEqual(harness.http_request(srv.base_url, "POST", "/api/ui/config", body=orig_ui).status, 200)

                # Restore from verified backup
                rest = harness.run_cli(["restore", "--archive", str(bak_zip)])
                self.assertEqual(rest.returncode, 0, msg=rest.stderr)

                self.assertEqual((proj_dir / "timeline.json").read_bytes(), saved_tl)
                self.assertEqual(harness.sha256_file(saved_frame0), saved_f0_hash)
                restored_ui = harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data
                self.assertEqual(_get_at_path(restored_ui, fpath), custom_val)

                new_backups = {p.name for p in backups_dir.iterdir()} - before_backups
                self.assertTrue(any(n.startswith("auto_pre_restore_") for n in new_backups))
            finally:
                harness.http_request(srv.base_url, "POST", "/api/ui/config", body=orig_ui)

    def test_t4_s5_100_percent_offline_local_web_studio_session(self) -> None:
        """T4-S5: Full offline Web Studio session under OFFLINE_MODE=1 + poisoned proxies."""
        tmp = self._tmpdir()
        poisoned = {
            "OFFLINE_MODE": "1",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        }
        in_png = harness.make_synthetic_png(tmp / "ui_in.png", 64, 64, pattern="character_b")
        port: int

        with harness.StudioServerContext(env_overrides=poisoned) as srv:
            port = srv.port
            root = harness.http_request(srv.base_url, "GET", "/")
            self.assertEqual(root.status, 200)
            html = root.body_bytes.decode("utf-8")
            harness.assert_no_external_urls(html)
            for ref in _extract_local_asset_refs(html):
                asset = harness.http_request(srv.base_url, "GET", ref)
                self.assertEqual(asset.status, 200, msg=f"Missing local asset {ref}")
                harness.assert_no_external_urls(asset.body_bytes.decode("utf-8", "replace"))

            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)
            self.assertEqual(health.json_data.get("status"), "ok")
            self.assertIs(health.json_data.get("offline_mode"), True)

            sources_get = harness.http_request(srv.base_url, "GET", "/api/sources")
            self.assertEqual(sources_get.status, 200)
            sources_ver = harness.http_request(srv.base_url, "POST", "/api/sources/verify", body={})
            self.assertEqual(sources_ver.status, 200)

            weights_get = harness.http_request(srv.base_url, "GET", "/api/weights")
            self.assertEqual(weights_get.status, 200)

            img_gen = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/image",
                body={"mode": "generate", "prompt": "offline lake", "count": 1, "out": str(tmp / "api_img_gen")},
            )
            self.assertEqual(img_gen.status, 200)
            self.assertTrue(harness.validate_png_file(_collect_files(tmp / "api_img_gen", ".png")[0])["valid"])

            img_in = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/image",
                body={
                    "mode": "input",
                    "prompt": "crisp lines",
                    "input_paths": [str(in_png)],
                    "out": str(tmp / "api_img_in"),
                },
            )
            self.assertEqual(img_in.status, 200)
            self.assertTrue(harness.validate_png_file(_collect_files(tmp / "api_img_in", ".png")[0])["valid"])

            mus_gen = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/music",
                body={
                    "mode": "generate",
                    "prompt": "ambient chimes",
                    "bpm": 90,
                    "duration_sec": 1.0,
                    "out": str(tmp / "api_mus_gen"),
                },
            )
            self.assertEqual(mus_gen.status, 200)
            self.assertTrue(harness.validate_wav_file(_collect_files(tmp / "api_mus_gen", ".wav")[0], 0.7)["valid"])

            # UI config valid edit + invalid schema auto-rollback
            orig_cfg = copy.deepcopy(harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data)
            try:
                found = _find_mutable_ui_field(orig_cfg)
                self.assertIsNotNone(found)
                fpath, orig_val = found  # type: ignore[misc]
                edited_cfg = copy.deepcopy(orig_cfg)
                _set_at_path(edited_cfg, fpath, (not orig_val) if isinstance(orig_val, bool) else f"{orig_val} [S5]")
                self.assertEqual(harness.http_request(srv.base_url, "POST", "/api/ui/config", body=edited_cfg).status, 200)

                bad_cfg = {"panels": "invalid", "tabs": 999}
                self.assertIn(harness.http_request(srv.base_url, "POST", "/api/ui/config", body=bad_cfg).status, (400, 422))
                after_bad = harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data
                self.assertEqual(after_bad, edited_cfg)
            finally:
                harness.http_request(srv.base_url, "POST", "/api/ui/config", body=orig_cfg)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0)

    def test_t4_s6_lightweight_host_resource_budget_enforcement(self) -> None:
        """T4-S6: Sequential audit-weights + train-scratch + run-video + run-music stay within ~100 MB & RAM limits."""
        tmp = self._tmpdir()
        ver = _uid("v_t4_s6")
        self._register_weights_cleanup([ver])
        pid, _ = self._register_project("t4_s6")

        audit = harness.run_cli(["audit-weights", "--weights-dir", "weights/active"])
        self.assertEqual(audit.returncode, 0, msg=audit.stderr)
        self.assertIs(audit.json_output.get("within_budget"), True)
        self.assertLessEqual(float(audit.json_output["total_mb"]), 110.0)
        self.assertGreaterEqual(float(audit.json_output["total_mb"]), 85.0)
        self.assertGreaterEqual(int(audit.json_output["total_params"]), 20_000_000)
        self.assertLessEqual(int(audit.json_output["total_params"]), 27_500_000)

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
        self.assertLess(train.elapsed_sec, 120.0)
        if train.peak_rss_mb is not None:
            self.assertLess(train.peak_rss_mb, 1500.0)

        rv = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "calm river",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "vid_out"),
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
                "acoustic guitar",
                "--bpm",
                "90",
                "--duration-sec",
                "1.5",
                "--out",
                str(tmp / "mus_out"),
            ]
        )
        self.assertEqual(rm.returncode, 0, msg=rm.stderr)
        if rm.peak_rss_mb is not None:
            self.assertLess(rm.peak_rss_mb, 1200.0)

        self.assertEqual(harness.run_cli(["verify-offline"], timeout=60).returncode, 0)

    def test_t4_s7_adversarial_input_and_error_resilience(self) -> None:
        """T4-S7: Trap/NC manifests, >110MB weights, invalid UI schema & tampered zip fail safely without corruption."""
        tmp = self._tmpdir()
        backups_dir = self._register_backups_cleanup()
        pid, proj_dir = self._register_project("t4_s7")

        # Baseline project & canonical metadata hashes
        self.assertEqual(
            harness.run_cli(
                [
                    "run-video",
                    "--mode",
                    "generate",
                    "--prompt",
                    "baseline project",
                    "--frames",
                    "2",
                    "--fps",
                    "4",
                    "--project",
                    pid,
                    "--out",
                    str(tmp / "vid_base"),
                ]
            ).returncode,
            0,
        )
        tl_hash_before = harness.sha256_file(proj_dir / "timeline.json")
        active_manifest_before = (harness.REPO_ROOT / "weights" / "active_manifest.json").read_bytes()
        registry_before = (harness.REPO_ROOT / "weights" / "registry.json").read_bytes()

        # 1. Adversarial NC/trap manifest
        bad_manifest = tmp / "adversarial_manifest.json"
        bad_manifest.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "entries": [
                        {
                            "id": "maestro_trap",
                            "kind": "dataset_audio",
                            "modality": "audio",
                            "canonical_url": "https://example.com/maestro",
                            "license_spdx": "CC-BY-NC-ND-4.0",
                            "per_item_license_rule": "none",
                            "attribution_text": "bad",
                            "retrieved_at_utc": "2026-11-27T00:00:00Z",
                            "sha256": "0" * 64,
                            "local_cache_path": str(tmp / "missing.wav"),
                            "usage_scope": "train_data",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        v_bad = harness.run_cli(["verify-sources", "--manifest", str(bad_manifest), "--offline"])
        self._assert_clean_cli_rejection(v_bad, "verify-sources", "adversarial manifest")

        # 2. Oversized dummy weights (> 110 MB)
        oversized = tmp / "oversized"
        for i in range(6):
            _write_sized_dummy_file(oversized / f"mod_{i}.pt", 20 * 1024 * 1024)
        bad_audit = harness.run_cli(["audit-weights", "--weights-dir", str(oversized)])
        self._assert_clean_cli_rejection(bad_audit, "audit-weights", "oversized weights")
        if isinstance(bad_audit.json_output, dict):
            self.assertIs(bad_audit.json_output.get("within_budget"), False)

        # 3. Tampered backup zip
        orig_zip = backups_dir / f"t4_s7_orig_{pid}.zip"
        self.assertEqual(harness.run_cli(["backup", "--out", str(orig_zip)]).returncode, 0)
        tampered_zip = backups_dir / f"t4_s7_tampered_{pid}.zip"
        tampered = False
        with zipfile.ZipFile(orig_zip, "r") as zin, zipfile.ZipFile(tampered_zip, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                lname = info.filename.lower()
                if not tampered and not info.is_dir() and len(data) > 0 and not any(
                    k in lname for k in ("manifest", "checksum", "sha256")
                ):
                    b = bytearray(data)
                    b[0] ^= 0xFF
                    data = bytes(b)
                    tampered = True
                zout.writestr(info.filename, data)
        self.assertTrue(tampered)
        bad_restore = harness.run_cli(["restore", "--archive", str(tampered_zip)])
        self._assert_clean_cli_rejection(bad_restore, "restore", "tampered backup zip")

        # 4. HTTP invalid UI config + tampered restore
        with harness.StudioServerContext() as srv:
            orig_ui = harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data
            bad_ui = harness.http_request(
                srv.base_url, "POST", "/api/ui/config", body={"panels": "broken", "tabs": -1}
            )
            self.assertIn(bad_ui.status, (400, 422))
            self.assertEqual(harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data, orig_ui)

            bad_rest = harness.http_request(
                srv.base_url, "POST", "/api/ops/restore", body={"archive": str(tampered_zip)}
            )
            self.assertIn(bad_rest.status, (400, 422))

        self.assertEqual(harness.sha256_file(proj_dir / "timeline.json"), tl_hash_before)
        self.assertEqual((harness.REPO_ROOT / "weights" / "active_manifest.json").read_bytes(), active_manifest_before)
        self.assertEqual((harness.REPO_ROOT / "weights" / "registry.json").read_bytes(), registry_before)

    def test_t4_s8_non_coder_walkthrough_and_documentation_audit(self) -> None:
        """T4-S8: evaluate_non_coder_docs passes AND documented CLI/HTTP user walkthrough executes cleanly."""
        docs_dir = harness.REPO_ROOT / "docs_vi"
        readme = harness.REPO_ROOT / "README.md"
        report = rubrics.evaluate_non_coder_docs(docs_dir, readme)

        self.assertTrue(report["passed"], msg=f"Documentation rubric failed: {report}")
        self.assertGreaterEqual(report["overall_score"], 0.85)
        self.assertEqual(report["missing_stages"], [])
        self.assertEqual(report["missing_concepts"], [])
        self.assertEqual(report["code_edit_antipatterns"], [])
        self.assertEqual(report["invalid_references"], [])

        # Replay core documented non-coder walkthrough steps end-to-end
        tmp = self._tmpdir()
        backups_dir = self._register_backups_cleanup()
        pid, proj_dir = self._register_project("t4_s8_demo")

        self.assertEqual(harness.run_cli(["verify-offline"]).returncode, 0)
        self.assertEqual(
            harness.run_cli(["verify-sources", "--manifest", "sources/manifest.json", "--offline"]).returncode, 0
        )
        self.assertEqual(harness.run_cli(["audit-weights", "--weights-dir", "weights/active"]).returncode, 0)

        img_out = tmp / "walk_img"
        self.assertEqual(
            harness.run_cli(
                ["run-image", "--mode", "generate", "--prompt", "phong canh dep", "--count", "1", "--out", str(img_out)]
            ).returncode,
            0,
        )
        self.assertTrue(harness.validate_png_file(_collect_files(img_out, ".png")[0])["valid"])

        vid_out = tmp / "walk_vid"
        self.assertEqual(
            harness.run_cli(
                [
                    "run-video",
                    "--mode",
                    "generate",
                    "--prompt",
                    "nhan vat di dao",
                    "--scenery",
                    "near",
                    "--frames",
                    "2",
                    "--fps",
                    "4",
                    "--project",
                    pid,
                    "--out",
                    str(vid_out),
                ]
            ).returncode,
            0,
        )
        self.assertEqual(harness.run_cli(["edit-frames", "--project", pid, "--action", "list"]).returncode, 0)
        self.assertTrue((proj_dir / "timeline.json").is_file())

        bak_zip = backups_dir / f"t4_s8_{pid}.zip"
        self.assertEqual(harness.run_cli(["backup", "--out", str(bak_zip)]).returncode, 0)
        self.assertEqual(harness.run_cli(["restore", "--archive", str(bak_zip), "--dry-run"]).returncode, 0)

        with harness.StudioServerContext() as srv:
            root = harness.http_request(srv.base_url, "GET", "/")
            self.assertEqual(root.status, 200)
            harness.assert_no_external_urls(root.body_bytes.decode("utf-8"))
            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)
            self.assertEqual(health.json_data.get("status"), "ok")


if __name__ == "__main__":
    unittest.main()
