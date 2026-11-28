"""Tier 1 opaque-box E2E tests for F11 (Frame Editor & Backup/Restore), F12 (Offline Web UI), and F13 (Vietnamese Non-Coder Docs)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import socket
import tempfile
import unittest
import uuid
import zipfile

from tests.e2e import harness, rubrics


def _unique_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _extract_local_asset_refs(html: str) -> list[str]:
    pattern = re.compile(
        r"""<(?:script[^>]+src|link[^>]+href)\s*=\s*["']([^"']+)["']""",
        re.IGNORECASE,
    )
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


def _find_mutable_field(obj: object) -> tuple[list[object], object] | None:
    """Find a non-structural string or boolean field in ui_layout.json for safe in-schema edit testing."""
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
            found = _find_mutable_field(v)
            if found is not None:
                sub_path, val = found
                return [k, *sub_path], val
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found = _find_mutable_field(item)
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


class TestTier1OfflineUIDocs(unittest.TestCase):
    """Tier 1 (Happy Path): 15 tests covering F11 (5), F12 (5), F13 (5)."""

    def _register_project_cleanup(self, project_id: str) -> Path:
        proj_dir = harness.REPO_ROOT / "workspace" / "projects" / project_id
        self.addCleanup(shutil.rmtree, proj_dir, True)
        return proj_dir

    def _register_backups_cleanup(self) -> Path:
        backups_dir = harness.REPO_ROOT / "backups"
        before = {p.name for p in backups_dir.iterdir()} if backups_dir.is_dir() else set()

        def _cleanup_new() -> None:
            if not backups_dir.is_dir():
                return
            for item in backups_dir.iterdir():
                if item.name not in before:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)

        self.addCleanup(_cleanup_new)
        return backups_dir

    def _create_temp_dir(self) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return Path(td.name)

    def _create_video_project(self, project_id: str, frames: int = 3) -> tuple[Path, Path]:
        proj_dir = self._register_project_cleanup(project_id)
        out_dir = self._create_temp_dir() / "video_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "studio offline e2e test character in garden",
                "--scenery",
                "near",
                "--preset",
                "ig_square_1_1",
                "--frames",
                str(frames),
                "--fps",
                "4",
                "--project",
                project_id,
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(
            res.returncode,
            0,
            msg=f"run-video failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        timeline_path = proj_dir / "timeline.json"
        self.assertTrue(timeline_path.is_file(), f"Missing timeline.json at {timeline_path}")
        return proj_dir, out_dir

    def _load_timeline(self, proj_dir: Path) -> dict:
        return json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # F11: Frame-Level Editor & Transactional Backup/Restore (5 tests)
    # ------------------------------------------------------------------

    def test_t1_f11_01_edit_frames_list_matches_timeline(self) -> None:
        """T1-F11-01: edit-frames --action list lists frames matching timeline.json."""
        pid = _unique_id("t1_f11_list")
        proj_dir, _ = self._create_video_project(pid, frames=3)
        tl = self._load_timeline(proj_dir)
        frames = tl.get("frames", [])
        self.assertEqual(len(frames), 3, msg=f"Expected 3 frames in timeline.json: {tl}")

        for entry in frames:
            fpath = proj_dir / "frames" / entry["filename"]
            self.assertTrue(fpath.is_file(), f"Missing frame file {fpath}")
            png_info = harness.validate_png_file(fpath)
            self.assertTrue(png_info["valid"], msg=png_info)
            if "sha256" in entry:
                self.assertEqual(entry["sha256"], harness.sha256_file(fpath))

        res = harness.run_cli(["edit-frames", "--project", pid, "--action", "list"])
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        if isinstance(res.json_output, dict) and "frames" in res.json_output:
            self.assertEqual(len(res.json_output["frames"]), 3)
            listed_names = [f["filename"] for f in res.json_output["frames"]]
            self.assertEqual(listed_names, [f["filename"] for f in frames])
        elif isinstance(res.json_output, list):
            self.assertEqual(len(res.json_output), 3)
        else:
            for entry in frames:
                self.assertIn(entry["filename"], res.stdout)

    def test_t1_f11_02_edit_frames_duplicate_replace_delete_reorder_render(self) -> None:
        """T1-F11-02: edit-frames duplicate, replace, reorder, delete, and render update frames & SHA-256."""
        pid = _unique_id("t1_f11_ops")
        proj_dir, _ = self._create_video_project(pid, frames=3)
        tl0 = self._load_timeline(proj_dir)
        idx0 = tl0["frames"][0]["index"]
        orig_hash0 = harness.sha256_file(proj_dir / "frames" / tl0["frames"][0]["filename"])

        # 1. Duplicate first frame -> 4 frames
        dup_res = harness.run_cli(
            ["edit-frames", "--project", pid, "--action", "duplicate", "--index", str(idx0)]
        )
        self.assertEqual(dup_res.returncode, 0, msg=dup_res.stderr)
        tl_dup = self._load_timeline(proj_dir)
        self.assertEqual(len(tl_dup["frames"]), 4)

        # 2. Replace first frame with distinct synthetic PNG -> SHA-256 updates
        tmp_dir = self._create_temp_dir()
        rep_png = harness.make_synthetic_png(
            tmp_dir / "replacement.png",
            width=int(tl_dup.get("width", 64)),
            height=int(tl_dup.get("height", 64)),
            pattern="custom",
        )
        rep_idx = tl_dup["frames"][0]["index"]
        rep_res = harness.run_cli(
            [
                "edit-frames",
                "--project",
                pid,
                "--action",
                "replace",
                "--index",
                str(rep_idx),
                "--src",
                str(rep_png),
            ]
        )
        self.assertEqual(rep_res.returncode, 0, msg=rep_res.stderr)
        tl_rep = self._load_timeline(proj_dir)
        rep_frame_path = proj_dir / "frames" / tl_rep["frames"][0]["filename"]
        self.assertTrue(harness.validate_png_file(rep_frame_path)["valid"])
        new_hash0 = harness.sha256_file(rep_frame_path)
        self.assertNotEqual(new_hash0, orig_hash0)
        if "sha256" in tl_rep["frames"][0]:
            self.assertEqual(tl_rep["frames"][0]["sha256"], new_hash0)

        # 3. Reorder frames in reverse -> first and last swap hashes
        reversed_order = ",".join(str(f["index"]) for f in reversed(tl_rep["frames"]))
        expected_last_hash = harness.sha256_file(proj_dir / "frames" / tl_rep["frames"][0]["filename"])
        expected_first_hash = harness.sha256_file(proj_dir / "frames" / tl_rep["frames"][-1]["filename"])
        reord_res = harness.run_cli(
            ["edit-frames", "--project", pid, "--action", "reorder", "--order", reversed_order]
        )
        self.assertEqual(reord_res.returncode, 0, msg=reord_res.stderr)
        tl_reord = self._load_timeline(proj_dir)
        self.assertEqual(len(tl_reord["frames"]), 4)
        self.assertEqual(
            harness.sha256_file(proj_dir / "frames" / tl_reord["frames"][0]["filename"]),
            expected_first_hash,
        )
        self.assertEqual(
            harness.sha256_file(proj_dir / "frames" / tl_reord["frames"][-1]["filename"]),
            expected_last_hash,
        )

        # 4. Delete last frame -> back to 3 frames
        del_idx = tl_reord["frames"][-1]["index"]
        del_res = harness.run_cli(
            ["edit-frames", "--project", pid, "--action", "delete", "--index", str(del_idx)]
        )
        self.assertEqual(del_res.returncode, 0, msg=del_res.stderr)
        tl_del = self._load_timeline(proj_dir)
        self.assertEqual(len(tl_del["frames"]), 3)

        # 5. Render updated timeline
        render_res = harness.run_cli(["edit-frames", "--project", pid, "--action", "render"])
        self.assertEqual(render_res.returncode, 0, msg=render_res.stderr)
        exports_dir = proj_dir / "exports"
        export_files = [p for p in exports_dir.rglob("*") if p.is_file() and p.stat().st_size > 0] if exports_dir.is_dir() else []
        if not export_files and isinstance(render_res.json_output, dict):
            for key in ("output", "output_path", "render_path", "export_path"):
                val = render_res.json_output.get(key)
                if isinstance(val, str) and Path(val).is_file():
                    export_files.append(Path(val))
        self.assertTrue(export_files, "Expected non-empty rendered output after edit-frames --action render")

    def test_t1_f11_03_http_frames_get_and_edit_reflect_identically(self) -> None:
        """T1-F11-03: HTTP GET /api/projects/<id>/frames & POST /api/projects/<id>/frames/edit reflect edits."""
        pid = _unique_id("t1_f11_http")
        proj_dir, _ = self._create_video_project(pid, frames=3)

        with harness.StudioServerContext() as srv:
            get1 = harness.http_request(srv.base_url, "GET", f"/api/projects/{pid}/frames")
            self.assertEqual(get1.status, 200, msg=get1.body_bytes.decode("utf-8", "replace"))
            self.assertIsInstance(get1.json_data, dict)
            frames1 = get1.json_data.get("frames", [])
            self.assertEqual(len(frames1), 3)

            first_idx = frames1[0]["index"]
            post_dup = harness.http_request(
                srv.base_url,
                "POST",
                f"/api/projects/{pid}/frames/edit",
                body={"action": "duplicate", "index": first_idx},
            )
            self.assertEqual(post_dup.status, 200, msg=post_dup.body_bytes.decode("utf-8", "replace"))

            get2 = harness.http_request(srv.base_url, "GET", f"/api/projects/{pid}/frames")
            self.assertEqual(get2.status, 200)
            frames2 = get2.json_data.get("frames", [])
            self.assertEqual(len(frames2), 4)
            self.assertEqual(len(self._load_timeline(proj_dir)["frames"]), 4)

            last_idx = frames2[-1]["index"]
            post_del = harness.http_request(
                srv.base_url,
                "POST",
                f"/api/projects/{pid}/frames/edit",
                body={"action": "delete", "index": last_idx},
            )
            self.assertEqual(post_del.status, 200, msg=post_del.body_bytes.decode("utf-8", "replace"))

            get3 = harness.http_request(srv.base_url, "GET", f"/api/projects/{pid}/frames")
            self.assertEqual(get3.status, 200)
            self.assertEqual(len(get3.json_data.get("frames", [])), 3)
            self.assertEqual(len(self._load_timeline(proj_dir)["frames"]), 3)

    def test_t1_f11_04_backup_and_restore_with_auto_pre_restore_snapshot(self) -> None:
        """T1-F11-04: backup creates verified zip; restore recovers state and creates auto_pre_restore_*."""
        backups_dir = self._register_backups_cleanup()
        before_entries = {p.name for p in backups_dir.iterdir()} if backups_dir.is_dir() else set()

        pid = _unique_id("t1_f11_bak")
        proj_dir, _ = self._create_video_project(pid, frames=2)
        orig_tl = self._load_timeline(proj_dir)
        orig_frame0_hash = harness.sha256_file(proj_dir / "frames" / orig_tl["frames"][0]["filename"])

        backup_zip = backups_dir / f"e2e_backup_{pid}.zip"
        bak_res = harness.run_cli(["backup", "--out", str(backup_zip)])
        self.assertEqual(bak_res.returncode, 0, msg=f"backup failed:\n{bak_res.stdout}\n{bak_res.stderr}")
        self.assertTrue(backup_zip.is_file(), f"Missing backup zip at {backup_zip}")

        with zipfile.ZipFile(backup_zip, "r") as zf:
            self.assertIsNone(zf.testzip())
            names = zf.namelist()
            self.assertTrue(names, "Backup archive is empty")
            self.assertTrue(
                any("manifest" in n.lower() or "sha256" in n.lower() or "checksum" in n.lower() for n in names),
                f"Expected SHA-256 manifest entry in backup zip, got: {names[:20]}",
            )

        # Mutate project after backup
        dup_res = harness.run_cli(
            [
                "edit-frames",
                "--project",
                pid,
                "--action",
                "duplicate",
                "--index",
                str(orig_tl["frames"][0]["index"]),
            ]
        )
        self.assertEqual(dup_res.returncode, 0, msg=dup_res.stderr)
        self.assertEqual(len(self._load_timeline(proj_dir)["frames"]), 3)

        # Restore original state
        rest_res = harness.run_cli(["restore", "--archive", str(backup_zip)])
        self.assertEqual(rest_res.returncode, 0, msg=f"restore failed:\n{rest_res.stdout}\n{rest_res.stderr}")

        restored_tl = self._load_timeline(proj_dir)
        self.assertEqual(len(restored_tl["frames"]), 2)
        restored_frame0_hash = harness.sha256_file(proj_dir / "frames" / restored_tl["frames"][0]["filename"])
        self.assertEqual(restored_frame0_hash, orig_frame0_hash)

        after_entries = {p.name for p in backups_dir.iterdir()} if backups_dir.is_dir() else set()
        new_entries = after_entries - before_entries
        self.assertTrue(
            any(name.startswith("auto_pre_restore_") for name in new_entries),
            f"Expected auto_pre_restore_* snapshot in backups/, got new entries: {sorted(new_entries)}",
        )

    def test_t1_f11_05_restore_dry_run_and_http_ops_backup_restore(self) -> None:
        """T1-F11-05: restore --dry-run preserves workspace; HTTP /api/ops/backup & /api/ops/restore succeed."""
        backups_dir = self._register_backups_cleanup()
        pid = _unique_id("t1_f11_dry")
        proj_dir, _ = self._create_video_project(pid, frames=2)
        orig_tl = self._load_timeline(proj_dir)

        with harness.StudioServerContext() as srv:
            # HTTP backup
            http_bak_path = backups_dir / f"e2e_http_bak_{pid}.zip"
            bak_http = harness.http_request(
                srv.base_url,
                "POST",
                "/api/ops/backup",
                body={"out": str(http_bak_path)},
            )
            self.assertEqual(bak_http.status, 200, msg=bak_http.body_bytes.decode("utf-8", "replace"))
            actual_zip = http_bak_path
            if not actual_zip.is_file() and isinstance(bak_http.json_data, dict):
                cand = bak_http.json_data.get("archive") or bak_http.json_data.get("out") or bak_http.json_data.get("path")
                if isinstance(cand, str):
                    actual_zip = Path(cand)
                    if not actual_zip.is_absolute():
                        actual_zip = harness.REPO_ROOT / actual_zip
            self.assertTrue(actual_zip.is_file(), f"Backup zip not found after HTTP backup: {bak_http.json_data}")

            # Mutate project to 3 frames
            dup_res = harness.run_cli(
                [
                    "edit-frames",
                    "--project",
                    pid,
                    "--action",
                    "duplicate",
                    "--index",
                    str(orig_tl["frames"][0]["index"]),
                ]
            )
            self.assertEqual(dup_res.returncode, 0)
            mutated_tl_hash = harness.sha256_file(proj_dir / "timeline.json")

            # CLI dry-run must leave mutated workspace intact
            dry_cli = harness.run_cli(["restore", "--archive", str(actual_zip), "--dry-run"])
            self.assertEqual(dry_cli.returncode, 0, msg=dry_cli.stderr)
            self.assertEqual(harness.sha256_file(proj_dir / "timeline.json"), mutated_tl_hash)
            self.assertEqual(len(self._load_timeline(proj_dir)["frames"]), 3)

            # HTTP dry-run must also leave mutated workspace intact
            dry_http = harness.http_request(
                srv.base_url,
                "POST",
                "/api/ops/restore",
                body={"archive": str(actual_zip), "dry_run": True},
            )
            self.assertEqual(dry_http.status, 200, msg=dry_http.body_bytes.decode("utf-8", "replace"))
            self.assertEqual(harness.sha256_file(proj_dir / "timeline.json"), mutated_tl_hash)

            # HTTP live restore recovers 2 frames
            rest_http = harness.http_request(
                srv.base_url,
                "POST",
                "/api/ops/restore",
                body={"archive": str(actual_zip), "dry_run": False},
            )
            self.assertEqual(rest_http.status, 200, msg=rest_http.body_bytes.decode("utf-8", "replace"))
            self.assertEqual(len(self._load_timeline(proj_dir)["frames"]), 2)

    # ------------------------------------------------------------------
    # F12: Offline Local Web Studio & Editable UI (5 tests)
    # ------------------------------------------------------------------

    def test_t1_f12_01_root_html_served_with_zero_external_urls(self) -> None:
        """T1-F12-01: GET / returns 200 text/html with zero external CDN URLs."""
        with harness.StudioServerContext() as srv:
            res = harness.http_request(srv.base_url, "GET", "/")
            self.assertEqual(res.status, 200)
            ctype = {k.lower(): v for k, v in res.headers.items()}.get("content-type", "")
            self.assertIn("text/html", ctype.lower())
            html = res.body_bytes.decode("utf-8")
            self.assertIn("<html", html.lower())
            harness.assert_no_external_urls(html)

    def test_t1_f12_02_local_ui_assets_served_and_offline_scan_passes(self) -> None:
        """T1-F12-02: Local UI static assets return 200 and pass zero-CDN offline asset scan."""
        scan = harness.scan_ui_offline_assets(harness.REPO_ROOT / "studio" / "ui")
        self.assertTrue(scan["passed"], msg=f"Offline UI scan failed: {scan}")
        self.assertGreater(scan["files_scanned"], 0)

        with harness.StudioServerContext() as srv:
            root_res = harness.http_request(srv.base_url, "GET", "/")
            self.assertEqual(root_res.status, 200)
            html = root_res.body_bytes.decode("utf-8")
            refs = _extract_local_asset_refs(html)
            self.assertTrue(refs, "Expected at least one local CSS/JS reference in index HTML")

            for ref in refs:
                asset_res = harness.http_request(srv.base_url, "GET", ref)
                self.assertEqual(asset_res.status, 200, msg=f"Asset {ref} returned {asset_res.status}")
                text = asset_res.body_bytes.decode("utf-8", errors="replace")
                harness.assert_no_external_urls(text)

    def test_t1_f12_03_get_ui_config_returns_valid_layout_schema(self) -> None:
        """T1-F12-03: GET /api/ui/config returns valid ui_layout.json schema covering Studio workflows."""
        with harness.StudioServerContext() as srv:
            res = harness.http_request(srv.base_url, "GET", "/api/ui/config")
            self.assertEqual(res.status, 200)
            self.assertIsInstance(res.json_data, dict)
            self.assertTrue(res.json_data, "ui_layout.json must not be empty")
            serialized = json.dumps(res.json_data, ensure_ascii=False)
            harness.assert_no_external_urls(serialized)
            self.assertTrue(
                any(k in res.json_data for k in ("panels", "tabs", "sections", "layout")),
                f"Expected structural layout key in /api/ui/config, got keys: {list(res.json_data.keys())}",
            )

    def test_t1_f12_04_post_ui_config_persists_valid_edit_and_restores(self) -> None:
        """T1-F12-04: POST /api/ui/config persists valid changes and reflects on subsequent GET."""
        with harness.StudioServerContext() as srv:
            orig_res = harness.http_request(srv.base_url, "GET", "/api/ui/config")
            self.assertEqual(orig_res.status, 200)
            orig_cfg = copy.deepcopy(orig_res.json_data)
            self.assertIsInstance(orig_cfg, dict)

            found = _find_mutable_field(orig_cfg)
            self.assertIsNotNone(found, f"Could not find safe mutable field in ui_layout.json: {orig_cfg}")
            field_path, orig_val = found

            mutated_cfg = copy.deepcopy(orig_cfg)
            if isinstance(orig_val, bool):
                new_val: object = not orig_val
            else:
                new_val = f"{orig_val} [E2E]"
            _set_at_path(mutated_cfg, field_path, new_val)

            try:
                post_res = harness.http_request(srv.base_url, "POST", "/api/ui/config", body=mutated_cfg)
                self.assertEqual(post_res.status, 200, msg=post_res.body_bytes.decode("utf-8", "replace"))

                get_updated = harness.http_request(srv.base_url, "GET", "/api/ui/config")
                self.assertEqual(get_updated.status, 200)
                self.assertEqual(_get_at_path(get_updated.json_data, field_path), new_val)
            finally:
                restore_res = harness.http_request(srv.base_url, "POST", "/api/ui/config", body=orig_cfg)
                self.assertEqual(restore_res.status, 200)
                verify_restored = harness.http_request(srv.base_url, "GET", "/api/ui/config")
                self.assertEqual(verify_restored.json_data, orig_cfg)

    def test_t1_f12_05_server_context_clean_start_and_stop_under_offline_mode(self) -> None:
        """T1-F12-05: StudioServerContext starts cleanly under OFFLINE_MODE=1 + poisoned proxy and stops cleanly."""
        poisoned_proxy = {
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        }
        port: int
        with harness.StudioServerContext(env_overrides=poisoned_proxy) as srv:
            port = srv.port
            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)
            self.assertIsInstance(health.json_data, dict)
            self.assertEqual(health.json_data.get("status"), "ok")
            self.assertTrue(health.json_data.get("offline_mode"))

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            err = probe.connect_ex(("127.0.0.1", port))
            self.assertNotEqual(err, 0, f"Expected server port {port} to be closed after context exit")

    # ------------------------------------------------------------------
    # F13: Comprehensive Vietnamese Non-Coder Docs (5 tests)
    # ------------------------------------------------------------------

    def test_t1_f13_01_docs_vi_seven_chapters_and_readme_exist(self) -> None:
        """T1-F13-01: docs_vi/00..06 (7 chapters) and README.md exist as non-empty Vietnamese UTF-8 docs."""
        docs_dir = harness.REPO_ROOT / "docs_vi"
        readme_path = harness.REPO_ROOT / "README.md"
        self.assertTrue(readme_path.is_file(), f"Missing {readme_path}")
        self.assertTrue(docs_dir.is_dir(), f"Missing {docs_dir}")

        for idx in range(7):
            matches = sorted(docs_dir.glob(f"0{idx}_*.md"))
            self.assertTrue(matches, f"Missing chapter 0{idx}_*.md in {docs_dir}")

        report = rubrics.evaluate_non_coder_docs(docs_dir, readme_path)
        self.assertGreaterEqual(len(report["per_file_stats"]), 8)
        for fname, stats in report["per_file_stats"].items():
            self.assertGreaterEqual(stats["vi_diacritic_ratio"], 0.03, msg=f"{fname}: {stats}")
            self.assertFalse(stats["has_placeholder_stub"], msg=f"Placeholder stub in {fname}")
            if fname != "README.md":
                self.assertGreaterEqual(stats["words"], 150, msg=f"Chapter {fname} too short")

    def test_t1_f13_02_non_coder_docs_rubric_lifecycle_completeness(self) -> None:
        """T1-F13-02: evaluate_non_coder_docs passes full lifecycle coverage and >=0.85 overall score."""
        report = rubrics.evaluate_non_coder_docs(
            harness.REPO_ROOT / "docs_vi",
            harness.REPO_ROOT / "README.md",
        )
        self.assertTrue(report["passed"], msg=f"Non-coder doc rubric failed: {report}")
        self.assertGreaterEqual(report["overall_score"], 0.85)
        self.assertEqual(report["missing_stages"], [])
        self.assertEqual(report["dimension_scores"]["lifecycle_stages"], 1.0)

    def test_t1_f13_03_non_coder_docs_plain_language_glossary_and_examples(self) -> None:
        """T1-F13-03: Docs explain technical terms in plain Vietnamese with concrete analogies/examples."""
        report = rubrics.evaluate_non_coder_docs(
            harness.REPO_ROOT / "docs_vi",
            harness.REPO_ROOT / "README.md",
        )
        self.assertEqual(report["missing_concepts"], [])
        self.assertGreaterEqual(report["dimension_scores"]["plain_concepts_examples"], 0.90)
        self.assertLessEqual(len(report["missing_examples"]), 1)

    def test_t1_f13_04_non_coder_docs_actionable_without_reading_code(self) -> None:
        """T1-F13-04: Docs provide step-by-step UI/CLI instructions without requiring code edits."""
        report = rubrics.evaluate_non_coder_docs(
            harness.REPO_ROOT / "docs_vi",
            harness.REPO_ROOT / "README.md",
        )
        self.assertEqual(report["code_edit_antipatterns"], [])
        self.assertEqual(report["dimension_scores"]["actionable_no_code"], 1.0)
        self.assertGreaterEqual(report["total_words"], 2000)

    def test_t1_f13_05_non_coder_docs_match_project_contracts_and_cli(self) -> None:
        """T1-F13-05: Paths, CLI subcommands, and localhost URLs in docs match PROJECT.md contracts."""
        docs_dir = harness.REPO_ROOT / "docs_vi"
        readme_path = harness.REPO_ROOT / "README.md"
        report = rubrics.evaluate_non_coder_docs(docs_dir, readme_path)

        self.assertEqual(report["invalid_references"], [])
        self.assertGreaterEqual(report["dimension_scores"]["project_references"], 0.80)

        combined = readme_path.read_text(encoding="utf-8") + "\n" + "\n".join(
            p.read_text(encoding="utf-8") for p in sorted(docs_dir.glob("*.md"))
        )
        self.assertIn("127.0.0.1", combined)
        for cmd in ("verify-sources", "train-scratch", "edit-frames", "backup", "restore", "serve"):
            self.assertIn(cmd, combined)


if __name__ == "__main__":
    unittest.main()
