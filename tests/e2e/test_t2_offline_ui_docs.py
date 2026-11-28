"""Tier 2 opaque-box boundary/negative E2E tests for F11 (Frame Editor & Backup/Restore), F12 (Offline Web UI), and F13 (Non-Coder Docs Rubric)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import uuid
import zipfile

from tests.e2e import harness, rubrics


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


def _unique_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _build_valid_synthetic_docs(base: Path) -> tuple[Path, Path]:
    """Create a complete synthetic Vietnamese non-coder docs baseline in an isolated temp dir."""
    docs_dir = base / "docs_vi"
    docs_dir.mkdir(parents=True, exist_ok=True)
    readme = base / "README.md"

    readme.write_text(
        "# Studio Đa Phương Tiện Ngoại Tuyến (~100 MB)\n\n"
        "Hướng dẫn cho người không biết lập trình chạy hoàn toàn ngoại tuyến (offline) "
        "tại `http://127.0.0.1:8000` với `sources/manifest.json`, `weights/active_manifest.json`, "
        "`weights/registry.json`, `weights/comparison_log.json`, thư mục `backups/` và `docs_vi/`.\n"
        "Bạn tuyệt đối không cần sửa file `.py` nào.\n",
        encoding="utf-8",
    )

    chapters = {
        "00_khoi_dong_va_cai_dat.md": (
            "# Phần 0: Khởi động và cài đặt (~100 MB)\n\n"
            "- **Weights (trọng số)** nghĩa là bộ nhớ đã học của mô hình, giống như sổ tay công thức vẽ tranh; "
            "ví dụ tổng dung lượng khoảng 100 MB để vừa trên máy cấu hình nhẹ.\n"
            "- **Offline (ngoại tuyến)** tức là chạy không cần Internet, giống như đọc sách đã tải về máy; "
            "ví dụ rút dây mạng vẫn mở được giao diện web bình thường.\n\n"
            "Bước 1. Chạy `scripts/bootstrap.ps1` để tạo `.venv`.\n"
            "Bước 2. Chạy `.venv\\Scripts\\python.exe -m studio.cli verify-offline`.\n"
            "Bước 3. Nhấn nút Kiểm tra ngoại tuyến trên màn hình.\n"
            + ("Hướng dẫn cài đặt ban đầu chi tiết cho người dùng phổ thông không biết lập trình.\n" * 18)
        ),
        "01_chuan_bi_nguon_hop_phap.md": (
            "# Phần 1: Chuẩn bị nguồn dữ liệu hợp pháp\n\n"
            "- **Manifest** nghĩa là bảng kê khai danh sách nguồn dữ liệu, giống như danh mục hàng hóa ghi rõ xuất xứ; "
            "ví dụ tệp `sources/manifest.json` liệt kê từng ảnh và bản nhạc.\n"
            "- **License (giấy phép)** tức là quy định pháp lý cho phép sử dụng dữ liệu, hiểu nôm na như giấy thông hành hợp lệ; "
            "ví dụ các giấy phép mở `CC0` hoặc `CC-BY`.\n"
            "- **SHA-256** nghĩa là dấu vân tay điện tử của tệp, giống như mã vạch duy nhất không thể giả mạo; "
            "ví dụ chuỗi ký tự kiểm tra tệp không bị sửa đổi.\n\n"
            "Bước 4. Chạy `python -m studio.cli verify-sources --manifest sources/manifest.json --offline`.\n"
            "Bước 5. Chạy `python -m studio.cli check-originality --src studio/`.\n"
            "Bước 6. Chạy `python -m studio.cli prepare-data --manifest sources/manifest.json --out data/processed/v1`.\n"
            + ("Mọi nguồn dữ liệu đều được kiểm tra giấy phép và dấu vân tay trước khi sử dụng.\n" * 18)
        ),
        "02_huan_luyen_lai_tu_dau.md": (
            "# Phần 2: Huấn luyện lại trọng số từ đầu\n\n"
            "- **Epoch** nghĩa là một vòng học trọn vẹn qua toàn bộ dữ liệu, giống như đọc hết một lượt quyển sách; "
            "ví dụ đặt 2 epoch để học 2 lượt.\n"
            "- **Seed** tức là con số khởi tạo cố định, như chìa khóa mở đúng một kết quả lặp lại; "
            "ví dụ nhập seed 42 để tạo lại kết quả giống hệt.\n\n"
            "Bước 7. Chạy `python -m studio.cli train-scratch --data data/processed/v1 --modules all --seed 42 --epochs 1 --out-version v2`.\n"
            "Bước 8. Chạy `python -m studio.cli audit-weights --weights-dir weights/active` và xem `weights/registry.json`, `weights/comparison_log.json`.\n"
            + ("Huấn luyện lại từ đầu giúp cập nhật phiên bản mới mà không phụ thuộc trọng số ẩn.\n" * 18)
        ),
        "03_tao_anh_video_va_am_nhac.md": (
            "# Phần 3: Nhập và tạo sinh ảnh, video, âm nhạc\n\n"
            "- **FPS** nghĩa là số khung hình trong một giây, giống như số trang lật của sách hoạt hình; "
            "ví dụ 24 FPS cho chuyển động mượt mà.\n"
            "- **LUFS** tức là đơn vị đo độ to trung bình của âm thanh, dùng để cân bằng âm lượng; "
            "ví dụ chuẩn mạng xã hội là -14 LUFS.\n\n"
            "Bước 9. Chạy `python -m studio.cli run-image --mode generate --prompt \"nhan vat\" --out outputs`.\n"
            "Bước 10. Tạo video đồng nhất nhân vật và phong cảnh gần xa bằng `python -m studio.cli run-video --mode generate --scenery near --project demo --out outputs`.\n"
            "Bước 11. Tạo âm nhạc bằng `python -m studio.cli run-music --mode generate --bpm 90 --duration-sec 2 --preset audio_master --out outputs`.\n"
            + ("Hệ thống kép cho phép vừa nhập tệp có sẵn vừa tạo sinh nội dung mới hoàn toàn ngoại tuyến.\n" * 18)
        ),
        "04_chinh_khung_hinh_va_mang_xa_hoi.md": (
            "# Phần 4: Chỉnh sửa khung hình và xuất mạng xã hội\n\n"
            "- **Preset (tỉ lệ)** nghĩa là kích thước khung hình chuẩn cho từng nền tảng mạng xã hội, giống như khung ảnh có sẵn cỡ; "
            "ví dụ `9:16` cho video dọc hoặc `16:9` cho màn hình ngang.\n\n"
            "Bước 12. Xem `timeline.json` bằng lệnh `python -m studio.cli edit-frames --project demo --action list`.\n"
            "Bước 13. Chỉnh sửa khung hình và xuất theo tỉ lệ `9:16`, `1:1`, `4:5` hoặc `16:9`.\n"
            + ("Mỗi khung hình được lưu cẩn thận kèm mã kiểm tra toàn vẹn.\n" * 18)
        ),
        "05_giao_dien_web_ngoai_tuyen.md": (
            "# Phần 5: Giao diện web ngoại tuyến\n\n"
            "Bước 14. Chạy `python -m studio.cli serve --host 127.0.0.1 --port 8000`.\n"
            "Bước 15. Mở trình duyệt vào `http://127.0.0.1:8000`, chọn tab và nhấn lưu bố cục `ui_layout.json`.\n"
            + ("Giao diện web không dùng liên kết ngoài, chạy an toàn khi ngắt mạng.\n" * 18)
        ),
        "06_sao_luu_khoi_phuc_va_tu_dien.md": (
            "# Phần 6: Sao lưu, khôi phục và từ điển\n\n"
            "Bước 16. Chạy `python -m studio.cli backup --out backups/backup_hom_nay.zip`.\n"
            "Bước 17. Chạy `python -m studio.cli restore --archive backups/backup_hom_nay.zip`.\n"
            + ("Bảng hướng dẫn xử lý sự cố giúp vận hành an toàn lâu dài.\n" * 18)
        ),
    }

    for fname, content in chapters.items():
        (docs_dir / fname).write_text(content, encoding="utf-8")

    return docs_dir, readme


class TestTier2OfflineUIDocs(unittest.TestCase):
    """Tier 2 (Boundary / Negative / Error Handling): 15 tests covering F11 (5), F12 (5), F13 (5)."""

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

    def _create_video_project(self, project_id: str, frames: int = 3) -> Path:
        proj_dir = self._register_project_cleanup(project_id)
        out_dir = self._create_temp_dir() / "video_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "t2 negative test scene",
                "--scenery",
                "far",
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
        self.assertEqual(res.returncode, 0, msg=f"Setup run-video failed:\n{res.stdout}\n{res.stderr}")
        self.assertTrue((proj_dir / "timeline.json").is_file())
        return proj_dir

    def _load_timeline(self, proj_dir: Path) -> dict:
        return json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # F11: Frame-Level Editor & Backup/Restore Negative Tests (5 tests)
    # ------------------------------------------------------------------

    def test_t2_f11_01_edit_frames_unknown_project_rejected(self) -> None:
        """T2-F11-01: edit-frames CLI and HTTP endpoints reject unknown project IDs."""
        missing_pid = _unique_id("missing_proj")
        cli_res = harness.run_cli(["edit-frames", "--project", missing_pid, "--action", "list"])
        _assert_clean_cli_rejection(self, cli_res, "edit-frames unknown project")

        with harness.StudioServerContext() as srv:
            get_res = harness.http_request(srv.base_url, "GET", f"/api/projects/{missing_pid}/frames")
            self.assertIn(get_res.status, (400, 404))

            post_res = harness.http_request(
                srv.base_url,
                "POST",
                f"/api/projects/{missing_pid}/frames/edit",
                body={"action": "list"},
            )
            self.assertIn(post_res.status, (400, 404))

    def test_t2_f11_02_edit_frames_out_of_range_index_and_corrupt_replace_rejected(self) -> None:
        """T2-F11-02: Out-of-range --index and corrupt replacement PNG fail without corrupting timeline."""
        pid = _unique_id("t2_f11_idx")
        proj_dir = self._create_video_project(pid, frames=3)
        tl_before = self._load_timeline(proj_dir)
        tl_hash_before = harness.sha256_file(proj_dir / "timeline.json")

        bad_del = harness.run_cli(["edit-frames", "--project", pid, "--action", "delete", "--index", "999"])
        _assert_clean_cli_rejection(self, bad_del, "edit-frames delete out-of-range index")

        tmp_dir = self._create_temp_dir()
        corrupt_png = tmp_dir / "corrupt.png"
        corrupt_png.write_bytes(b"NOT_A_VALID_PNG_STREAM_123456")
        first_idx = tl_before["frames"][0]["index"]
        bad_rep = harness.run_cli(
            [
                "edit-frames",
                "--project",
                pid,
                "--action",
                "replace",
                "--index",
                str(first_idx),
                "--src",
                str(corrupt_png),
            ]
        )
        _assert_clean_cli_rejection(self, bad_rep, "edit-frames replace with corrupt PNG")

        self.assertEqual(harness.sha256_file(proj_dir / "timeline.json"), tl_hash_before)
        self.assertEqual(len(self._load_timeline(proj_dir)["frames"]), 3)

    def test_t2_f11_03_edit_frames_invalid_reorder_permutation_rejected(self) -> None:
        """T2-F11-03: Duplicate or mismatched reorder permutations are rejected via CLI and HTTP."""
        pid = _unique_id("t2_f11_reord")
        proj_dir = self._create_video_project(pid, frames=3)
        tl_before = self._load_timeline(proj_dir)
        tl_hash_before = harness.sha256_file(proj_dir / "timeline.json")
        idx0 = tl_before["frames"][0]["index"]
        idx1 = tl_before["frames"][1]["index"]

        dup_order = f"{idx0},{idx0},{idx0}"
        res_dup = harness.run_cli(
            ["edit-frames", "--project", pid, "--action", "reorder", "--order", dup_order]
        )
        _assert_clean_cli_rejection(self, res_dup, "edit-frames reorder with duplicate indices")

        short_order = f"{idx0},{idx1}"
        res_short = harness.run_cli(
            ["edit-frames", "--project", pid, "--action", "reorder", "--order", short_order]
        )
        _assert_clean_cli_rejection(self, res_short, "edit-frames reorder with mismatched length")

        with harness.StudioServerContext() as srv:
            http_bad = harness.http_request(
                srv.base_url,
                "POST",
                f"/api/projects/{pid}/frames/edit",
                body={"action": "reorder", "order": [999, 1000, 1001]},
            )
            self.assertIn(http_bad.status, (400, 422))

        self.assertEqual(harness.sha256_file(proj_dir / "timeline.json"), tl_hash_before)

    def test_t2_f11_04_restore_tampered_zip_rejected_leaving_workspace_untouched(self) -> None:
        """T2-F11-04: SHA-256 tampered backup archive is rejected and leaves current workspace untouched."""
        backups_dir = self._register_backups_cleanup()
        pid = _unique_id("t2_f11_tamper")
        proj_dir = self._create_video_project(pid, frames=2)
        orig_tl = self._load_timeline(proj_dir)

        orig_zip = backups_dir / f"e2e_orig_{pid}.zip"
        bak_res = harness.run_cli(["backup", "--out", str(orig_zip)])
        self.assertEqual(bak_res.returncode, 0, msg=bak_res.stderr)

        # Mutate workspace to 3 frames and record mutated state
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

        # Create a valid zip container where one payload entry's bytes are tampered (breaking SHA-256)
        tampered_zip = backups_dir / f"e2e_tampered_{pid}.zip"
        tampered_one = False
        with zipfile.ZipFile(orig_zip, "r") as zin, zipfile.ZipFile(tampered_zip, "w", zipfile.ZIP_DEFLATED) as zout:
            infos = zin.infolist()
            for info in infos:
                data = zin.read(info.filename)
                lname = info.filename.lower()
                is_meta = any(tok in lname for tok in ("manifest", "checksum", "sha256"))
                if not tampered_one and not info.is_dir() and not is_meta and len(data) > 0:
                    altered = bytearray(data)
                    altered[0] ^= 0xFF
                    data = bytes(altered)
                    tampered_one = True
                zout.writestr(info.filename, data)
        self.assertTrue(tampered_one, "Expected at least one payload file to tamper inside backup zip")

        rest_cli = harness.run_cli(["restore", "--archive", str(tampered_zip)])
        _assert_clean_cli_rejection(self, rest_cli, "restore tampered backup archive")
        self.assertEqual(harness.sha256_file(proj_dir / "timeline.json"), mutated_tl_hash)
        self.assertEqual(len(self._load_timeline(proj_dir)["frames"]), 3)

        with harness.StudioServerContext() as srv:
            rest_http = harness.http_request(
                srv.base_url,
                "POST",
                "/api/ops/restore",
                body={"archive": str(tampered_zip)},
            )
            self.assertIn(rest_http.status, (400, 422))

        self.assertEqual(harness.sha256_file(proj_dir / "timeline.json"), mutated_tl_hash)

    def test_t2_f11_05_restore_missing_or_corrupt_archive_fails(self) -> None:
        """T2-F11-05: restore rejects missing archive path and non-zip garbage bytes."""
        tmp_dir = self._create_temp_dir()
        missing_zip = tmp_dir / "does_not_exist.zip"
        corrupt_zip = tmp_dir / "corrupt.zip"
        corrupt_zip.write_bytes(b"NOT_A_ZIP_ARCHIVE_0000")

        res_missing = harness.run_cli(["restore", "--archive", str(missing_zip)])
        _assert_clean_cli_rejection(self, res_missing, "restore missing archive path")

        res_corrupt = harness.run_cli(["restore", "--archive", str(corrupt_zip)])
        _assert_clean_cli_rejection(self, res_corrupt, "restore corrupt archive bytes")

        with harness.StudioServerContext() as srv:
            http_missing = harness.http_request(
                srv.base_url,
                "POST",
                "/api/ops/restore",
                body={"archive": str(missing_zip)},
            )
            self.assertIn(http_missing.status, (400, 404))

    # ------------------------------------------------------------------
    # F12: Offline Local Web Studio & Editable UI Negative Tests (5 tests)
    # ------------------------------------------------------------------

    def test_t2_f12_01_post_ui_config_invalid_schema_auto_rollbacks(self) -> None:
        """T2-F12-01: Invalid ui_layout schema returns 4xx and auto-rolls back to prior valid config."""
        with harness.StudioServerContext() as srv:
            orig_res = harness.http_request(srv.base_url, "GET", "/api/ui/config")
            self.assertEqual(orig_res.status, 200)
            orig_cfg = copy.deepcopy(orig_res.json_data)
            self.assertIsInstance(orig_cfg, dict)

            try:
                invalid_payload = {
                    "panels": "should_not_be_a_string",
                    "tabs": 12345,
                    "broken_field": True,
                }
                bad_post = harness.http_request(srv.base_url, "POST", "/api/ui/config", body=invalid_payload)
                self.assertIn(bad_post.status, (400, 422))

                after_res = harness.http_request(srv.base_url, "GET", "/api/ui/config")
                self.assertEqual(after_res.status, 200)
                self.assertEqual(after_res.json_data, orig_cfg)
            finally:
                cur = harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data
                if cur != orig_cfg:
                    harness.http_request(srv.base_url, "POST", "/api/ui/config", body=orig_cfg)

    def test_t2_f12_02_post_ui_config_malformed_json_preserves_valid_config(self) -> None:
        """T2-F12-02: Malformed JSON body on POST /api/ui/config returns 4xx and keeps valid layout."""
        with harness.StudioServerContext() as srv:
            orig_cfg = harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data
            bad_post = harness.http_request(
                srv.base_url,
                "POST",
                "/api/ui/config",
                body="{broken_json: [1, 2",
                headers={"Content-Type": "application/json"},
            )
            self.assertIn(bad_post.status, (400, 422))

            after_cfg = harness.http_request(srv.base_url, "GET", "/api/ui/config").json_data
            self.assertEqual(after_cfg, orig_cfg)

    def test_t2_f12_03_unknown_api_route_returns_404_and_keeps_server_alive(self) -> None:
        """T2-F12-03: Unknown /api/* route returns 404 without crashing the HTTP server."""
        with harness.StudioServerContext() as srv:
            res_404 = harness.http_request(srv.base_url, "GET", "/api/nonexistent_route_e2e")
            self.assertEqual(res_404.status, 404)

            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)
            self.assertEqual(health.json_data.get("status"), "ok")

    def test_t2_f12_04_path_traversal_blocked(self) -> None:
        """T2-F12-04: Path traversal requests on static routes return 400/403/404 and leak no files."""
        with harness.StudioServerContext() as srv:
            for payload in (
                "/../../etc/passwd",
                "/../studio/cli.py",
                "/%2e%2e/studio/cli.py",
                "/../PROVENANCE.md",
            ):
                res = harness.http_request(srv.base_url, "GET", payload)
                self.assertIn(res.status, (400, 403, 404), msg=f"Traversal {payload} returned {res.status}")
                body_text = res.body_bytes.decode("utf-8", errors="replace")
                self.assertNotIn("def main(", body_text)
                self.assertNotIn("PROVENANCE", body_text)

    def test_t2_f12_05_empty_body_and_wrong_content_type_handled_cleanly(self) -> None:
        """T2-F12-05: Empty body / wrong Content-Type on POST endpoints returns 4xx cleanly."""
        with harness.StudioServerContext() as srv:
            empty_gen = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/image",
                body=b"",
                headers={"Content-Type": "text/plain"},
            )
            self.assertIn(empty_gen.status, (400, 415, 422))

            wrong_ui = harness.http_request(
                srv.base_url,
                "POST",
                "/api/ui/config",
                body=b"panels=invalid",
                headers={"Content-Type": "text/plain"},
            )
            self.assertIn(wrong_ui.status, (400, 415, 422))

            health = harness.http_request(srv.base_url, "GET", "/api/health")
            self.assertEqual(health.status, 200)

    # ------------------------------------------------------------------
    # F13: Non-Coder Documentation Rubric Negative Tests (5 tests)
    # ------------------------------------------------------------------

    def test_t2_f13_01_rubric_rejects_missing_lifecycle_stages(self) -> None:
        """T2-F13-01: Synthetic docs missing backup/restore and web UI stages fail rubric evaluation."""
        tmp_dir = self._create_temp_dir()
        docs_dir, readme = _build_valid_synthetic_docs(tmp_dir)
        baseline = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertTrue(baseline["passed"], msg=baseline)

        # Strip all backup_offline and web_ui stage cues across README + chapters
        import re

        strip_patterns = [
            r"\bbackup\b",
            r"\brestore\b",
            r"sao\s+lưu",
            r"khôi\s+phục",
            r"verify-offline",
            r"ngoại\s+tuyến",
            r"\bserve\b",
            r"127\.0\.0\.1(?::\d+)?",
            r"giao\s+diện\s+web",
            r"trình\s+duyệt",
            r"ui_layout\.json",
        ]
        for p in [readme, *sorted(docs_dir.glob("*.md"))]:
            text = p.read_text(encoding="utf-8")
            for pat in strip_patterns:
                text = re.sub(pat, "cục bộ", text, flags=re.IGNORECASE)
            p.write_text(text, encoding="utf-8")

        report = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertFalse(report["passed"], msg=report)
        self.assertTrue(report["missing_stages"])
        self.assertIn("backup_offline", report["missing_stages"])
        self.assertIn("web_ui", report["missing_stages"])

    def test_t2_f13_02_rubric_rejects_jargon_without_plain_examples(self) -> None:
        """T2-F13-02: Synthetic jargon-heavy docs lacking analogies/examples fail rubric concept check."""
        tmp_dir = self._create_temp_dir()
        docs_dir, readme = _build_valid_synthetic_docs(tmp_dir)

        # Strip plain-language explanation & example cues while keeping technical words
        for p in docs_dir.glob("*.md"):
            text = p.read_text(encoding="utf-8")
            for cue in (
                "nghĩa là",
                "tức là",
                "hiểu nôm na",
                "giống như",
                "ví dụ",
                "như chìa khóa",
                "như cuốn",
                "như một",
                "14 LUFS",
                "24 FPS",
                "9:16",
                "100 MB",
                "42",
            ):
                text = text.replace(cue, "mục")
            p.write_text(text, encoding="utf-8")

        report = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertFalse(report["passed"])
        self.assertLess(report["dimension_scores"]["plain_concepts_examples"], 0.90)
        self.assertTrue(report["missing_examples"])

    def test_t2_f13_03_rubric_rejects_broken_cli_and_code_edit_antipatterns(self) -> None:
        """T2-F13-03: Synthetic docs with invented CLI/paths or Python edit instructions fail rubric."""
        tmp_dir = self._create_temp_dir()
        docs_dir, readme = _build_valid_synthetic_docs(tmp_dir)
        ch0 = docs_dir / "00_khoi_dong_va_cai_dat.md"
        orig_ch0 = ch0.read_text(encoding="utf-8")

        # Case A: invented CLI subcommand and studio subpackage
        ch0.write_text(
            orig_ch0 + "\nChạy lệnh `studio.cli nonexistent-magic` trong `studio/imaginary_pkg`.\n",
            encoding="utf-8",
        )
        rep_refs = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertFalse(rep_refs["passed"])
        self.assertGreaterEqual(len(rep_refs["invalid_references"]), 2)

        # Case B: instruct non-coder to edit Python source code
        ch0.write_text(
            orig_ch0 + "\nHãy sửa file engine.py để thay đổi thông số chạy.\n",
            encoding="utf-8",
        )
        rep_code = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertFalse(rep_code["passed"])
        self.assertTrue(rep_code["code_edit_antipatterns"])

    def test_t2_f13_04_rubric_rejects_incomplete_or_empty_docs_dir(self) -> None:
        """T2-F13-04: Synthetic docs_vi/ with fewer than 7 chapters or empty dir fails rubric."""
        tmp_dir = self._create_temp_dir()
        docs_dir, readme = _build_valid_synthetic_docs(tmp_dir)

        (docs_dir / "06_sao_luu_khoi_phuc_va_tu_dien.md").unlink()
        rep_six = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertFalse(rep_six["passed"])
        self.assertTrue(any("06_" in f for f in rep_six["failures"]))

        empty_docs = tmp_dir / "empty_docs_vi"
        empty_docs.mkdir()
        rep_empty = rubrics.evaluate_non_coder_docs(empty_docs, readme)
        self.assertFalse(rep_empty["passed"])

    def test_t2_f13_05_rubric_handles_missing_readme_and_docs_gracefully(self) -> None:
        """T2-F13-05: Missing README.md or docs_vi/ returns failed rubric dict without crashing."""
        tmp_dir = self._create_temp_dir()
        docs_dir, readme = _build_valid_synthetic_docs(tmp_dir)
        readme.unlink()

        rep_no_readme = rubrics.evaluate_non_coder_docs(docs_dir, readme)
        self.assertIsInstance(rep_no_readme, dict)
        self.assertFalse(rep_no_readme["passed"])
        self.assertTrue(any("README" in f for f in rep_no_readme["failures"]))

        rep_both_missing = rubrics.evaluate_non_coder_docs(
            tmp_dir / "nonexistent_docs",
            tmp_dir / "nonexistent_README.md",
        )
        self.assertIsInstance(rep_both_missing, dict)
        self.assertFalse(rep_both_missing["passed"])
        self.assertGreaterEqual(len(rep_both_missing["failures"]), 2)


if __name__ == "__main__":
    unittest.main()
