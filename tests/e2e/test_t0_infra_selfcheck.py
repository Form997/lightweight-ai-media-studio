"""Tier 0 opaque-box self-checks for E2E harness and rubric evaluators (zero studio/ dependency)."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error
import wave
import zlib

from tests.e2e import harness, rubrics


def _build_custom_filter_png(width: int, height: int, filter_type: int, color_type: int = 2) -> bytes:
    """Build a valid PNG using specified filter type (1..4) and color_type (0, 2, 3, 6)."""
    plte_chunk = b""
    if color_type == 3:
        channels = 1
        palette = bytes([10, 20, 30, 200, 100, 50, 40, 180, 90, 240, 240, 240])
        plte_chunk = harness._png_chunk(b"PLTE", palette)
    elif color_type == 0:
        channels = 1
    elif color_type == 6:
        channels = 4
    else:
        channels = 3

    raw_pixels = []
    for y in range(height):
        row = bytearray()
        for x in range(width):
            if color_type == 3:
                row.append((x + y) % 4)
            elif color_type == 0:
                row.append((x * 37 + y * 19) & 0xFF)
            elif color_type == 6:
                row.extend(((x * 31) & 0xFF, (y * 41) & 0xFF, ((x + y) * 17) & 0xFF, 255))
            else:
                row.extend(((x * 31) & 0xFF, (y * 41) & 0xFF, ((x + y) * 17) & 0xFF))
        raw_pixels.append(bytes(row))

    stride = width * channels
    bpp = channels
    encoded_rows = bytearray()
    prev = bytes(stride)
    for y in range(height):
        cur = raw_pixels[y]
        encoded_rows.append(filter_type)
        for i in range(stride):
            left = cur[i - bpp] if i >= bpp else 0
            up = prev[i]
            up_left = prev[i - bpp] if i >= bpp else 0
            if filter_type == 0:
                pred = 0
            elif filter_type == 1:
                pred = left
            elif filter_type == 2:
                pred = up
            elif filter_type == 3:
                pred = (left + up) >> 1
            elif filter_type == 4:
                pred = harness._paeth_predictor(left, up, up_left)
            else:
                raise ValueError(filter_type)
            encoded_rows.append((cur[i] - pred) & 0xFF)
        prev = cur

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    idat = zlib.compress(bytes(encoded_rows))
    return (
        harness.PNG_SIG
        + harness._png_chunk(b"IHDR", ihdr)
        + plte_chunk
        + harness._png_chunk(b"IDAT", idat)
        + harness._png_chunk(b"IEND", b"")
    )


def _write_24bit_wav(path: Path, sample_rate: int = 48000, duration_sec: float = 0.5) -> Path:
    import math

    nframes = int(sample_rate * duration_sec)
    buf = bytearray()
    for i in range(nframes):
        v = int(round(0.25 * 8388607 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)))
        buf.extend(v.to_bytes(3, "little", signed=True))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(3)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))
    return path


def _make_valid_vietnamese_docs(base: Path) -> tuple[Path, Path]:
    docs_dir = base / "docs_vi"
    docs_dir.mkdir(parents=True, exist_ok=True)
    readme = base / "README.md"

    readme.write_text(
        "# Studio Đa Phương Tiện Ngoại Tuyến (~100 MB)\n\n"
        "Đây là hướng dẫn nhanh cho người không biết lập trình. "
        "Hệ thống chạy hoàn toàn ngoại tuyến (offline) tại địa chỉ `http://127.0.0.1:8000` "
        "và có bộ công cụ kiểm tra `sources/manifest.json`, `weights/active_manifest.json`, "
        "`weights/registry.json`, `weights/comparison_log.json`, thư mục `backups/` và `docs_vi/`.\n\n"
        "Bạn chỉ cần làm theo các bước bên dưới, tuyệt đối không cần sửa mã nguồn Python.\n",
        encoding="utf-8",
    )

    chapters = {
        "00_khoi_dong_va_cai_dat.md": (
            "# Phần 0: Khởi động và cài đặt ban đầu (~100 MB)\n\n"
            "## Khái niệm cơ bản\n"
            "- **Weights (trọng số)** nghĩa là bộ nhớ đã học của mô hình, giống như cuốn sổ tay ghi công thức vẽ tranh và tạo nhạc của họa sĩ; ví dụ tổng dung lượng khoảng 100 MB để vừa vặn trên máy tính cấu hình nhẹ.\n"
            "- **Offline (ngoại tuyến)** tức là chạy không cần mạng Internet, giống như đọc sách đã tải sẵn về máy tính; ví dụ khi rút dây mạng bạn vẫn mở giao diện web bình thường.\n\n"
            "## Các bước thực hiện\n"
            "Bước 1. Mở PowerShell và chạy tệp `scripts/bootstrap.ps1` để tạo môi trường `.venv`.\n"
            "Bước 2. Chạy lệnh kiểm tra ngoại tuyến: `.venv\\Scripts\\python.exe -m studio.cli verify-offline`.\n"
            "Bước 3. Nhấn nút Kiểm tra ngoại tuyến hoặc xem báo cáo trạng thái.\n"
            + ("Hướng dẫn chi tiết cho người mới bắt đầu sử dụng máy tính cấu hình nhẹ một cách an toàn và dễ hiểu.\n" * 18)
        ),
        "01_chuan_bi_nguon_hop_phap.md": (
            "# Phần 1: Chuẩn bị nguồn dữ liệu hợp pháp\n\n"
            "## Khái niệm cơ bản\n"
            "- **Manifest** nghĩa là bảng kê khai danh sách nguồn dữ liệu, giống như danh mục hàng hóa có ghi rõ xuất xứ; ví dụ tệp `sources/manifest.json` liệt kê từng ảnh và bản nhạc.\n"
            "- **License (giấy phép)** tức là quy định pháp lý cho phép sử dụng dữ liệu, hiểu nôm na như giấy thông hành hợp lệ; ví dụ các giấy phép mở `CC0` hoặc `CC-BY`.\n"
            "- **SHA-256** nghĩa là dấu vân tay điện tử của tệp, giống như mã vạch duy nhất không thể giả mạo; ví dụ chuỗi 64 ký tự kiểm chứng tệp ảnh không bị sửa đổi.\n\n"
            "## Các bước thực hiện\n"
            "Bước 4. Kiểm tra nguồn hợp pháp bằng lệnh `python -m studio.cli verify-sources --manifest sources/manifest.json --offline`.\n"
            "Bước 5. Kiểm tra mã sạch bằng lệnh `python -m studio.cli check-originality --src studio/`.\n"
            "Bước 6. Chuẩn bị dữ liệu sạch bằng lệnh `python -m studio.cli prepare-data --manifest sources/manifest.json --out data/processed/v1`.\n"
            + ("Mọi nguồn dữ liệu đều được kiểm tra giấy phép rõ ràng trước khi đưa vào sử dụng thực tế.\n" * 18)
        ),
        "02_huan_luyen_lai_tu_dau.md": (
            "# Phần 2: Huấn luyện lại trọng số từ đầu\n\n"
            "## Khái niệm cơ bản\n"
            "- **Epoch** nghĩa là một vòng học trọn vẹn qua toàn bộ bộ dữ liệu, giống như đọc hết một lượt quyển sách giáo khoa; ví dụ đặt 2 epoch để mô hình học 2 lượt.\n"
            "- **Seed** tức là con số khởi tạo ngẫu nhiên cố định, như chìa khóa mở đúng một kết quả lặp lại; ví dụ nhập seed 42 sẽ luôn tạo ra cùng bộ trọng số.\n\n"
            "## Các bước thực hiện\n"
            "Bước 7. Chạy lệnh `python -m studio.cli train-scratch --data data/processed/v1 --modules all --seed 42 --epochs 1 --out-version v2`.\n"
            "Bước 8. Kiểm tra giới hạn dung lượng bằng `python -m studio.cli audit-weights --weights-dir weights/active` và đối chiếu `weights/registry.json` cùng `weights/comparison_log.json`.\n"
            + ("Quy trình huấn luyện lại từ đầu giúp cập nhật phiên bản mới mà không phụ thuộc trọng số ẩn.\n" * 18)
        ),
        "03_tao_anh_video_va_am_nhac.md": (
            "# Phần 3: Nhập và tạo sinh ảnh, video, âm nhạc\n\n"
            "## Khái niệm cơ bản\n"
            "- **FPS** nghĩa là số khung hình hiển thị trong một giây, giống như số trang lật của quyển sách hoạt hình; ví dụ 24 FPS giúp chuyển động mượt mà.\n"
            "- **LUFS** tức là đơn vị đo độ to trung bình của âm thanh theo cảm nhận tai người, dùng để cân bằng âm lượng; ví dụ chuẩn mạng xã hội là -14 LUFS.\n\n"
            "## Các bước thực hiện\n"
            "Bước 9. Để tạo sinh hoặc nhập ảnh, chạy `python -m studio.cli run-image --mode generate --prompt \"nhan vat\" --out outputs`.\n"
            "Bước 10. Để tạo video đồng nhất nhân vật với phong cảnh gần hoặc xa, chạy `python -m studio.cli run-video --mode generate --scenery near --project demo --out outputs`.\n"
            "Bước 11. Để tạo hoặc xử lý âm nhạc, chạy `python -m studio.cli run-music --mode generate --bpm 90 --duration-sec 2 --preset audio_master --out outputs`.\n"
            + ("Hệ thống kép cho phép bạn vừa nhập tệp có sẵn vừa tạo sinh nội dung mới hoàn toàn ngoại tuyến.\n" * 18)
        ),
        "04_chinh_khung_hinh_va_mang_xa_hoi.md": (
            "# Phần 4: Chỉnh sửa khung hình và xuất mạng xã hội\n\n"
            "## Khái niệm cơ bản\n"
            "- **Preset (tỉ lệ)** nghĩa là kích thước khung hình chuẩn cho từng nền tảng mạng xã hội, giống như khung ảnh có sẵn cỡ; ví dụ `9:16` cho video dọc hoặc `16:9` cho màn hình ngang.\n\n"
            "## Các bước thực hiện\n"
            "Bước 12. Xem danh sách khung hình trong `timeline.json` bằng lệnh `python -m studio.cli edit-frames --project demo --action list`.\n"
            "Bước 13. Chỉnh sửa khung hình (nhân bản, thay thế, sắp xếp lại) và xuất theo tỉ lệ `9:16`, `1:1`, `4:5` hoặc `16:9`.\n"
            + ("Mỗi khung hình được lưu cẩn thận kèm mã kiểm tra toàn vẹn để tránh hư hỏng dữ liệu.\n" * 18)
        ),
        "05_giao_dien_web_ngoai_tuyen.md": (
            "# Phần 5: Sử dụng và tùy chỉnh giao diện web ngoại tuyến\n\n"
            "Bước 14. Khởi động máy chủ cục bộ bằng lệnh `python -m studio.cli serve --host 127.0.0.1 --port 8000`.\n"
            "Bước 15. Mở trình duyệt truy cập `http://127.0.0.1:8000`, chọn tab cần dùng và nhấn nút lưu bố cục `ui_layout.json`.\n"
            "Lưu ý: Bạn không cần sửa tệp `.py` nào, mọi thao tác đều thực hiện qua giao diện web an toàn.\n"
            + ("Giao diện web không dùng liên kết ngoài, bảo đảm vận hành trơn tru khi ngắt mạng hoàn toàn.\n" * 18)
        ),
        "06_sao_luu_khoi_phuc_va_tu_dien.md": (
            "# Phần 6: Sao lưu, khôi phục và từ điển giải thích\n\n"
            "Bước 16. Chạy lệnh sao lưu toàn bộ dữ liệu: `python -m studio.cli backup --out backups/backup_hom_nay.zip`.\n"
            "Bước 17. Khi cần khôi phục an toàn, chạy `python -m studio.cli restore --archive backups/backup_hom_nay.zip`.\n"
            "Hệ thống tự động tạo bản chụp dự phòng trước khi khôi phục để bảo vệ dữ liệu hiện tại.\n"
            + ("Bảng tổng hợp và hướng dẫn xử lý sự cố giúp người dùng phổ thông tự tin vận hành lâu dài.\n" * 18)
        ),
    }

    for fname, content in chapters.items():
        (docs_dir / fname).write_text(content, encoding="utf-8")

    return docs_dir, readme


class TestTier0InfraSelfCheck(unittest.TestCase):
    def test_offline_env_and_workdir_helpers(self) -> None:
        env = harness.build_offline_env(extra={"CUSTOM_FLAG": "42"})
        self.assertEqual(env["OFFLINE_MODE"], "1")
        self.assertEqual(env["HTTP_PROXY"], "")
        self.assertEqual(env["HTTPS_PROXY"], "")
        self.assertEqual(env["CUSTOM_FLAG"], "42")
        self.assertIn(str(harness.REPO_ROOT), env["PYTHONPATH"])

        stub = Path(r"C:\Users\demo\AppData\Local\Microsoft\WindowsApps\python.exe")
        self.assertTrue(harness._is_windowsapps_stub(stub))

        with tempfile.TemporaryDirectory() as tmp:
            workdir = harness.make_isolated_workdir(Path(tmp), seed_fixtures=True)
            self.assertTrue((workdir / "inputs" / "char_a.png").is_file())
            self.assertTrue((workdir / "inputs" / "sample.wav").is_file())
            self.assertGreater(harness.measure_dir_bytes(workdir), 500)

    def test_png_validators_positive_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            solid_p = harness.make_synthetic_png(tdir / "solid.png", 32, 32, rgb=(10, 20, 30), pattern="solid")
            char_a_p = harness.make_synthetic_png(tdir / "ca.png", 64, 64, pattern="character_a")

            s_info = harness.validate_png_file(solid_p)
            self.assertTrue(s_info["valid"])
            self.assertTrue(s_info["is_solid"])
            self.assertEqual((s_info["width"], s_info["height"]), (32, 32))

            c_info = harness.validate_png_file(char_a_p)
            self.assertTrue(c_info["valid"])
            self.assertFalse(c_info["is_solid"])
            self.assertGreater(c_info["edge_energy"], 0.01)

            # Verify PNG filters 1..4 and color_types 0, 2, 3, 6
            for ftype in (1, 2, 3, 4):
                fp = tdir / f"filter_{ftype}.png"
                fp.write_bytes(_build_custom_filter_png(16, 16, ftype, color_type=2))
                info = harness.validate_png_file(fp)
                self.assertTrue(info["valid"], msg=f"filter {ftype} failed: {info}")

            for ctype in (0, 3, 6):
                cp = tdir / f"ctype_{ctype}.png"
                cp.write_bytes(_build_custom_filter_png(16, 16, 1, color_type=ctype))
                info = harness.validate_png_file(cp)
                self.assertTrue(info["valid"], msg=f"color_type {ctype} failed: {info}")

    def test_png_validators_negative_corrupt_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            missing = harness.validate_png_file(tdir / "nonexistent.png")
            self.assertFalse(missing["valid"])

            bad_sig = tdir / "bad_sig.png"
            bad_sig.write_bytes(b"NOTAPNG" + b"\x00" * 40)
            self.assertFalse(harness.validate_png_file(bad_sig)["valid"])

            good = tdir / "good.png"
            harness.make_synthetic_png(good, 32, 32, pattern="near")
            raw = bytearray(good.read_bytes())
            raw[-5] ^= 0xFF  # corrupt IEND CRC
            bad_crc = tdir / "bad_crc.png"
            bad_crc.write_bytes(bytes(raw))
            res_crc = harness.validate_png_file(bad_crc)
            self.assertFalse(res_crc["valid"])
            self.assertIn("CRC32", res_crc["error"] or "")

    def test_wav_validator_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            tone_16k = harness.make_synthetic_wav(tdir / "tone16.wav", duration_sec=0.5, sample_rate=16000, amplitude=0.3)
            info16 = harness.validate_wav_file(tone_16k, min_duration_sec=0.4, expected_sample_rate=16000)
            self.assertTrue(info16["valid"])
            self.assertTrue(info16["non_silent"])
            self.assertFalse(info16["clipped"])
            self.assertAlmostEqual(info16["duration_sec"], 0.5, places=2)

            tone_24bit = _write_24bit_wav(tdir / "tone24.wav", sample_rate=48000, duration_sec=0.5)
            info24 = harness.validate_wav_file(tone_24bit, expected_sample_rate=48000)
            self.assertTrue(info24["valid"])
            self.assertEqual(info24["sample_width"], 3)
            self.assertTrue(info24["non_silent"])
            self.assertGreater(info24["approx_lufs"], -30.0)

            silent = harness.make_synthetic_wav(tdir / "silent.wav", duration_sec=0.5, amplitude=0.0)
            info_silent = harness.validate_wav_file(silent)
            self.assertTrue(info_silent["valid"])
            self.assertFalse(info_silent["non_silent"])

            clipped = harness.make_synthetic_wav(tdir / "clipped.wav", duration_sec=0.5, amplitude=1.0)
            info_clip = harness.validate_wav_file(clipped)
            self.assertTrue(info_clip["valid"])
            self.assertTrue(info_clip["clipped"])

            mismatch = harness.validate_wav_file(tone_16k, expected_sample_rate=44100)
            self.assertFalse(mismatch["valid"])

            corrupt = tdir / "corrupt.wav"
            corrupt.write_bytes(b"FAKEWAVBYTES12345")
            self.assertFalse(harness.validate_wav_file(corrupt)["valid"])

    def test_zero_cdn_ui_asset_checker(self) -> None:
        safe_html = (
            '<!doctype html><html><head>'
            '<link rel="stylesheet" href="./styles.css">'
            '</head><body>'
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"></svg>'
            '<script src="./app.js"></script>'
            '<script>fetch("http://127.0.0.1:8000/api/health");</script>'
            '</body></html>'
        )
        harness.assert_no_external_urls(safe_html)

        bad_cdn_html = '<script src="https://cdn.jsdelivr.net/npm/vue@3"></script>'
        with self.assertRaises(AssertionError):
            harness.assert_no_external_urls(bad_cdn_html)

        bad_proto_rel = '<link rel="stylesheet" href="//fonts.googleapis.com/css?family=Roboto">'
        self.assertTrue(len(harness.find_external_urls(bad_proto_rel)) == 1)

        with tempfile.TemporaryDirectory() as tmp:
            ui_dir = Path(tmp)
            (ui_dir / "index.html").write_text(safe_html, encoding="utf-8")
            (ui_dir / "styles.css").write_text("body { color: #111; }", encoding="utf-8")
            (ui_dir / "app.js").write_text("console.log('offline');", encoding="utf-8")
            scan_ok = harness.scan_ui_offline_assets(ui_dir)
            self.assertTrue(scan_ok["passed"])

            (ui_dir / "styles.css").unlink()
            scan_missing = harness.scan_ui_offline_assets(ui_dir)
            self.assertFalse(scan_missing["passed"])
            self.assertTrue(scan_missing["missing_local_refs"])

    def test_character_consistency_rubric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            a1 = harness.make_synthetic_png(tdir / "a1.png", 64, 64, rgb=(40, 120, 200), pattern="character_a")
            a2 = harness.make_synthetic_png(tdir / "a2.png", 64, 64, rgb=(55, 120, 200), pattern="character_a")
            b1 = harness.make_synthetic_png(tdir / "b1.png", 64, 64, pattern="character_b")
            solid = harness.make_synthetic_png(tdir / "solid.png", 64, 64, rgb=(0, 0, 0), pattern="solid")

            ok = rubrics.evaluate_character_consistency([a1, a2], diff_char_frames=[b1])
            self.assertTrue(ok["passed"], msg=ok)
            self.assertGreaterEqual(ok["identity_separation"], 0.05)

            fail_single = rubrics.evaluate_character_consistency([a1])
            self.assertFalse(fail_single["passed"])

            fail_solid = rubrics.evaluate_character_consistency([a1, solid])
            self.assertFalse(fail_solid["passed"])

            fail_mixed = rubrics.evaluate_character_consistency([a1, b1])
            self.assertFalse(fail_mixed["passed"])

            fail_no_sep = rubrics.evaluate_character_consistency([a1, a2], diff_char_frames=[a1])
            self.assertFalse(fail_no_sep["passed"])

    def test_scenery_mode_rubric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            near = harness.make_synthetic_png(tdir / "near.png", 64, 64, pattern="near")
            far = harness.make_synthetic_png(tdir / "far.png", 64, 64, pattern="far")
            custom = harness.make_synthetic_png(tdir / "custom.png", 64, 64, pattern="custom")
            solid = harness.make_synthetic_png(tdir / "solid.png", 64, 64, pattern="solid")

            comp_ok = rubrics.evaluate_scenery_mode([near], [far], [custom])
            self.assertTrue(comp_ok["passed"], msg=comp_ok)
            self.assertGreaterEqual(comp_ok["near_vs_far_distance"], 0.12)
            self.assertTrue(comp_ok["custom_distinct"])

            self.assertTrue(rubrics.evaluate_scenery_mode([near], "near")["passed"])
            self.assertTrue(rubrics.evaluate_scenery_mode([far], mode="far")["passed"])
            self.assertTrue(rubrics.evaluate_scenery_mode([custom], "custom")["passed"])

            # Negative: near == far
            same_fail = rubrics.evaluate_scenery_mode([near], [near])
            self.assertFalse(same_fail["passed"])

            # Negative: solid rejected
            solid_fail = rubrics.evaluate_scenery_mode([solid], "near")
            self.assertFalse(solid_fail["passed"])

            # Negative: far frame fails near mode check
            wrong_mode = rubrics.evaluate_scenery_mode([far], "near")
            self.assertFalse(wrong_mode["passed"])

    def test_non_coder_docs_rubric_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            docs_dir, readme = _make_valid_vietnamese_docs(tdir)
            ok = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertTrue(ok["passed"], msg=ok)
            self.assertGreaterEqual(ok["overall_score"], 0.85)

            # Negative 1: broken CLI command
            ch0 = docs_dir / "00_khoi_dong_va_cai_dat.md"
            orig_ch0 = ch0.read_text(encoding="utf-8")
            ch0.write_text(orig_ch0 + "\nChạy lệnh `studio.cli fly-to-mars`.\n", encoding="utf-8")
            bad_cmd = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertFalse(bad_cmd["passed"])
            self.assertTrue(bad_cmd["invalid_references"])

            # Negative 2: instruct user to edit .py code
            ch0.write_text(orig_ch0 + "\nHãy sửa file logic.py để đổi cấu hình.\n", encoding="utf-8")
            bad_code_edit = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertFalse(bad_code_edit["passed"])
            self.assertTrue(bad_code_edit["code_edit_antipatterns"])

            # Negative 3: missing chapter (< 7 chapters)
            ch0.unlink()
            bad_missing_ch = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertFalse(bad_missing_ch["passed"])

            # Negative 4: missing README handled gracefully without crash
            readme.unlink()
            bad_no_readme = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertFalse(bad_no_readme["passed"])

    def test_server_context_uses_tempfiles_and_cleans_up_on_failure(self) -> None:
        captured: dict[str, object] = {}

        class _FakeProc:
            def __init__(self, stdout_f, stderr_f, early_exit: bool = True) -> None:
                self.stdout = None
                self.stderr = None
                self.returncode = 1 if early_exit else 0
                self._early_exit = early_exit
                self.terminated = False
                stdout_f.write("boot stdout\n")
                stdout_f.flush()
                stderr_f.write("boot stderr\n")
                stderr_f.flush()

            def poll(self):
                return self.returncode if self._early_exit else None

            def wait(self, timeout=None):
                return self.returncode

            def terminate(self):
                self.terminated = True
                self.returncode = 0

            def kill(self):
                self.returncode = -9

        def _fake_popen_early(cmd, **kwargs):
            captured["stdout"] = kwargs["stdout"]
            captured["stderr"] = kwargs["stderr"]
            return _FakeProc(kwargs["stdout"], kwargs["stderr"], early_exit=True)

        with (
            mock.patch.object(harness, "find_python_executable", return_value="python"),
            mock.patch.object(subprocess, "Popen", side_effect=_fake_popen_early),
        ):
            ctx = harness.StudioServerContext(startup_timeout=1.0)
            with self.assertRaises(RuntimeError) as cm:
                ctx.__enter__()
            self.assertIn("boot stdout", str(cm.exception))
            self.assertIn("boot stderr", str(cm.exception))
            self.assertNotEqual(captured["stdout"], subprocess.PIPE)
            self.assertNotEqual(captured["stderr"], subprocess.PIPE)
            self.assertTrue(captured["stdout"].closed)
            self.assertTrue(captured["stderr"].closed)

        # Interrupt during health polling still terminates proc and closes tempfiles
        captured2: dict[str, object] = {}

        def _fake_popen_alive(cmd, **kwargs):
            captured2["stdout"] = kwargs["stdout"]
            captured2["stderr"] = kwargs["stderr"]
            proc = _FakeProc(kwargs["stdout"], kwargs["stderr"], early_exit=False)
            captured2["proc"] = proc
            return proc

        with (
            mock.patch.object(harness, "find_python_executable", return_value="python"),
            mock.patch.object(subprocess, "Popen", side_effect=_fake_popen_alive),
            mock.patch.object(harness, "http_request", side_effect=KeyboardInterrupt()),
        ):
            ctx2 = harness.StudioServerContext(startup_timeout=1.0)
            with self.assertRaises(KeyboardInterrupt):
                ctx2.__enter__()
            self.assertTrue(captured2["proc"].terminated)
            self.assertTrue(captured2["stdout"].closed)
            self.assertTrue(captured2["stderr"].closed)

    def test_zero_cdn_regression_comments_fetch_srcset_userinfo(self) -> None:
        self.assertEqual(harness.find_external_urls("/* from //comment */"), [])
        self.assertEqual(harness.find_external_urls("/* url //note */"), [])
        self.assertEqual(
            harness.find_external_urls('fetch("//cdn.example.com/x")'),
            ["//cdn.example.com/x"],
        )
        self.assertEqual(
            harness.find_external_urls('new WebSocket("//cdn.example.com/ws")'),
            ["//cdn.example.com/ws"],
        )
        self.assertEqual(
            harness.find_external_urls('<img srcset="//cdn.example.com/a.png 2x">'),
            ["//cdn.example.com/a.png"],
        )
        self.assertEqual(
            harness.find_external_urls('<img srcset="./local.png 1x, //cdn.example.com/b.png 2x">'),
            ["//cdn.example.com/b.png"],
        )
        self.assertEqual(
            harness.find_external_urls('import "//cdn.example.com/mod.js"'),
            ["//cdn.example.com/mod.js"],
        )
        self.assertEqual(
            harness.find_external_urls('import x from "//cdn.example.com/mod.js"'),
            ["//cdn.example.com/mod.js"],
        )
        self.assertEqual(
            harness.find_external_urls("http://localhost:80@evil.com/"),
            ["http://localhost:80@evil.com/"],
        )
        self.assertEqual(harness.find_external_urls('fetch("//127.0.0.1:8000/api/health")'), [])

    def test_non_coder_docs_regression_vietnamese_prose_and_trailing_dot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            docs_dir, readme = _make_valid_vietnamese_docs(tdir)
            ch0 = docs_dir / "00_khoi_dong_va_cai_dat.md"
            orig_ch0 = ch0.read_text(encoding="utf-8")

            ch0.write_text(
                orig_ch0
                + "\nXem trong studio/ui.\nXem tệp studio/cli.py.\nChạy studio.cli trong PowerShell.\n",
                encoding="utf-8",
            )
            ok = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertTrue(ok["passed"], msg=ok)
            self.assertEqual(ok["invalid_references"], [])

            ch0.write_text(orig_ch0 + "\nXem trong studio/nonexistent_pkg.\n", encoding="utf-8")
            bad_pkg = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertFalse(bad_pkg["passed"])
            self.assertIn("unknown studio/ path: studio/nonexistent_pkg", bad_pkg["invalid_references"])

            ch0.write_text(orig_ch0 + "\nChạy python -m studio.cli fly-to-mars.\n", encoding="utf-8")
            bad_cli = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertFalse(bad_cli["passed"])
            self.assertIn("unknown CLI subcommand: fly-to-mars", bad_cli["invalid_references"])

    def test_http_error_closed_and_png_indexed_bitdepth_rejected(self) -> None:
        err = urllib.error.HTTPError(
            url="http://127.0.0.1:8000/api/bad",
            code=400,
            msg="Bad Request",
            hdrs={"Content-Type": "application/json"},
            fp=io.BytesIO(b'{"error":"bad"}'),
        )
        with (
            mock.patch.object(err, "close", wraps=err.close) as close_spy,
            mock.patch("urllib.request.build_opener") as mock_opener,
        ):
            mock_opener.return_value.open.side_effect = err
            res = harness.http_request("http://127.0.0.1:8000", "GET", "/api/bad")
            self.assertEqual(res.status, 400)
            self.assertEqual(res.json_data, {"error": "bad"})
            close_spy.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            bad_png = Path(tmp) / "bad_idx_16.png"
            ihdr = struct.pack(">IIBBBBB", 4, 4, 16, 3, 0, 0, 0)
            plte = bytes([0, 0, 0, 255, 255, 255])
            idat = zlib.compress(b"\x00" * (4 * (1 + 4)))
            bad_png.write_bytes(
                harness.PNG_SIG
                + harness._png_chunk(b"IHDR", ihdr)
                + harness._png_chunk(b"PLTE", plte)
                + harness._png_chunk(b"IDAT", idat)
                + harness._png_chunk(b"IEND", b"")
            )
            info = harness.validate_png_file(bad_png)
            self.assertFalse(info["valid"])
            self.assertIn("bit_depth", info["error"] or "")

    def test_scenery_comparative_enforces_single_mode_sanity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            far = harness.make_synthetic_png(tdir / "far.png", 64, 64, pattern="far")
            # Frame with border stripe (non-solid, edge_energy > 0.005) but flat center (center_edge_density == 0)
            buf = bytearray(64 * 64 * 3)
            for y in range(64):
                for x in range(64):
                    idx = (y * 64 + x) * 3
                    if y < 6 or y >= 58:
                        r, g, b = (20, 20, 20) if ((x + y) % 2 == 0) else (240, 240, 240)
                    else:
                        r, g, b = (210, 120, 70)
                    buf[idx : idx + 3] = bytes((r, g, b))
            flat_center_near = tdir / "flat_center_near.png"
            flat_center_near.write_bytes(harness.encode_rgb_png(64, 64, bytes(buf)))

            res = rubrics.evaluate_scenery_mode([flat_center_near], [far])
            self.assertFalse(res["passed"])
            self.assertTrue(any("Near scenery lacks" in f for f in res["failures"]), msg=res)

    def test_zero_cdn_unquoted_attrs_and_backtick_template_literals(self) -> None:
        self.assertEqual(
            harness.find_external_urls("<script src=//cdn.x/a.js></script>"),
            ["//cdn.x/a.js"],
        )
        self.assertEqual(
            harness.find_external_urls("<link rel=stylesheet href=//cdn.x/a.css>"),
            ["//cdn.x/a.css"],
        )
        self.assertEqual(
            harness.find_external_urls("fetch(`//cdn.x/a`)"),
            ["//cdn.x/a"],
        )
        self.assertEqual(
            harness.find_external_urls("new WebSocket(`//cdn.x/ws`)"),
            ["//cdn.x/ws"],
        )
        with self.assertRaises(AssertionError):
            harness.assert_no_external_urls("<script src=//cdn.x/a.js></script>")
        with self.assertRaises(AssertionError):
            harness.assert_no_external_urls("fetch(`//cdn.x/a`)")
        self.assertEqual(harness.find_external_urls("/* from //comment */"), [])
        self.assertEqual(harness.find_external_urls("fetch(`//127.0.0.1:8000/api/health`)"), [])

    def test_scenery_single_mode_rejects_uniform_noise(self) -> None:
        import random

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rng = random.Random(42)
            noise_bytes = bytes(rng.randint(0, 255) for _ in range(64 * 64 * 3))
            noise_p = tdir / "noise.png"
            noise_p.write_bytes(harness.encode_rgb_png(64, 64, noise_bytes))

            near_res = rubrics.evaluate_scenery_mode([noise_p], mode="near")
            self.assertFalse(near_res["passed"], msg=near_res)
            self.assertTrue(any("Near scenery lacks" in f for f in near_res["failures"]), msg=near_res)

            far_res = rubrics.evaluate_scenery_mode([noise_p], mode="far")
            self.assertFalse(far_res["passed"], msg=far_res)
            self.assertTrue(any("Far scenery lacks" in f for f in far_res["failures"]), msg=far_res)

    def test_non_coder_docs_hardened_code_edit_and_slop_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            docs_dir, readme = _make_valid_vietnamese_docs(tdir)
            ch0 = docs_dir / "00_khoi_dong_va_cai_dat.md"
            orig_ch0 = ch0.read_text(encoding="utf-8")

            # Subtle Vietnamese edit instructions targeting .py / studio/
            for bad_line in (
                "Bước 99. Mở studio/cli.py bằng Notepad và chỉnh sửa dòng 10.",
                "Bạn hãy chỉnh sửa tệp trong studio/core để đổi cấu hình.",
                "Bạn hãy sửa code trong app.py khi cần.",
            ):
                ch0.write_text(orig_ch0 + f"\n{bad_line}\n", encoding="utf-8")
                res = rubrics.evaluate_non_coder_docs(docs_dir, readme)
                self.assertFalse(res["passed"], msg=f"Should reject: {bad_line} -> {res}")
                self.assertTrue(res["code_edit_antipatterns"], msg=f"Empty antipatterns for: {bad_line}")

            # Stripping chapter 02 fails retrain stage even if README retains registry/comparison_log
            ch0.write_text(orig_ch0, encoding="utf-8")
            ch2 = docs_dir / "02_huan_luyen_lai_tu_dau.md"
            ch2.write_text(
                "# Phần 2: Ghi chú chung\n\n"
                + ("Nội dung hướng dẫn sử dụng cơ bản bằng tiếng Việt rõ ràng và dễ hiểu.\n" * 25),
                encoding="utf-8",
            )
            res_missing_stage = rubrics.evaluate_non_coder_docs(docs_dir, readme)
            self.assertFalse(res_missing_stage["passed"], msg=res_missing_stage)
            self.assertIn("retrain", res_missing_stage["missing_stages"])

        # Keyword-stuffed slop with crammed glossary, single-line stage keywords, repeated trivial step, and filler
        with tempfile.TemporaryDirectory() as tmp2:
            slop_dir = Path(tmp2)
            slop_docs = slop_dir / "docs_vi"
            slop_docs.mkdir(parents=True, exist_ok=True)
            slop_readme = slop_dir / "README.md"
            slop_readme.write_text(
                "# Hướng dẫn nhanh\n\n"
                "Dùng sources/manifest.json weights/active_manifest.json weights/registry.json "
                "weights/comparison_log.json backups/ docs_vi/ với studio.cli và nút bấm.\n",
                encoding="utf-8",
            )
            crammed_glossary = (
                "Weights trọng số, epoch, seed, fps, lufs, sha-256, manifest, license, "
                "offline ngoại tuyến, preset tỉ lệ nghĩa là các khái niệm cơ bản, ví dụ 100 MB.\n"
            )
            crammed_stages = (
                "bootstrap.ps1 .venv cài đặt 100 MB manifest.json verify-sources check-originality giấy phép "
                "prepare-data train-scratch huấn luyện lại registry.json comparison_log.json "
                "run-image run-video run-music nhập tạo sinh đồng nhất nhân vật phong cảnh "
                "edit-frames timeline.json khung hình 9:16 backup restore sao lưu khôi phục verify-offline ngoại tuyến "
                "serve 127.0.0.1 giao diện web ui_layout.json.\n"
            )
            repeated_steps = "Bước 1. Làm tiếp đi.\n" * 12
            filler = "Đây là câu văn tiếng Việt lặp đi lặp lại nhiều lần để tăng số từ trong tài liệu.\n" * 22
            for idx in range(7):
                body = f"# Chương {idx}\n\n" + (crammed_glossary + crammed_stages + repeated_steps if idx == 0 else "") + filler
                (slop_docs / f"0{idx}_slop.md").write_text(body, encoding="utf-8")

            slop_res = rubrics.evaluate_non_coder_docs(slop_docs, slop_readme)
            self.assertFalse(slop_res["passed"], msg=slop_res)
            self.assertTrue(len(slop_res["failures"]) >= 3, msg=slop_res)


if __name__ == "__main__":
    unittest.main()
