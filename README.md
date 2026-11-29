# Xưởng Đa Phương Thức Nhẹ (~100 MB) — Lightweight Multimodal Studio

> **Dành cho người dùng phổ thông (không cần biết lập trình)**: Hệ thống kép giúp bạn **nhập dữ liệu có sẵn** hoặc **tạo mới** ảnh, video (khóa đồng nhất nhân vật, phong cảnh gần/xa/tùy chỉnh, chuẩn mạng xã hội) và âm nhạc **hoàn toàn ngoại tuyến (offline 100%)** trên máy tính cấu hình nhẹ.

## Thông số vận hành thực tế đã đo kiểm

- **Máy mục tiêu**: Windows 10 Pro (64-bit), CPU nhẹ (`Intel Core i3-6006U`, 2 nhân / 4 luồng, `3.87 GB RAM`, không cần card đồ họa GPU).
- **Tổng dung lượng trọng số đang hoạt động (`weights/active/`, phiên bản `v2`)**: `99,123,444 bytes` (**`99.12 MB`** thập phân / **`94.53 MiB`** nhị phân), gồm **`24,736,418` tham số** trên 6 tệp `.pt` (dưới trần cứng `110.0 MB` và `27,500,000` tham số).
- **Vận hành ngoại tuyến tuyệt đối**: `OFFLINE_MODE=1`, giới hạn 2 luồng CPU (`torch.set_num_threads(2)`), chỉ mở máy chủ web tại địa chỉ nội bộ `127.0.0.1` (`localhost`), không dùng CDN hay liên kết ngoài.

---

## Khởi động nhanh trong 30 giây (Khi đã cài đặt xong)

1. **Kiểm tra trạng thái ngoại tuyến**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\offline_check.ps1
   ```
   Nếu thấy dòng cuối `Offline check PASSED.` là hệ thống sẵn sàng chạy không cần mạng.

2. **Mở Giao diện Web ngoại tuyến**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\run_studio.ps1
   ```
   *(Hoặc chạy trực tiếp bằng Python trong môi trường `.venv`:)*
   ```powershell
   .venv\Scripts\python.exe -m studio.cli serve --host 127.0.0.1 --port 8765
   ```

3. **Truy cập trình duyệt**: Mở địa chỉ `http://127.0.0.1:8765` trên Edge/Chrome.

---

## Cấu trúc thư mục chính của dự án

- `studio/` — Mã nguồn lõi, mô hình AI ~100 MB, quy trình ảnh/video/nhạc, bộ quản lý khung hình, máy chủ web cục bộ (`studio/server/`) và giao diện web (`studio/ui/`).
- `weights/` — Trọng số đã huấn luyện từ đầu (`versions/v1/`, `versions/v2/`, `active/`, `registry.json`, `comparison_log.json`, `CHANGELOG_VN.md`).
- `sources/` — Danh sách nguồn dữ liệu & kho tham khảo hợp pháp (`manifest.json`), biên nhận HTTP (`ingest_receipt.json`) và bộ lọc chặn bẫy bản quyền (`blocked_patterns.json`).
- `data/` — Dữ liệu gốc đã xác minh (`verified_raw/`, 11 tệp thật) và dữ liệu đã xử lý để huấn luyện (`processed/v1/`).
- `configs/` — Cấu hình hệ thống (`studio_config.json`), chuẩn mạng xã hội (`presets.json`) và luật kiểm tra nguồn (`source_manifest.schema.json`).
- `workspace/projects/` — Nơi lưu ảnh, âm nhạc, khung hình video (`frames/`, `raw_frames/`, `timeline.json`) và video xuất ra (`exports/`).
- `backups/` — Các gói sao lưu `.zip` kèm mã kiểm chứng SHA-256 và ảnh chụp dự phòng tự động (`auto_pre_restore_*`).
- `bin/` & `vendor/` — Công cụ `ffmpeg.exe` tĩnh (`9.0.2`) và 20 gói cài đặt Python lưu sẵn để cài lại không cần mạng.
- `scripts/` — Bộ lệnh PowerShell 1-nhấp (`bootstrap.ps1`, `offline_check.ps1`, `run_studio.ps1`).
- `docs_vi/` — Bộ 7 tài liệu hướng dẫn từng bước bằng tiếng Việt bình dân.

---

## Mục lục bộ tài liệu hướng dẫn (`docs_vi/`)

Hãy đọc theo thứ tự từ `00` đến `06` nếu bạn là người mới hoàn toàn:

1. [00 — Bắt đầu từ con số 0 (Cài đặt & Chạy ngoại tuyến)](docs_vi/00_BAT_DAU_TU_CON_SO_0.md)
2. [01 — Chuẩn bị nguồn dữ liệu thật, kiểm chứng pháp lý & Clean-Room](docs_vi/01_CHUAN_BI_NGUON_VA_PHAP_LY.md)
3. [02 — Huấn luyện trọng số ~100 MB từ đầu & Đối chiếu Trước/Sau](docs_vi/02_HUAN_LUYEN_TRONG_SO_TU_DAU.md)
4. [03 — Hướng dẫn sử dụng Web UI & CLI (Ảnh, Video, Âm nhạc, Social Presets)](docs_vi/03_HUONG_DAN_SU_DUNG_WEB_UI_VA_CLI.md)
5. [04 — Chỉnh sửa khung hình (Frame Editor) & Tùy biến giao diện an toàn](docs_vi/04_CHINH_SUA_KHUNG_HINH_VA_GIAO_DIEN.md)
6. [05 — Sao lưu, Khôi phục, Chuyển phiên bản & Xử lý sự cố](docs_vi/05_SAO_LUU_KHOI_PHUC_VA_XU_LY_SU_CO.md)
7. [06 — Từ điển bình dân & Ví dụ thực tế (Không cần biết code)](docs_vi/06_TU_DIEN_BINH_DAN_VA_VI_DU.md)

Xem thêm chính sách nguồn gốc pháp lý tại [PROVENANCE.md](PROVENANCE.md) và ghi nhận tham khảo nguyên lý tại [ATTRIBUTION.md](ATTRIBUTION.md).
