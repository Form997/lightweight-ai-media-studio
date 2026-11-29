# 05 — Sao Lưu, Khôi Phục, Chuyển Phiên Bản & Xử Lý Sự Cố

> **Mục tiêu của bài này**: Giúp bạn biết cách đóng gói sao lưu toàn bộ dự án ra tệp `.zip` ngoại tuyến, kiểm tra thử (`--dry-run`) trước khi khôi phục, hiểu cơ chế chụp dự phòng tự động `auto_pre_restore_*` và tự xử lý các lỗi thường gặp.

---

## 1. Sao lưu toàn bộ dự án (Backup)

Bản sao lưu `.zip` đóng gói đầy đủ: `configs/`, `sources/`, `data/`, `weights/`, `studio/`, `workspace/projects/`, `scripts/`, `docs_vi/`, `README.md`, `ATTRIBUTION.md`, `PROVENANCE.md` — kèm tệp `backup_manifest.sha256` ghi dấu vân tay `SHA-256` của từng tệp. (Các thư mục tạm như `.venv/`, `__pycache__/`, `backups/` được bỏ qua để tệp nhẹ.)

- **Trên Web UI**: Tab **Sao Lưu & Giao Diện** (`ops`) -> tùy chọn đánh dấu `Bao gồm bin/ffmpeg.exe và vendor/wheels/` nếu muốn mang sang máy khác chưa cài sẵn -> bấm **Tạo Bản Sao Lưu (.zip)**.
- **Trên CLI**:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli backup --out backups/sao_luu_ngay_hom_nay.zip
  ```
  Nếu muốn đóng gói cả `bin/ffmpeg.exe` và `vendor/wheels/`:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli backup --out backups/sao_luu_day_du.zip --include-binaries
  ```

---

## 2. Khôi phục an toàn 2 bước (Dry-Run & Auto-Pre-Restore)

Để tránh mất dữ liệu khi khôi phục nhầm tệp hỏng, luôn làm theo 2 bước:

### Bước 1: Chạy thử kiểm tra không ghi đè (`--dry-run`)
- **Trên Web UI**: Nhập đường dẫn tệp `.zip` (ví dụ `backups/sao_luu_ngay_hom_nay.zip`) -> bấm **Kiểm tra trước (Dry-Run)**.
- **Trên CLI**:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli restore --archive backups/sao_luu_ngay_hom_nay.zip --dry-run
  ```
  Hệ thống sẽ kiểm tra đường dẫn an toàn (chống tấn công ZipSlip `../`) và đối chiếu `SHA-256` từng tệp bên trong `.zip` mà **chưa chạm vào đĩa cứng**.

### Bước 2: Khôi phục thực tế
- **Trên Web UI**: Bấm **Khôi phục Thực tế** và xác nhận trên hộp thoại.
- **Trên CLI**:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli restore --archive backups/sao_luu_ngay_hom_nay.zip
  ```
- **Điều gì xảy ra tự động để bảo vệ bạn?**
  1. Hệ thống **tự động chụp lại toàn bộ trạng thái hiện tại** cất vào `backups/auto_pre_restore_<thời_gian>/snapshot.zip`.
  2. Giải nén ra thư mục tạm, kiểm tra toàn vẹn rồi mới thay thế.
  3. Tự chạy lại `verify-offline` và kiểm tra trọng số `weights/active/`. Nếu có bất kỳ lỗi nào sau khi khôi phục, hệ thống tự quay ngược về trạng thái trước đó!

---

## 3. Bảng xử lý sự cố thường gặp (Không cần biết code)

| Tình huống gặp phải | Nguyên nhân dễ hiểu | Cách xử lý từng bước |
|---|---|---|
| **Mở `run_studio.ps1` báo cổng `8765` đang bận** | Có một cửa sổ Studio khác đang chạy ngầm ở cổng `8765`. | Đóng cửa sổ PowerShell cũ (`Ctrl + C`), hoặc đổi sang cổng khác: `powershell -ExecutionPolicy Bypass -File scripts\run_studio.ps1 -Port 8766`. |
| **Báo lỗi không dùng được địa chỉ `0.0.0.0` hoặc IP ngoài** | Chế độ ngoại tuyến (`OFFLINE_MODE=1`) cấm mở cổng ra mạng ngoài để bảo mật. | Luôn dùng `-BindHost 127.0.0.1` (hoặc `localhost`). |
| **Video xuất ra có đuôi `.gif` / `.avi` thay vì `.mp4`** | Máy thiếu `bin/ffmpeg.exe` hoặc đang bật chế độ `Ép xuất thuần Python`. | Đây là cơ chế dự phòng an toàn (`Pure-Python Fallback`), Web UI tự hiển thị ảnh động `.gif` và link tải `.avi`/`.wav`. Để xuất `.mp4`, kiểm tra lại tệp `bin\ffmpeg.exe` (chạy lại `scripts\bootstrap.ps1` khi có mạng). |
| **Máy bị chậm hoặc thiếu RAM khi xuất video** | Đang bật chế độ `Xuất chất lượng cao (Full HD)` trên máy `3.87 GB RAM`. | Bỏ chọn `Xuất chất lượng cao` để dùng bản nháp nhẹ (`288x512`...), đóng bớt các tab trình duyệt nặng khác, giảm số khung hình xuống `8–12`. |
| **Sửa `ui_layout.json` bị lỗi giao diện** | Nhập thiếu dấu phẩy JSON hoặc gõ giá trị ngoài phạm vi cho phép của `ui_layout.schema.json`. | Hệ thống tự từ chối (`HTTP 400`) và hoàn tác về `ui_layout.last_good.json`. Bạn có thể bấm nút **Khôi phục giao diện** trên góc phải màn hình. |
| **`verify-offline` báo `"external_url_scan"` có vi phạm** | Ai đó đã chèn đường dẫn `http://` hoặc `https://` bên ngoài vào `studio/ui/` hoặc `configs/`. | Mở tệp được báo cáo trong kết quả JSON, xóa liên kết ngoài đó và chạy lại `scripts\offline_check.ps1`. |
| **`verify-sources` báo lỗi `blocked` hoặc `SHA-256 mismatch`** | Tệp dữ liệu trong `data/verified_raw/` bị sửa/hỏng hoặc bạn thêm nguồn `NC`/`ND`/`MAESTRO`/`GTZAN`. | Chỉ dùng nguồn thuộc danh sách cho phép (`CC0`, `PDM`, `CC-BY`, `MIT`, `Apache-2.0`, `BSD-3-Clause`), không thêm bộ dữ liệu bị chặn. Nếu tệp gốc hỏng, khôi phục từ bản sao lưu `.zip`. |

---

## Bước tiếp theo

Đọc tiếp [06 — Từ điển bình dân & Ví dụ thực tế (Không cần biết code)](06_TU_DIEN_BINH_DAN_VA_VI_DU.md) để nắm trọn mọi khái niệm kỹ thuật qua ẩn dụ đời thường.
