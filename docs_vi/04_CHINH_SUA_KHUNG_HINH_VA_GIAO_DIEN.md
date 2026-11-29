# 04 — Chỉnh Sửa Khung Hình (Frame Editor) & Tùy Biến Giao Diện An Toàn

> **Mục tiêu của bài này**: Hướng dẫn bạn chỉnh sửa từng khung hình của video theo cơ chế bảo vệ bản gốc (`Copy-on-Write`), xuất video mới, và chỉnh sửa giao diện Web ngoại tuyến an toàn có tự hoàn tác (`auto-rollback`).

---

## Phần 1 — Chỉnh sửa từng khung hình Video

### 1.1 Cấu trúc một dự án Video trong `workspace/projects/<tên_dự_án>/`

Mỗi khi bạn tạo hoặc nhập một video (ví dụ tên dự án `clip_tiktok`), hệ thống lưu gọn gàng 4 phần:
- `frames/`: Chứa từng khung hình hiện tại (`frame_0001.png`, `frame_0002.png`, ...).
- `raw_frames/`: **Két sắt chứa bản gốc bất biến**. Ngay lần đầu tiên bạn sửa khung hình, hệ thống tự động chép toàn bộ khung hình gốc và `raw_timeline.json` vào đây và không bao giờ ghi đè lên nữa.
- `timeline.json`: Sổ danh sách ghi thứ tự các khung hình, mã kiểm tra `SHA-256`, độ phân giải, `fps`, `preset` và chế độ nguồn (`generate`, `input`, `edited`, `duplicated`).
- `exports/`: Nơi chứa video xuất ra (`.mp4`, hoặc `.gif`/`.avi`/`.wav` và `frames_export/<tên_xuất>/` khi dùng fallback thuần Python).

### 1.2 Các thao tác trên Web UI (Tab `Trình Sửa Khung Hình`)

1. Chọn dự án từ danh sách (hoặc gõ tên dự án) rồi bấm **Tải khung hình**.
2. Kiểm tra 2 nhãn xanh ở đầu trang:
   - `SHA-256: Khớp toàn vẹn`: Đảm bảo không có khung hình nào bị hỏng hoặc thiếu.
   - `Bản gốc raw_frames/ đã bảo vệ`: Đảm bảo bản gốc đã được cất an toàn.
3. Trên từng thẻ khung hình, bạn có 5 nút:
   - **Nhân đôi**: Tạo thêm một bản sao ngay phía sau khung hình đó.
   - **Thay thế**: Mở hộp thoại chọn một tệp ảnh khác từ máy hoặc đường dẫn trong dự án để thay vào đúng vị trí đó (hệ thống tự chỉnh kích thước ảnh thay thế cho khớp khung hình dự án).
   - **◀ Lên / Xuống ▶**: Đổi vị trí khung hình tới trước hoặc lui.
   - **Xóa**: Xóa khung hình (hệ thống chặn không cho xóa khung hình cuối cùng để tránh hỏng dự án).
4. Cuối trang, chọn **Khung hình xuất (Preset)**, `FPS`, **Nhạc nền** (tùy chọn) rồi bấm **Xuất Video Mới**.

### 1.3 Các lệnh CLI tương ứng (`edit-frames`)

```powershell
# 1. Xem danh sách khung hình và kiểm tra SHA-256
.venv\Scripts\python.exe -m studio.cli edit-frames --project clip_tiktok --action list

# 2. Thay thế khung hình số 2 bằng một ảnh khác
.venv\Scripts\python.exe -m studio.cli edit-frames --project clip_tiktok --action replace --index 2 --image data/verified_raw/images/far_scenery/Mountain_Landscape_2025.jpg

# 3. Nhân đôi khung hình số 1 chèn vào vị trí 2
.venv\Scripts\python.exe -m studio.cli edit-frames --project clip_tiktok --action duplicate --index 1 --insert-at 2

# 4. Đảo thứ tự khung hình (ví dụ dự án có 4 khung hình)
.venv\Scripts\python.exe -m studio.cli edit-frames --project clip_tiktok --action reorder --order 4 3 2 1

# 5. Xóa khung hình số 4
.venv\Scripts\python.exe -m studio.cli edit-frames --project clip_tiktok --action delete --index 4

# 6. Xuất lại video sau khi sửa xong
.venv\Scripts\python.exe -m studio.cli edit-frames --project clip_tiktok --action render --preset vertical_9_16
```

---

## Phần 2 — Chỉnh sửa Giao diện Web ngoại tuyến an toàn

Bạn có thể đổi màu giao diện, đổi tên tiêu đề, ẩn/hiện hoặc sắp xếp lại thứ tự các tab **mà không cần sửa một dòng code HTML hay JavaScript nào**.

### 2.1 Cách hoạt động của cặp tệp `ui_layout.json` và `ui_layout.schema.json`

- `studio/ui/config/ui_layout.json`: Bảng cấu hình giao diện hiện tại (`theme`: `light` hoặc `dark`, `app_title`, `default_tab`, `compact_mode`, `show_advanced_params`, thông số mặc định `defaults`, và danh sách `tabs`).
- `studio/ui/ui_layout.schema.json`: "Luật lệ kiểm tra chính tả" quy định trường nào bắt buộc có, kiểu chữ/số nào hợp lệ, giá trị `bpm` hay `frames` phải nằm trong khoảng nào.
- `studio/ui/config/ui_layout.last_good.json`: Bản sao lưu cấu hình tốt gần nhất.

### 2.2 Chỉnh sửa trực tiếp trên Web UI

1. Mở tab **Sao Lưu & Giao Diện** (`ops`), kéo xuống mục **Trình Chỉnh Sửa Giao Diện Khai Báo**.
2. **Cách dễ cho người không biết code (Biểu mẫu)**: Sửa tiêu đề, chọn giao diện `Sáng (light)` hoặc `Tối (dark)`, đổi thứ tự (`order`) hoặc bỏ chọn hiển thị tab, sau đó bấm **Lưu & Áp dụng từ Biểu mẫu**.
3. **Cách kiểm tra cơ chế tự hoàn tác (Auto-Rollback)**:
   - Nếu bạn (hoặc người ngoài) sửa trực tiếp trong ô **Chỉnh sửa JSON trực tiếp** bị sai cú pháp JSON, gõ sai `"theme": "neon"` hoặc ẩn hết mọi tab, hoặc bấm nút **Thử nghiệm Lỗi Schema (Kiểm chứng Tự Hoàn Tác)**:
   - Máy chủ sẽ từ chối với mã lỗi `HTTP 400`, liệt kê rõ dòng nào sai, **không lưu dữ liệu hỏng xuống đĩa**, và tự động hoàn tác `ui_layout.json` về `ui_layout.last_good.json` (hoặc cấu hình mặc định).
4. Ngoài ra, trên thanh tiêu đề luôn có nút **Khôi phục giao diện** để đưa mọi thứ về mặc định ngay lập tức nếu lỡ ẩn nhầm tab.

---

## Bước tiếp theo

Đọc tiếp [05 — Sao lưu, Khôi phục, Chuyển phiên bản & Xử lý sự cố](05_SAO_LUU_KHOI_PHUC_VA_XU_LY_SU_CO.md).
