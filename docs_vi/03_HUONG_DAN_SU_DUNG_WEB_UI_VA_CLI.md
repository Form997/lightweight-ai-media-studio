# 03 — Hướng Dẫn Sử Dụng Web UI & CLI (Hệ Thống Kép)

> **Mục tiêu của bài này**: Hướng dẫn từng nút bấm trên Web UI (Tab **Xưởng Sáng Tạo**) và câu lệnh CLI tương ứng cho cả 2 chế độ **Tạo mới (`generate`)** và **Nhập có sẵn (`input`)** đối với Ảnh, Video và Âm nhạc.

---

## 1. Hiểu nhanh "Hệ thống kép"

Mỗi công cụ (Ảnh, Video, Âm nhạc) đều có 2 cửa vào rõ ràng:
1. **`Tạo mới (generate)`**: Bạn gõ mô tả nội dung, chọn nhân vật và phong cảnh -> máy tự sinh ra 1 hoặc nhiều ảnh / clip / đoạn nhạc mới.
2. **`Nhập có sẵn (input)`**: Bạn đưa ảnh / video / nhạc có sẵn trên máy vào -> máy giúp đổi phong cách, pha trộn, trích xuất nhân vật `z_id`, làm mượt chuyển động, đổi phong cảnh hoặc cắt/lặp/chuẩn hóa âm thanh.

---

## 2. Xử lý Ảnh (`run-image`)

### Kịch bản A: Tạo mới 1 hoặc nhiều ảnh có khóa nhân vật & phong cảnh
- **Trên Web UI**: Tab **Xưởng Sáng Tạo** -> chọn **Ảnh (Image)** -> chọn **Tạo mới (Generate)** -> nhập mô tả, chọn **Phong cảnh** (`near` gần, `mid` trung bình, `far` xa, `custom` tùy chỉnh), điền **Mã khóa nhân vật** (ví dụ `42`) và **Số lượng ảnh** (ví dụ `3`) -> bấm **Chạy Xử Lý Ảnh**.
- **Trên CLI**:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli run-image --mode generate --prompt "nhân vật đi dạo" --character-seed 42 --scenery far --scenery-text "dãy núi tuyết xa" --count 3 --out workspace/projects/anh_nui
  ```

### Kịch bản B: Nhập ảnh có sẵn (`restyle`, `blend`, `extract-char`, `upscale`)
- **Trích xuất hồ sơ nhân vật (`extract-char`)** để tạo tệp `character_embedding.json` dùng khóa nhân vật cho ảnh và video sau này:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli run-image --mode input --action extract-char --input-paths data/verified_raw/images/character/manuel_acuna_portrait.jpg --out workspace/projects/ho_so_nv
  ```
- **Đổi phong cách (`restyle`) / Pha trộn (`blend`) / Phóng to (`upscale`)**:
  - Trên Web UI, chuyển sang **Nhập có sẵn (Input)**, chọn tệp từ máy tính (hoặc nhập đường dẫn trong `data/verified_raw/`), chọn hành động ở ô **Hành động xử lý ảnh nhập** rồi bấm chạy.
  - Trên CLI, đổi `--action restyle` (hoặc `blend` với nhiều đường dẫn cách nhau dấu cách, hoặc `upscale --upscale-factor 2`).

---

## 3. Xử lý Video (`run-video`) — Khóa nhân vật, Phong cảnh & Mạng xã hội

### Kịch bản A: Tạo video mới đồng nhất nhân vật
- **Trên Web UI**: Chọn **Video** -> **Tạo mới (Generate)** -> đặt tên dự án (VD `clip_tiktok`), chọn **Khung hình Mạng xã hội** (`vertical_9_16`), nhập mô tả, chọn **Phong cảnh** (`near`/`mid`/`far`/`custom`), nhập **Mã khóa nhân vật** (hoặc đường dẫn `character_embedding.json`), chọn số khung hình (`8`), FPS (`12`) -> bấm **Chạy Xử Lý Video**.
- **Trên CLI**:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli run-video --mode generate --project clip_tiktok --preset vertical_9_16 --prompt "nhân vật vẫy tay" --character-seed 42 --scenery near --scenery-text "con đường rừng tuyết gần" --frames 8 --fps 12
  ```
- Sau khi chạy xong, bấm nút **Mở trong Trình Sửa Khung Hình** ngay dưới khung xem trước để kiểm tra từng khung hình.

### Kịch bản B: Nhập video/GIF/thư mục ảnh có sẵn
- Giúp làm mượt chuyển động (`--interpolate-factor 2` hoặc `4`), đồng bộ bảng màu nhân vật (`--align-palette`), hoặc thay lớp phong cảnh mới:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli run-video --mode input --project clip_lam_muot --input-paths workspace/projects/clip_tiktok/frames --preset ig_square_1_1 --interpolate-factor 2 --align-palette --scenery far
  ```

---

## 4. Xử lý Âm nhạc (`run-music`)

### Kịch bản A: Sáng tác đoạn nhạc mới theo BPM & thời lượng
- **Trên Web UI**: Chọn **Âm nhạc (Music)** -> **Tạo mới (Generate)** -> nhập mô tả (VD `"piano nhẹ nhàng"`), chọn nhịp độ `BPM` (`120`), thời lượng (`4.0` giây), bật **Khớp phách nhịp** và **Chuẩn hóa âm lượng -14 LUFS** -> bấm chạy.
- **Trên CLI**:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli run-music --mode generate --prompt "giai điệu piano ấm áp" --bpm 120 --duration-sec 4.0 --beat-sync --preset audio_master --output-format wav --out workspace/projects/nhac_nen
  ```
- Trên Web UI có nút **Dùng làm nhạc nền cho Video** để gắn thẳng tệp `.wav` vừa tạo sang tab Video.

### Kịch bản B: Nhập nhạc có sẵn (cắt đoạn, lặp, khớp nhịp, biến tấu)
```powershell
.venv\Scripts\python.exe -m studio.cli run-music --mode input --input-paths data/verified_raw/audio/alaa1.wav --trim-start 0.5 --trim-end 2.5 --loop --duration-sec 6.0 --bpm 120 --beat-sync --restyle-strength 0.3 --out workspace/projects/nhac_cat
```

---

## 5. Bảng thông số 5 Chuẩn Mạng Xã Hội (`configs/presets.json`)

| Tên Preset | Dùng cho nền tảng | Tỉ lệ | Bản nháp mặc định (`draft`) | Bản đầy đủ (`--high-quality`) | Chuẩn âm thanh |
|---|---|---|---|---|---|
| `vertical_9_16` | TikTok / Reels / YouTube Shorts | `9:16` | `288 x 512` | `1080 x 1920` (`30 fps`) | `-14.0 LUFS / -1.0 dBTP` |
| `ig_square_1_1` | Instagram Bài đăng Vuông | `1:1` | `256 x 256` | `1080 x 1080` (`30 fps`) | `-14.0 LUFS / -1.0 dBTP` |
| `ig_portrait_4_5` | Instagram Ảnh/Video Dọc | `4:5` | `256 x 320` | `1080 x 1350` (`30 fps`) | `-14.0 LUFS / -1.0 dBTP` |
| `youtube_16_9` | YouTube Video Ngang | `16:9` | `512 x 288` | `1920 x 1080` (`30 fps`) | `-14.0 LUFS / -1.0 dBTP` |
| `audio_master` | Chuẩn âm thanh mạng xã hội | Audio | `44,100 Hz`, 2 kênh | `AAC 192k` / `WAV` | `-14.0 LUFS / -1.0 dBTP` |

> **Mẹo cho máy nhẹ**: Nên để chế độ bản nháp (bỏ chọn `Xuất chất lượng cao`) khi thử nghiệm để chạy nhanh và tiết kiệm RAM. Chỉ bật `Xuất chất lượng cao` (`--high-quality`) khi xuất bản cuối cùng.

---

## Bước tiếp theo

Đọc tiếp [04 — Chỉnh sửa khung hình (Frame Editor) & Tùy biến giao diện an toàn](04_CHINH_SUA_KHUNG_HINH_VA_GIAO_DIEN.md).
