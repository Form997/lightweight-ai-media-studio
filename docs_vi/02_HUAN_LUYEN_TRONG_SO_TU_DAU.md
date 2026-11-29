# 02 — Huấn Luyện Trọng Số ~100 MB Từ Đầu & Đối Chiếu Trước/Sau

> **Mục tiêu của bài này**: Giúp bạn hiểu 6 tệp trọng số ~100 MB hoạt động như thế nào, cách tự huấn luyện lại từ đầu (`init_mode="scratch"`) trên dữ liệu sạch, đọc bảng điểm Trước/Sau và chuyển đổi phiên bản trọng số an toàn.

---

## 1. Kiến trúc "Đội ngũ 6 chuyên viên" (~100 MB)

Thay vì gộp một mô hình khổng lồ nặng vài GB không thể chạy trên máy RAM `3.87 GB`, hệ thống chia thành **6 chuyên viên nhỏ gọn**. Khi làm việc, máy chỉ gọi từng chuyên viên cần thiết lên bàn làm việc (RAM) rồi cất đi ngay:

| STT | Tệp trong `weights/active/` | Vai trò dễ hiểu | Số tham số | Dung lượng thập phân | Dung lượng nhị phân |
|---:|---|---|---:|---:|---:|
| 1 | `cond_vocab.pt` | **Người phiên dịch đề bài** (`SharedConditioner`): đổi câu mô tả tiếng Việt/Anh thành tín hiệu toán học chung cho cả ảnh, video, nhạc. | `1,009,280` | `4.05 MB` | `3.86 MiB` |
| 2 | `image_gen.pt` | **Họa sĩ vẽ ảnh** (`ImgVAE + ImgFlowUNet`): nén ảnh vào bản phác thảo siêu nhỏ `8x16x16` rồi điêu khắc thành ảnh `64x64`. | `8,503,011` | `34.07 MB` | `32.49 MiB` |
| 3 | `character_id.pt` | **Người giữ hồ sơ nhân vật** (`CharEncoder + CharCrossAdapter`): ghi nhớ khuôn mặt/dáng (`z_id`) để nhân vật không bị biến dạng qua nhiều khung hình. | `2,987,609` | `11.97 MB` | `11.42 MiB` |
| 4 | `scenery_depth.pt` | **Họa sĩ bối cảnh 3 lớp** (`SceneryLayerNet`): tách tiền cảnh gần (`near`), trung cảnh (`mid`), hậu cảnh xa (`far`) và bản đồ độ sâu. | `3,390,028` | `13.59 MB` | `12.96 MiB` |
| 5 | `video_motion.pt` | **Biên đạo chuyển động** (`TemporalMotionNet`): nối tiếp chuyển động từ khung đầu ra cả chuỗi khung hình và nội suy mượt `2x / 4x`. | `4,864,312` | `19.48 MB` | `18.58 MiB` |
| 6 | `music_audio.pt` | **Nhạc sĩ tổng hợp âm thanh** (`MelGenerator + MelToWaveVocoder`): vẽ phổ nhạc Mel theo BPM rồi biến thành sóng âm thanh thật. | `3,982,178` | `15.96 MB` | `15.22 MiB` |
| **Tổng** | **6 tệp `.pt`** | **Toàn bộ hệ thống đa phương thức** | **`24,736,418`** | **`99.12 MB`** (`99,123,444 B`) | **`94.53 MiB`** |

- **Mục tiêu thiết kế**: ~`100.0 MB` (trần cứng tối đa `110.0 MB` và `27,500,000` tham số — vượt ngưỡng sẽ bị chặn tự động).

---

## 2. Huấn luyện lại từ đầu (`init_mode="scratch"`) là gì?

- **"Từ đầu" (`scratch`)** nghĩa là xóa sạch mọi con số trong 6 cuốn sổ trọng số về trạng thái ngẫu nhiên ban đầu (tờ giấy trắng), tuyệt đối **không** dựa vào trọng số tải lén từ bên ngoài.
- Hệ thống chấm điểm **Trước khi học (`before`)** -> cho học qua các vòng (`epochs`) trên dữ liệu sạch `data/processed/v1` -> chấm điểm lại **Sau khi học (`after`)** -> lưu thành phiên bản bất biến mới (ví dụ `weights/versions/v3/`), ghi nhật ký vào `weights/registry.json`, `weights/comparison_log.json` và `weights/CHANGELOG_VN.md`.

---

## 3. Cách thực hiện huấn luyện lại từ đầu

### Cách 1: Qua Giao diện Web
1. Mở tab **Huấn Luyện & Trọng Số** (`weights`).
2. Điền **Tên phiên bản mới** (ví dụ `v3`), chọn **Phiên bản đối chiếu** (`v2`), **Số vòng học** (`2` hoặc `4`), **Hạt giống** (`42` hoặc `1337`).
3. Giữ nguyên thư mục dữ liệu sạch `data/processed/v1`, đánh dấu **Kích hoạt ngay** nếu muốn dùng ngay sau khi đạt chuẩn ~100 MB.
4. Bấm **Bắt đầu Huấn luyện từ đầu** và chờ máy hoàn tất.

### Cách 2: Qua PowerShell (CLI)

```powershell
.venv\Scripts\python.exe -m studio.cli train-scratch --data data/processed/v1 --modules all --seed 1337 --epochs 4 --out-version v3 --parent-version v2 --init-mode scratch --promote
```

Giải thích các cờ:
- `--modules all`: Huấn luyện cả 6 mô-đun (hoặc chỉ định một vài mô-đun như `image_gen,character_id`).
- `--epochs 4`: Số vòng học lại trên tập dữ liệu.
- `--seed 1337`: Mã số ngẫu nhiên giúp bạn chạy lại lần sau ra kết quả giống hệt.
- `--promote`: Tự kiểm tra dung lượng `<= 110 MB` rồi chuyển sang `weights/active/` ngay.

---

## 4. Kết quả đo thực tế của phiên bản `v1` và `v2`

Dữ liệu trích nguyên văn từ `weights/comparison_log.json` và `weights/registry.json` trên bộ dữ liệu sạch `dataset_sha256: dfce0a55...`:

- **Phiên bản `v1`** (`seed=42`, `epochs=2`): chạy hết **`198.69 giây`** (~3.3 phút), RAM đỉnh **`690.19 MB`**, tổng trọng số **`99.12 MB`**.
- **Phiên bản `v2` (đang kích hoạt mặc định)** (`seed=1337`, `epochs=4`, `parent_version="v1"`): chạy hết **`360.12 giây`** (~6 phút), RAM đỉnh **`696.93 MB`**, tổng trọng số **`99.12 MB`**.

### Bảng đối chiếu chỉ số Trước / Sau tiêu biểu

| Chỉ số | Ý nghĩa bình dân | `v1` Trước -> Sau | `v2` Trước -> Sau |
|---|---|---|---|
| `cond_modality_margin` (càng cao càng tốt) | Phân biệt đúng đề bài ảnh / video / nhạc | `0.784 -> 1.010` | `0.744 -> 1.120` |
| `image_vae_recon_mse` (càng thấp càng nét) | Độ sai lệch khi vẽ lại ảnh gốc | `0.150 -> 0.017` | `0.203 -> 0.014` |
| `char_cosine_margin` (càng cao càng chuẩn) | Phân biệt đúng nhân vật này với nhân vật khác | `0.265 -> 1.251` | `0.302 -> 1.035` |
| `char_adapter_delta_mse` (càng thấp càng tốt) | Độ khớp khi gắn nhân vật vào cảnh mới | `2.498 -> 0.814` | `3.017 -> 0.405` |
| `scenery_near_far_depth_gap` (càng cao càng rõ) | Phân biệt rõ độ sâu cảnh Gần và cảnh Xa | `0.095 -> 0.559` | `-0.029 -> 0.474` |
| `video_motion_seq_mse` (càng thấp càng mượt) | Độ khớp chuyển động chuỗi khung hình | `0.105 -> 0.012` | `0.131 -> 0.005` |
| `video_interp_4x_mse` (càng thấp càng mượt) | Độ chính xác khi chèn thêm khung hình mượt 4x | `0.061 -> 0.004` | `0.080 -> 0.002` |
| `audio_vocoder_stft_loss` (càng thấp càng trong) | Sai số phổ âm thanh khi phát thành sóng nhạc | `4.789 -> 2.931` | `4.613 -> 2.656` |

---

## 5. Chuyển đổi qua lại giữa các phiên bản (`v1` <-> `v2`)

Bạn có thể chuyển đổi bất kỳ lúc nào mà không sợ mất dữ liệu:
- **Trên Web UI**: Tab **Huấn Luyện & Trọng Số** -> bấm nút **Kích hoạt** ở dòng `v1` hoặc `v2`.
- **Kiểm tra lại trên CLI sau khi chuyển phiên bản**:
  ```powershell
  .venv\Scripts\python.exe -m studio.cli audit-weights
  ```
  Hệ thống sẽ kiểm tra dấu vân tay `SHA-256` của từng tệp trước khi tráo đổi nguyên tử; nếu phát hiện tệp hỏng hoặc vượt `110 MB` sẽ tự giữ nguyên phiên bản đang dùng.

---

## Bước tiếp theo

Đọc tiếp [03 — Hướng dẫn sử dụng Web UI & CLI (Ảnh, Video, Âm nhạc, Social Presets)](03_HUONG_DAN_SU_DUNG_WEB_UI_VA_CLI.md).
