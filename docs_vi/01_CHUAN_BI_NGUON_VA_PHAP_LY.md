# 01 — Chuẩn Bị Nguồn Dữ Liệu Thật, Kiểm Chứng Pháp Lý & Clean-Room

> **Mục tiêu của bài này**: Giải thích cách hệ thống chọn nguồn dữ liệu công khai có thật, tự động chặn các bộ dữ liệu "bẫy bản quyền", kiểm tra mã nguồn viết mới hoàn toàn (Clean-Room) và chuẩn bị dữ liệu sạch để huấn luyện lại từ đầu.

---

## 1. Tại sao phải kiểm chứng nguồn và mã nguồn nghiêm ngặt?

Khi làm phần mềm AI dùng lâu dài hoặc thương mại, có 3 rủi ro lớn nhất:
1. **Dùng nhầm dữ liệu "bẫy" phi thương mại (`NC`) hoặc cấm chỉnh sửa (`ND`)**: Nhiều bộ dữ liệu nổi tiếng trên mạng có ghi chữ `CC-BY-NC` (cấm dùng kiếm tiền) hoặc `CC-BY-ND` (cấm tạo sản phẩm mới) hoặc không rõ ai là tác giả.
2. **Dùng dữ liệu giả / liên kết bịa**: Tệp không tải từ nguồn thật mà tự bịa URL `example.com` hoặc `placeholder`.
3. **Sao chép nguyên xi mã nguồn trên GitHub**: Tự ý chép mã của người khác mà không viết lại từ nguyên lý sẽ dễ vi phạm giấy phép hoặc dính bản quyền.

Hệ thống này chặn cả 3 rủi ro đó bằng **cửa kiểm soát tự động**.

---

## 2. Nguyên tắc 3 lớp bảo vệ pháp lý

### Lớp 1: Danh sách giấy phép được phép (`configs/source_manifest.schema.json`)

Hệ thống **chỉ** chấp nhận đúng 9 mã giấy phép quốc tế (SPDX) cho phép sử dụng rộng rãi:
- Dữ liệu / phương tiện: `CC0-1.0`, `PDM-1.0` (Miễn bản quyền hoàn toàn), `CC-BY-3.0`, `CC-BY-4.0`, `CC-BY-SA-3.0`, `CC-BY-SA-4.0`.
- Mã nguồn / gói chuẩn: `MIT`, `Apache-2.0`, `BSD-3-Clause`.

### Lớp 2: Bộ lọc chặn bẫy & liên kết giả (`sources/blocked_patterns.json`)

Bất kỳ mục nào có dấu hiệu sau đều bị **từ chối tự động**:
- **Từ khóa giấy phép cấm**: `NC`, `ND`, `CC-BY-NC`, `CC-BY-ND`, `CC-BY-NC-SA`, `CC-BY-NC-ND`, `GPL`, `AGPL`, `PROPRIETARY`, `NOASSERTION`, `UNKNOWN`, `UNLICENSED`, `ALL RIGHTS RESERVED`.
- **Liên kết giả hoặc không an toàn**: `http://`, `ftp://`, `mock://`, `local://`, `file://`, `data:`, `example.com`, `placeholder`, `fake`, `dummy`, `synthetic_url`, hoặc các nhãn giữ chỗ chưa hoàn thiện.
- **4 bộ dữ liệu bẫy điển hình bị chặn cứng**:
  - `MAESTRO` — bị chặn vì giấy phép `CC-BY-NC-SA-4.0` (cấm thương mại).
  - `MTG-Jamendo` — bị chặn vì `CC-BY-NC-SA-4.0` (chỉ nghiên cứu phi thương mại).
  - `dSprites` — bị chặn vì `CC-BY-NC-ND-4.0` (cấm cả thương mại lẫn tạo phái sinh).
  - `GTZAN` — bị chặn vì nhạc bản quyền thương mại chưa được cấp phép rõ ràng.

### Lớp 3: Lọc từng mục và lưu biên nhận HTTP (`sources/ingest_receipt.json`)

Với các kho tổng hợp nhiều giấy phép khác nhau (như Wikimedia Commons hay Openverse/Freesound), hệ thống kiểm tra giấy phép của **từng tệp riêng lẻ** (`extmetadata_check` hoặc `api_filter_param`), lưu lại biên nhận tải về thật (`http_status: 200`, `etag`/`last_modified`, kích thước và dấu vân tay `SHA-256`) trong `sources/ingest_receipt.json`.

---

## 3. Danh sách nguồn thật hiện có trong hệ thống (`sources/manifest.json`)

Tổng cộng có **19 mục** đã kiểm chứng hợp pháp:

### A. 11 tài sản dữ liệu thật trong `data/verified_raw/`

| Nhóm | Tệp cục bộ | Nguồn thật | Giấy phép |
|---|---|---|---|
| Phong cảnh xa | `data/verified_raw/images/far_scenery/Mountain_Landscape_2025.jpg` | Wikimedia Commons | `CC0-1.0` |
| Phong cảnh xa | `data/verified_raw/images/far_scenery/Mountain_landscape_in_kerala.jpg` | Wikimedia Commons | `CC0-1.0` |
| Phong cảnh gần | `data/verified_raw/images/near_scenery/Snowy_Forest_Path_in_Winter.jpg` | Wikimedia Commons | `CC0-1.0` |
| Chân dung nhân vật | `data/verified_raw/images/character/manuel_acuna_portrait.jpg` | Wikimedia Commons / The Met | `CC0-1.0` |
| Chân dung nhân vật | `data/verified_raw/images/character/alex_cross_character.jpg` | Wikimedia Commons | `CC0-1.0` |
| Bộ ảnh 28x28 | `data/verified_raw/images/fashion_mnist/t10k-images-idx3-ubyte.gz` | Zalando Fashion-MNIST | `MIT` |
| Nhãn bộ ảnh | `data/verified_raw/images/fashion_mnist/t10k-labels-idx1-ubyte.gz` | Zalando Fashion-MNIST | `MIT` |
| Âm nhạc WAV | `data/verified_raw/audio/chuck_berry_guitar_lick.wav` | Wikimedia Commons | `CC-BY-SA-4.0` |
| Âm thanh WAV | `data/verified_raw/audio/alaa1.wav` | Wikimedia Commons | `CC0-1.0` |
| Nhạc Synth MP3 | `data/verified_raw/audio/freesound_synth_51230.mp3` | Freesound via Openverse | `CC0-1.0` |
| Nhạc Ambient MP3 | `data/verified_raw/audio/freesound_ambient_223442.mp3` | Freesound via Openverse | `CC0-1.0` |

### B. 8 kho GitHub tham khảo nguyên lý (`usage_scope: "architecture_study_only"`)

Chỉ đọc học thuật toán, tuyệt đối không chép mã và không chạy mã của họ ở runtime:
1. `unnir/cVAE` (`MIT`)
2. `julian-8897/conv-vae-pytorch` (`MIT`)
3. `pytorch/examples` (`BSD-3-Clause`)
4. `TeaPearce/Conditional_Diffusion_MNIST` (`MIT`) — *được chọn thay cho `cloneofsimo/minDiffusion` vì kho kia thiếu tệp giấy phép (`NOASSERTION`)*
5. `lucidrains/denoising-diffusion-pytorch` (`MIT`)
6. `bharqav/tiny-diffusion` (`MIT`)
7. `karpathy/nanoGPT` (`MIT`)
8. `magenta/ddsp` (`Apache-2.0`)

---

## 4. Hướng dẫn tự chạy kiểm chứng (Web UI & CLI)

### Cách 1: Trên Web UI
1. Mở tab **Kiểm Chứng Nguồn** (`sources`).
2. Bấm nút **Chạy Kiểm Chứng Ngoại Tuyến**.
3. Nếu hiện khung xanh `"HỢP LỆ: Đã kiểm chứng 19 mục ngoại tuyến"` là toàn bộ tệp gốc và giấy phép đang chuẩn xác.

### Cách 2: Trên PowerShell (CLI)

1. **Kiểm chứng nguồn dữ liệu ngoại tuyến**:
   ```powershell
   .venv\Scripts\python.exe -m studio.cli verify-sources --manifest sources/manifest.json --offline
   ```

2. **Kiểm tra Clean-Room (chứng minh không sao chép mã GitHub)**:
   ```powershell
   .venv\Scripts\python.exe -m studio.cli check-originality --src studio/ --ref-dir sources/reference_signatures
   ```
   Hệ thống sẽ chuyển từng tệp Python trong `studio/` thành cấu trúc ngữ pháp (AST), xóa tên biến riêng rồi so sánh 5-gram với chữ ký của 8 kho tham khảo. Chỉ cần trùng lặp `Jaccard >= 0.35` hoặc có chuỗi `>= 12` từ khóa liên tiếp giống nhau là hệ thống báo lỗi ngay.

3. **Chuẩn bị bộ dữ liệu sạch để huấn luyện (`data/processed/v1/`)**:
   ```powershell
   .venv\Scripts\python.exe -m studio.cli prepare-data --manifest sources/manifest.json --out data/processed/v1 --seed 42 --version v1
   ```
   Lệnh này tạo bộ dữ liệu tách sẵn và tệp dấu vân tay `dataset_fingerprint.json` (mã `SHA-256` cố định để huấn luyện lại nhiều lần vẫn khớp).

---

## Bước tiếp theo

Đọc tiếp [02 — Huấn luyện trọng số ~100 MB từ đầu & Đối chiếu Trước/Sau](02_HUAN_LUYEN_TRONG_SO_TU_DAU.md).
