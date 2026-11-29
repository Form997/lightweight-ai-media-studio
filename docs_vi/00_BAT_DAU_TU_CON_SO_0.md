# 00 — Bắt Đầu Từ Con Số 0 (Cài Đặt & Chạy Ngoại Tuyến)

> **Mục tiêu của bài này**: Giúp người chưa từng viết một dòng code nào có thể tự cài đặt từ máy tính Windows trống, kiểm tra an toàn ngoại tuyến và mở được giao diện làm việc của hệ thống.

---

## 1. Máy tính của bạn cần gì?

Hệ thống được thiết kế riêng cho **máy tính cấu hình nhẹ**, không cần máy trạm đắt tiền:

- **Hệ điều hành**: Windows 10 (64-bit) hoặc Windows 11.
- **CPU**: Chỉ cần CPU phổ thông như `Intel Core i3-6006U` (2 nhân / 4 luồng). Hệ thống tự khóa tối đa **2 luồng CPU** (`OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`) để máy không bị đơ khi chạy.
- **RAM**: Hoạt động tốt trên máy **`3.87 GB` (~4 GB RAM)** nhờ cơ chế chỉ nạp từng mô-đun nhỏ vào RAM rồi dọn ngay sau khi dùng xong (`lazy_unload_models: true`).
- **Card đồ họa (GPU)**: **Không bắt buộc** (chạy thuần trên CPU).
- **Dung lượng ổ cứng trống**: Khoảng `1.5 GB` cho môi trường Python `.venv`, 20 gói cài đặt dự phòng trong `vendor\wheels\`, `bin\ffmpeg.exe`, bộ dữ liệu mẫu và trọng số ~`100 MB`.

---

## 2. Cách mở cửa sổ dòng lệnh (PowerShell) đúng thư mục

Nếu bạn chưa quen dùng PowerShell, hãy làm đúng 3 bước sau:

1. Mở thư mục chứa dự án `lightweight-multimodal-studio` trong File Explorer.
2. Nhấn chuột vào thanh địa chỉ ở phía trên cùng của cửa sổ thư mục, gõ `powershell` rồi nhấn **Enter**.
3. Một cửa sổ màu xanh (hoặc đen) hiện ra với đường dẫn kết thúc bằng `lightweight-multimodal-studio>`. Từ đây bạn chỉ cần chép-dán các lệnh trong tài liệu này rồi nhấn **Enter**.

---

## 3. Bước 1 — Cài đặt ban đầu (Bootstrap)

### Trường hợp A: Máy đang có mạng (lần đầu tiên chuẩn bị máy)

Chạy lệnh sau để hệ thống tự chuẩn bị mọi thứ một lần duy nhất:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

**Kịch bản `scripts\bootstrap.ps1` sẽ tự động làm 5 việc cho bạn**:
1. Kiểm tra `Python 3.11.9` trên máy (nếu chưa có sẽ cài bản nhúng gọn nhẹ).
2. Tạo môi trường ảo `.venv\` riêng biệt để không xung đột với các phần mềm khác trên máy.
3. Tải và lưu sẵn **20 gói cài đặt (`.whl`)** (PyTorch bản CPU `2.9.1`, Pillow, NumPy, pytest...) vào thư mục `vendor\wheels\` rồi cài từ đó vào `.venv\`.
4. Cài `ffmpeg.exe` bản tĩnh (`9.0.2`) vào `bin\ffmpeg.exe` để ghép video và xử lý âm thanh.
5. Thiết lập các biến môi trường khóa 2 luồng CPU.

### Trường hợp B: Máy đã ngắt mạng sẵn và đã có thư mục `vendor\wheels\`

Dùng thêm cờ `-OfflineOnly` để cài đặt lại `.venv\` mà không cần chạm internet:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1 -OfflineOnly
```

Các tùy chọn phụ khác của `bootstrap.ps1`:
- `-SkipVenv`: Bỏ qua bước tạo lại `.venv\` nếu đã có sẵn.
- `-DownloadFullFfmpeg`: Tải bản `ffmpeg.exe` đầy đủ khi có mạng.
- `-PythonTargetDir <đường_dẫn>`: Chỉ định nơi đặt Python nếu không dùng đường dẫn mặc định.

---

## 4. Bước 2 — Ngắt mạng & Kiểm tra tự động (Offline Check)

Hãy **tắt Wi-Fi / rút dây mạng** (nếu muốn kiểm chứng thực tế), sau đó chạy lệnh:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\offline_check.ps1
```

*(Lệnh này tương đương với việc tự đặt biến môi trường `OFFLINE_MODE=1` và chạy `.venv\Scripts\python.exe -m studio.cli verify-offline`.)*

### Đọc hiểu kết quả trả về

Hệ thống sẽ in ra một bảng thông báo dạng JSON. Bạn chỉ cần chú ý các mục sau:
- `"ok": true` -> **Tất cả đạt chuẩn ngoại tuyến!**
- `"offline_guard"`: `"external_blocked": true` và `"loopback_allowed": true` -> Đã chặn thành công mọi kết nối ra internet, nhưng vẫn cho phép trình duyệt trên chính máy bạn kết nối tới `127.0.0.1`.
- `"runtime"`: `"num_threads": 2` -> Đã giới hạn 2 luồng CPU cho máy nhẹ.
- `"external_url_scan"`: `"clean": true`, `"violations": []` -> Giao diện `studio/ui/` (`.html`, `.css`, `.js`, `.json`) và cấu hình `configs/` hoàn toàn sạch, không có bất kỳ link tải phông chữ hay thư viện mạng (CDN) nào.
- `"ffmpeg"`: Cho biết `bin/ffmpeg.exe` có sẵn hay đang dùng chế độ dự phòng thuần Python (`pure_python_fallback_enabled: true`).
- `"presets"`: `"valid": true` -> Bảng thông số mạng xã hội trong `configs/presets.json` hợp lệ.
- `"active_manifest"`: `"active_version": "v2"`, `"valid": true` -> Bộ trọng số đang bật khớp 100% dấu vân tay `SHA-256` và nằm dưới trần `110 MB`.
- `"ui_config"`: `"valid": true` -> Tệp cấu hình giao diện `studio/ui/config/ui_layout.json` hợp lệ theo lược đồ `ui_layout.schema.json`.

---

## 5. Bước 3 — Kiểm tra nhanh dung lượng trọng số

Chạy lệnh sau để xác nhận ~100 MB trọng số đang nguyên vẹn:

```powershell
.venv\Scripts\python.exe -m studio.cli audit-weights --weights-dir weights/active --count-params --require-non-empty
```

Kết quả chuẩn của phiên bản `v2` hiện tại:
- `total_bytes`: `99123444` (`99.12 MB` thập phân / `94.53 MiB` nhị phân)
- `total_params`: `24736418` (`24,736,418` tham số)
- `within_target`: `true` (dưới mục tiêu `100.0 MB` nhị phân)
- `within_budget`: `true` (dưới trần cứng `110.0 MB`)

---

## 6. Bước 4 — Khởi động Giao diện Web Studio

Chạy lệnh:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_studio.ps1
```

Nếu muốn đổi cổng (ví dụ `8899`) hoặc không muốn tự mở trình duyệt:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_studio.ps1 -BindHost 127.0.0.1 -Port 8899 -NoBrowser
```

*(Hoặc chạy bằng Python trực tiếp: `.venv\Scripts\python.exe -m studio.cli serve --host 127.0.0.1 --port 8765 --no-open`.)*

Sau đó mở trình duyệt và truy cập **`http://127.0.0.1:8765`**. Khi muốn tắt máy chủ web, quay lại cửa sổ PowerShell và nhấn **`Ctrl + C`**.

---

## Bước tiếp theo

Đọc tiếp [01 — Chuẩn bị nguồn dữ liệu thật, kiểm chứng pháp lý & Clean-Room](01_CHUAN_BI_NGUON_VA_PHAP_LY.md) để hiểu vì sao hệ thống đảm bảo sạch bản quyền và cách thêm/kiểm tra dữ liệu nguồn.
