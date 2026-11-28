# Nhật ký phiên bản trọng số (CHANGELOG_VN)

## Phiên bản `v1` (2026-11-27T12:10:10Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=42`, `epochs=2`, `parent=khởi tạo ngẫu nhiên`
- **Quy mô trọng số**: `24,733,666` tham số | `99.11 MB` thập phân (`94.52 MiB`, `99,110,318 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `111.52s`, RAM đỉnh tiến trình `635.80 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.069383` -> `1.88126`
  - `audio_vocoder_stft_loss`: `4.789231` -> `2.930782`
  - `char_adapter_delta_mse`: `2.460243` -> `1.239034`
  - `char_cosine_margin`: `0.03308` -> `1.223127`
  - `cond_modality_margin`: `0.78409` -> `1.010481`
  - `image_flow_mse`: `1.25835` -> `1.298522`
  - `image_vae_recon_mse`: `0.149803` -> `0.017427`
  - `scenery_near_far_depth_gap`: `0.095197` -> `0.558869`
  - `scenery_val_l1`: `0.232503` -> `0.166806`
  - `video_interp_4x_mse`: `0.060551` -> `0.00431`
  - `video_motion_seq_mse`: `0.105378` -> `0.011562`

## Phiên bản `v2` (2026-11-27T12:14:23Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=1337`, `epochs=4`, `parent=v1`
- **Quy mô trọng số**: `24,733,666` tham số | `99.11 MB` thập phân (`94.52 MiB`, `99,110,318 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `229.23s`, RAM đỉnh tiến trình `690.53 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.056758` -> `1.869204`
  - `audio_vocoder_stft_loss`: `4.612528` -> `2.655533`
  - `char_adapter_delta_mse`: `3.04668` -> `0.910235`
  - `char_cosine_margin`: `0.014879` -> `0.046354`
  - `cond_modality_margin`: `0.744126` -> `1.119966`
  - `image_flow_mse`: `1.206095` -> `1.274121`
  - `image_vae_recon_mse`: `0.202577` -> `0.014216`
  - `scenery_near_far_depth_gap`: `-0.029467` -> `0.473698`
  - `scenery_val_l1`: `0.235476` -> `0.203583`
  - `video_interp_4x_mse`: `0.080197` -> `0.002107`
  - `video_motion_seq_mse`: `0.130887` -> `0.004922`
