# Nhật ký phiên bản trọng số (CHANGELOG_VN)

## Phiên bản `v1` (2026-11-28T11:01:00Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=42`, `epochs=2`, `parent=khởi tạo ngẫu nhiên`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,123,444 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `198.69s`, RAM đỉnh tiến trình `690.19 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.069383` -> `1.88126`
  - `audio_vocoder_stft_loss`: `4.789231` -> `2.930782`
  - `char_adapter_delta_mse`: `2.498205` -> `0.813635`
  - `char_cosine_margin`: `0.264758` -> `1.250753`
  - `cond_modality_margin`: `0.78409` -> `1.010481`
  - `image_flow_mse`: `3.851588` -> `1.298522`
  - `image_vae_recon_mse`: `0.149803` -> `0.017427`
  - `scenery_near_far_depth_gap`: `0.095197` -> `0.558869`
  - `scenery_val_l1`: `0.232503` -> `0.166806`
  - `video_interp_4x_mse`: `0.060551` -> `0.00431`
  - `video_motion_seq_mse`: `0.105378` -> `0.011562`

## Phiên bản `v2` (2026-11-28T11:07:15Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=1337`, `epochs=4`, `parent=v1`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,123,444 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `360.12s`, RAM đỉnh tiến trình `696.93 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.056758` -> `1.869204`
  - `audio_vocoder_stft_loss`: `4.612528` -> `2.655533`
  - `char_adapter_delta_mse`: `3.01667` -> `0.405135`
  - `char_cosine_margin`: `0.301549` -> `1.035242`
  - `cond_modality_margin`: `0.744126` -> `1.119966`
  - `image_flow_mse`: `4.294844` -> `1.274121`
  - `image_vae_recon_mse`: `0.202577` -> `0.014216`
  - `scenery_near_far_depth_gap`: `-0.029467` -> `0.473698`
  - `scenery_val_l1`: `0.235476` -> `0.203583`
  - `video_interp_4x_mse`: `0.080197` -> `0.002107`
  - `video_motion_seq_mse`: `0.130887` -> `0.004922`

## Phiên bản `v3` (2026-11-29T10:46:35Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=123`, `epochs=1`, `parent=v2`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,124,111 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `116.68s`, RAM đỉnh tiến trình `562.76 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.061403` -> `1.76565`
  - `audio_vocoder_stft_loss`: `5.254456` -> `3.720415`
  - `char_adapter_delta_mse`: `1.977161` -> `0.963335`
  - `char_cosine_margin`: `0.179864` -> `0.77474`
  - `cond_modality_margin`: `0.672822` -> `0.859122`
  - `image_flow_mse`: `3.184934` -> `1.161903`
  - `image_vae_recon_mse`: `0.22174` -> `0.030392`
  - `scenery_near_far_depth_gap`: `0.010707` -> `0.384893`
  - `scenery_val_l1`: `0.242128` -> `0.233972`
  - `video_interp_4x_mse`: `0.099259` -> `0.015125`
  - `video_motion_seq_mse`: `0.160497` -> `0.026631`

## Phiên bản `v4` (2026-12-03T03:08:09Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=2026`, `epochs=1`, `parent=v3`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,123,444 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `102.60s`, RAM đỉnh tiến trình `542.53 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.079719` -> `1.806812`
  - `audio_vocoder_stft_loss`: `4.753911` -> `3.317027`
  - `char_adapter_delta_mse`: `1.785575` -> `1.267505`
  - `char_cosine_margin`: `0.31126` -> `0.844156`
  - `cond_modality_margin`: `0.663763` -> `0.834261`
  - `image_flow_mse`: `3.307882` -> `1.268632`
  - `image_vae_recon_mse`: `0.181416` -> `0.028204`
  - `scenery_near_far_depth_gap`: `0.005362` -> `0.150852`
  - `scenery_val_l1`: `0.233541` -> `0.295959`
  - `video_interp_4x_mse`: `0.07094` -> `0.004866`
  - `video_motion_seq_mse`: `0.12202` -> `0.010451`

## Phiên bản `v5` (2026-12-04T12:31:58Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=2027`, `epochs=1`, `parent=v4`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,123,444 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `124.75s`, RAM đỉnh tiến trình `665.52 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.057112` -> `1.823836`
  - `audio_vocoder_stft_loss`: `4.654289` -> `2.522588`
  - `char_adapter_delta_mse`: `2.00021` -> `1.214658`
  - `char_cosine_margin`: `0.176987` -> `0.944075`
  - `cond_modality_margin`: `0.665181` -> `0.866279`
  - `image_flow_mse`: `3.246304` -> `1.323872`
  - `image_vae_recon_mse`: `0.182658` -> `0.026151`
  - `scenery_near_far_depth_gap`: `0.050985` -> `-0.034265`
  - `scenery_val_l1`: `0.238669` -> `0.247278`
  - `video_interp_4x_mse`: `0.083194` -> `0.016383`
  - `video_motion_seq_mse`: `0.138375` -> `0.026424`

## Phiên bản `v6` (2026-12-04T13:07:57Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=2028`, `epochs=1`, `parent=v5`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,124,111 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `140.39s`, RAM đỉnh tiến trình `852.20 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.051251` -> `1.988107`
  - `audio_vocoder_stft_loss`: `4.62724` -> `2.822517`
  - `char_adapter_delta_mse`: `2.234159` -> `1.411788`
  - `char_cosine_margin`: `0.231466` -> `0.585965`
  - `cond_modality_margin`: `0.665719` -> `0.924422`
  - `image_flow_mse`: `3.115866` -> `1.348895`
  - `image_vae_recon_mse`: `0.207038` -> `0.032202`
  - `scenery_near_far_depth_gap`: `0.039723` -> `0.343146`
  - `scenery_val_l1`: `0.234199` -> `0.208377`
  - `video_interp_4x_mse`: `0.058249` -> `0.009377`
  - `video_motion_seq_mse`: `0.107362` -> `0.019782`

## Phiên bản `v7` (2026-12-04T13:16:57Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=2029`, `epochs=2`, `parent=v6`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,123,444 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `244.91s`, RAM đỉnh tiến trình `941.46 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.10523` -> `1.791006`
  - `audio_vocoder_stft_loss`: `4.923934` -> `2.190487`
  - `char_adapter_delta_mse`: `2.053243` -> `0.990703`
  - `char_cosine_margin`: `0.253758` -> `1.038229`
  - `cond_modality_margin`: `0.736812` -> `1.058832`
  - `image_flow_mse`: `3.307097` -> `1.37098`
  - `image_vae_recon_mse`: `0.141494` -> `0.035252`
  - `scenery_near_far_depth_gap`: `-0.012623` -> `0.691696`
  - `scenery_val_l1`: `0.236096` -> `0.141009`
  - `video_interp_4x_mse`: `0.07214` -> `0.005107`
  - `video_motion_seq_mse`: `0.141345` -> `0.012036`

## Phiên bản `v8` (2026-12-13T08:00:57Z)
- **Chế độ khởi tạo**: `scratch` (huấn luyện mới từ đầu ngẫu nhiên, không nạp trọng số tiền huấn luyện)
- **Seed / Epochs / Phiên bản tham chiếu**: `seed=2030`, `epochs=2`, `parent=v7`
- **Quy mô trọng số**: `24,736,418` tham số | `99.12 MB` thập phân (`94.53 MiB`, `99,123,444 bytes`) — Đạt ngưỡng <= 100 MiB
- **Tài nguyên đo thực tế**: Thời gian `271.79s`, RAM đỉnh tiến trình `904.91 MB`
- **Trạng thái kích hoạt**: `Đã kích hoạt vào weights/active/`
- **Chỉ số kiểm chứng Trước -> Sau huấn luyện**:
  - `audio_mel_l1`: `3.056849` -> `1.931044`
  - `audio_vocoder_stft_loss`: `4.677669` -> `2.467768`
  - `char_adapter_delta_mse`: `1.575955` -> `0.723281`
  - `char_cosine_margin`: `0.25297` -> `0.629546`
  - `cond_modality_margin`: `0.676141` -> `0.911225`
  - `image_flow_mse`: `2.758995` -> `1.168704`
  - `image_vae_recon_mse`: `0.185981` -> `0.033199`
  - `scenery_near_far_depth_gap`: `-0.008996` -> `0.69824`
  - `scenery_val_l1`: `0.237276` -> `0.187018`
  - `video_interp_4x_mse`: `0.082578` -> `0.002076`
  - `video_motion_seq_mse`: `0.152894` -> `0.006342`
