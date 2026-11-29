# 06 — Từ Điển Bình Dân & Ví Dụ Thực Tế (Không Cần Biết Lập Trình)

> **Mục tiêu của bài này**: Giải thích toàn bộ **26 khái niệm kỹ thuật** xuất hiện trong hệ thống bằng **ngôn ngữ đời thường + ví dụ ngay trên chính dự án này + nơi nhìn thấy trên giao diện/thư mục**. Sau khi đọc xong, bạn có thể tự tin giải thích lại cách hệ thống hoạt động cho bất kỳ ai mà không cần đọc code.

---

## Nhóm 1 — Bộ não AI ~100 MB & Huấn luyện từ đầu

### 1. Trọng số (Weights / tệp `.pt`)
- **Giải thích bình dân**: Giống như **cuốn sổ ghi chép kinh nghiệm** của người họa sĩ hay nhạc sĩ AI. Sau khi luyện tập trên dữ liệu, mọi kinh nghiệm được lưu thành các con số trong tệp `.pt`.
- **Ví dụ trong dự án**: Toàn bộ hệ thống chỉ gồm 6 tệp ở `weights/active/` (`cond_vocab.pt`, `image_gen.pt`, `character_id.pt`, `scenery_depth.pt`, `video_motion.pt`, `music_audio.pt`) nặng tổng cộng **`99.12 MB`** (`99,123,444 bytes` / `94.53 MiB`).
- **Thấy ở đâu**: Tab **Huấn Luyện & Trọng Số** (`weights`) và thư mục `weights/active/`.

### 2. Tham số (Parameters)
- **Giải thích bình dân**: Là **từng núm vặn tinh chỉnh** nằm bên trong cuốn sổ trọng số. Càng nhiều núm vặn thì AI nhớ được nhiều chi tiết, nhưng máy nhẹ sẽ chạy chậm.
- **Ví dụ trong dự án**: Cả 6 mô-đun cộng lại chỉ có **`24,736,418` tham số** (dưới giới hạn `27,500,000`), đủ nhỏ để máy CPU `Core i3` với `3.87 GB RAM` chạy êm.
- **Thấy ở đâu**: Thanh trạng thái trên đầu Web UI (`24.74M tham số`) hoặc lệnh `audit-weights --count-params`.

### 3. Không gian tiềm ẩn (Latent Space)
- **Giải thích bình dân**: Giống như **bản vẽ phác thảo thu nhỏ bằng bút chì**. Thay vì vẽ ngay lên bức tranh to tốn sức, họa sĩ vẽ nháp trên tờ giấy nhỏ hơn 16 lần rồi mới phóng to tô màu.
- **Ví dụ trong dự án**: Ảnh `64x64` điểm ảnh được nén thành bản đồ phác thảo kích thước `8x16x16` giúp CPU xử lý nhanh hơn nhiều lần.
- **Thấy ở đâu**: Trong quy trình `ImgVAE` (`image_gen.pt`) khi chạy tạo ảnh/video.

### 4. CVAE (`ImgVAE` — Bộ nén & giải nén có điều kiện)
- **Giải thích bình dân**: Là **cặp kính thu nhỏ và phóng to** đi kèm ghi chú. Nó biết cách thu gọn bức ảnh thật vào bản phác thảo (`encode`) và mở lại từ bản phác thảo ra bức ảnh (`decode`).
- **Ví dụ trong dự án**: Mô-đun `ImgVAE` nằm trong tệp `image_gen.pt` (`34.07 MB` cùng với `ImgFlowUNet`). Sau huấn luyện `v2`, sai số vẽ lại ảnh `image_vae_recon_mse` giảm từ `0.203` xuống `0.014`.
- **Thấy ở đâu**: Bảng chỉ số Trước/Sau trong tab **Huấn Luyện & Trọng Số**.

### 5. Flow / Diffusion (`ImgFlowUNet`)
- **Giải thích bình dân**: Giống như **người điêu khắc gọt đẽo từng bước** từ một khối đá thô (nhiễu lốm đốm) dần trở thành bức tượng rõ nét qua `steps` bước (thường `8` đến `12` bước).
- **Ví dụ trong dự án**: Khi bạn nhập mô tả `"nhân vật đứng giữa núi tuyết"` với `steps=12`, `ImgFlowUNet` lặp 12 bước tinh chỉnh trên bản phác thảo trước khi giải nén ra ảnh `.png`.
- **Thấy ở đâu**: Ô **Số bước khử nhiễu (Steps)** trong tab **Xưởng Sáng Tạo**.

### 6. Cross-Attention & Khóa nhân vật (`Character Lock` / `z_id`)
- **Giải thích bình dân**: Giống như việc **ghim tấm ảnh thẻ căn cước của nhân vật lên góc bàn vẽ**. Dù đổi phông nền hay vẽ qua 8–30 khung hình video, họa sĩ luôn liếc nhìn tấm ảnh thẻ đó để vẽ đúng cùng một khuôn mặt/màu sắc.
- **Ví dụ trong dự án**: Bạn nhập `character_seed = 42` hoặc trích xuất tệp `character_embedding.json` (`z_id` gồm 192 con số) qua hành động `extract-char`, rồi gắn vào `Character Ref`. Hệ thống đo độ đồng nhất qua `char_consistency_mean`.
- **Thấy ở đâu**: Ô **Mã khóa nhân vật** / **Character Ref** ở tab **Xưởng Sáng Tạo**.

### 7. Scenery Parallax (`Near / Mid / Far / Custom`)
- **Giải thích bình dân**: Giống như **sân khấu kịch có 3 lớp phông màn**: hàng cây ở gần (`near`), đồi cỏ ở giữa (`mid`) và dãy núi ở xa (`far`). Khi máy quay di chuyển ngang, vật ở gần trôi nhanh hơn núi ở xa tạo cảm giác chiều sâu 3D.
- **Ví dụ trong dự án**: `SceneryLayerNet` (`13.59 MB`) tạo 3 lớp tiền cảnh/trung cảnh/hậu cảnh và bản đồ độ sâu (`scenery_depth_mean`), phân biệt rõ cảnh gần và cảnh xa (`scenery_near_far_depth_gap` đạt `0.474` ở `v2`).
- **Thấy ở đâu**: Danh sách chọn **Phong cảnh (Scenery)** ở mục Ảnh và Video.

### 8. Temporal Motion & Nội suy (`2x / 4x`)
- **Giải thích bình dân**: Giống như **họa sĩ vẽ chuyển động trung gian cho phim hoạt hình**. Nếu bạn chỉ có 4 bức ảnh rời rạc, bộ nội suy `2x` hoặc `4x` sẽ tự vẽ thêm các bức ở giữa để chuyển động mượt mà không bị giật cục.
- **Ví dụ trong dự án**: `TemporalMotionNet` (`19.48 MB`) nhận khung hình neo rồi cuộn thành chuỗi khung hình video; khi nhập video có sẵn, chọn `interpolate_factor = 2` hoặc `4`.
- **Thấy ở đâu**: Ô **Làm mượt chuyển động (Nội suy)** trong tab Video (chế độ Nhập có sẵn).

### 9. DDSP / Mel Vocoder (`MelGenerator + MelToWaveVocoder`)
- **Giải thích bình dân**: Giống như quy trình của nhạc sĩ: bước 1 **viết bản khuông nhạc bằng hình ảnh** (gọi là phổ Mel 64 dải tần), bước 2 **chuyển bản khuông nhạc đó thành sóng âm thanh thật** phát ra loa.
- **Ví dụ trong dự án**: `music_audio.pt` (`15.96 MB`) tạo âm thanh ở `22,050 Hz` rồi nâng chuẩn lên `44,100 Hz` để bạn nghe trực tiếp hoặc ghép làm nhạc nền video.
- **Thấy ở đâu**: Mục **Âm nhạc (Music)** trong tab **Xưởng Sáng Tạo**.

### 10. Huấn luyện lại từ đầu (`Scratch Retraining`, `init_mode="scratch"`)
- **Giải thích bình dân**: **Xóa trắng toàn bộ trí nhớ cũ** của mô hình, bắt đầu lại từ tờ giấy trắng và chỉ cho học trên dữ liệu sạch đã kiểm chứng trong dự án — không dùng "trí nhớ lén" tải sẵn từ internet.
- **Ví dụ trong dự án**: Phiên bản `v1` (`seed=42`, `2 epochs`) và `v2` (`seed=1337`, `4 epochs`) đều được huấn luyện hoàn toàn từ đầu bằng `train-scratch --init-mode scratch`.
- **Thấy ở đâu**: Tab **Huấn Luyện & Trọng Số** (`weights/registry.json`).

### 11. Seed (Hạt giống ngẫu nhiên)
- **Giải thích bình dân**: Giống như **mã số quay thưởng cố định**. AI tạo ảnh/nhạc cần một điểm xuất phát ngẫu nhiên; nếu bạn giữ nguyên `seed=42` và cùng mô tả, máy sẽ tạo lại đúng kết quả y hệt lần trước để dễ đối chiếu.
- **Ví dụ trong dự án**: `v1` dùng `seed=42`, `v2` dùng `seed=1337`; tạo ảnh/video mặc định dùng `seed=42`.
- **Thấy ở đâu**: Ô **Hạt giống (Seed)** trong các biểu mẫu tạo sinh và huấn luyện.

### 12. Before / After & Delta Metrics (`comparison_log.json`)
- **Giải thích bình dân**: Giống như **bảng điểm thi đầu vào (`Before`) và thi tốt nghiệp (`After`)** của mô hình, kèm cột hiệu số (`Delta`) để bạn kiểm chứng mô hình thực sự tiến bộ sau khi học.
- **Ví dụ trong dự án**: Ở phiên bản `v2`, lỗi vẽ ảnh `image_vae_recon_mse` giảm từ `0.202577` xuống `0.014216` (`Delta = -0.188361`), lỗi chuyển động video giảm từ `0.130887` xuống `0.004922`.
- **Thấy ở đâu**: Bảng **Đối Chiếu Trước / Sau** ở cuối tab **Huấn Luyện & Trọng Số**.

---

## Nhóm 2 — Video, Âm thanh & Chuẩn Mạng Xã Hội

### 13. Frame (Khung hình) & Timeline (`timeline.json`)
- **Giải thích bình dân**: Video thực chất là một **cuốn sổ lật tay (flipbook)** gồm nhiều bức ảnh tĩnh xếp nối tiếp nhau. Mỗi bức ảnh là một **Frame**, còn **`timeline.json`** là trang mục lục ghi thứ tự từng bức.
- **Ví dụ trong dự án**: Tạo video `8` khung hình sẽ sinh ra `frame_0001.png` đến `frame_0008.png` trong `workspace/projects/<tên_dự_án>/frames/`.
- **Thấy ở đâu**: Tab **Trình Sửa Khung Hình** (`frames`).

### 14. FPS (Frames Per Second — Khung hình trên giây)
- **Giải thích bình dân**: Là **tốc độ lật trang sổ trong 1 giây**. `12 fps` nhẹ cho bản nháp xem thử; `30 fps` mượt mà chuẩn đăng mạng xã hội.
- **Ví dụ trong dự án**: Các Social Preset chuẩn (`vertical_9_16`, `youtube_16_9`...) dùng `30 fps`, còn bản nháp nhanh mặc định trong UI dùng `12 fps`.
- **Thấy ở đâu**: Ô **Tốc độ khung hình (FPS)** khi tạo hoặc xuất video.

### 15. LUFS (`-14 LUFS / -1.0 dBTP`)
- **Giải thích bình dân**: Là **thước đo độ to nhỏ mà tai người thực sự cảm nhận được**. Nếu âm thanh quá nhỏ người xem không nghe rõ, quá to sẽ bị rè vỡ tiếng. TikTok/YouTube đều lấy mốc `-14 LUFS` làm chuẩn.
- **Ví dụ trong dự án**: Tùy chọn **Chuẩn hóa âm lượng -14 LUFS** (chế độ `audio_master`) tự cân chỉnh âm lượng về `-14.0 LUFS` và trần đỉnh `-1.0 dBTP` để không bị rè.
- **Thấy ở đâu**: Mục **Âm nhạc (Music)** và tệp `configs/presets.json`.

### 16. Social Presets (`9:16`, `1:1`, `4:5`, `16:9`, `audio_master`)
- **Giải thích bình dân**: Là **những khung cắt may đo sẵn** cho từng mạng xã hội, giúp bạn không phải tự nhớ kích thước chiều ngang/dọc hay tần số âm thanh.
- **Ví dụ trong dự án**:
  - `vertical_9_16`: Dọc toàn màn hình cho TikTok / Reels / Shorts (`1080x1920`, nháp `288x512`).
  - `ig_square_1_1`: Vuông cho Instagram (`1080x1080`, nháp `256x256`).
  - `ig_portrait_4_5`: Dọc cho bài đăng Instagram (`1080x1350`, nháp `256x320`).
  - `youtube_16_9`: Ngang màn ảnh rộng cho YouTube (`1920x1080`, nháp `512x288`).
  - `audio_master`: Chuẩn âm thanh `-14 LUFS`, `44,100 Hz`.
- **Thấy ở đâu**: Ô **Khung hình Mạng xã hội** trong tab Video và tệp `configs/presets.json`.

### 17. Fallback thuần Python (Pure-Python Fallback)
- **Giải thích bình dân**: Là **phương án dự phòng khi thiếu công cụ `ffmpeg.exe`**. Thay vì báo lỗi đứng máy, hệ thống tự dùng ngôn ngữ Python để xuất chuỗi ảnh `.png`, ảnh động `.gif`, video `.avi` và âm thanh `.wav`.
- **Ví dụ trong dự án**: Khi bật **Ép dùng bộ xuất thuần Python (`--force-fallback`)**, video xuất vào `exports/frames_export/<tên_xuất>/` kèm tệp `.gif` và `.avi` xem được ngay trên Web UI.
- **Thấy ở đâu**: Tùy chọn `Ép dùng bộ xuất thuần Python` trong tab Video / Trình sửa khung hình.

---

## Nhóm 3 — An Toàn Dữ Liệu, Ngoại Tuyến & Pháp Lý

### 18. SHA-256 (Dấu vân tay số)
- **Giải thích bình dân**: Là **mã căn cước 64 ký tự duy nhất của một tệp tin**. Chỉ cần có người sửa nhầm 1 chữ cái hoặc 1 điểm ảnh trong tệp, dãy `SHA-256` sẽ thay đổi hoàn toàn để máy phát hiện ngay tệp đã bị biến đổi.
- **Ví dụ trong dự án**: Mọi trọng số (`weights/active_manifest.json`), khung hình (`timeline.json`), nguồn dữ liệu (`sources/manifest.json`) và gói sao lưu (`backup_manifest.sha256`) đều được kiểm tra bằng `SHA-256`.
- **Thấy ở đâu**: Cột `SHA-256` ở tab Trọng Số và nhãn `SHA-256: Khớp toàn vẹn` ở tab Khung Hình.

### 19. JSON & Schema (`ui_layout.json`, `ui_layout.schema.json`)
- **Giải thích bình dân**: **JSON** là một **bảng biểu điền thông tin có quy củ** (giống tờ khai gồm tên mục và giá trị). Còn **Schema** là **bản nội quy chấm bài**: nếu bạn điền chữ vào ô bắt buộc là số, bản Schema sẽ gạch đỏ từ chối ngay.
- **Ví dụ trong dự án**: Bạn tùy chỉnh giao diện ngay trên tab **Sao Lưu & Giao Diện** (hệ thống tự lưu vào `studio/ui/config/ui_layout.json` sau khi kiểm tra theo `studio/ui/ui_layout.schema.json`).
- **Thấy ở đâu**: Tab **Sao Lưu & Giao Diện** (`ops`).

### 20. Rollback (Hoàn tác an toàn)
- **Giải thích bình dân**: Là **nút "quay ngược thời gian" tự động**. Nếu thao tác mới bị lỗi hoặc nhập sai cấu hình, hệ thống lập tức trả mọi tệp về bản tốt gần nhất trước đó để phần mềm không bao giờ bị hỏng.
- **Ví dụ trong dự án**: Nhập sai `ui_layout.json` -> tự hoàn tác về `ui_layout.last_good.json`. Đổi phiên bản trọng số bị lỗi -> tự giữ nguyên bản đang chạy tốt.
- **Thấy ở đâu**: Nút **Thử nghiệm Lỗi Schema (Kiểm chứng Tự Hoàn Tác)** trong tab `ops`.

### 21. Copy-on-Write (`raw_frames/`)
- **Giải thích bình dân**: Nguyên tắc **"chụp ảnh bản gốc cất vào két sắt trước khi đặt bút sửa"**. Khi bạn chưa sửa, hệ thống dùng bản hiện tại; ngay khoảnh khắc bạn bấm Sửa/Xóa/Đảo khung hình lần đầu, bản gốc tự động được khóa an toàn vào `raw_frames/`.
- **Ví dụ trong dự án**: Dù bạn xóa nhầm hay thay đổi hết các khung hình trong `workspace/projects/<tên_dự_án>/frames/`, bộ ảnh gốc vẫn còn nguyên trong `raw_frames/`.
- **Thấy ở đâu**: Nhãn `Bản gốc raw_frames/ đã bảo vệ` trong tab **Trình Sửa Khung Hình**.

### 22. Backup & Restore (`--dry-run` & `auto_pre_restore_*`)
- **Giải thích bình dân**: **Backup** là đóng gói toàn bộ đồ đạc vào một chiếc vali `.zip` có niêm phong vân tay `SHA-256`. **Restore** có 2 lớp bảo vệ: **kiểm tra thử không mở khóa (`dry-run`)** và **tự chụp ảnh hiện trạng (`auto_pre_restore_*`) trước khi dọn đồ mới vào**.
- **Ví dụ trong dự án**: Khôi phục tệp `.zip` luôn tạo ra `backups/auto_pre_restore_<thời_gian>/snapshot.zip` rồi tự chạy lại `verify-offline`.
- **Thấy ở đâu**: Tab **Sao Lưu & Giao Diện** (`ops`).

### 23. SPDX & Giấy phép (`CC0`, `CC-BY`, `MIT`, `NC`, `ND`)
- **Giải thích bình dân**: Là **nhãn mác quy định quyền sử dụng hợp pháp** gắn trên ảnh, nhạc, mã nguồn trên mạng:
  - `CC0-1.0` / `PDM-1.0`: Miễn phí hoàn toàn, dùng mọi mục đích.
  - `CC-BY` / `MIT` / `Apache-2.0` / `BSD-3-Clause`: Được dùng cả thương mại, chỉ cần ghi tên tác giả/nguồn.
  - `NC` (Non-Commercial): **Cấm dùng thương mại** -> bị hệ thống chặn (`MAESTRO`, `MTG-Jamendo`).
  - `ND` (No-Derivatives): **Cấm chỉnh sửa/tạo sản phẩm mới** -> bị hệ thống chặn (`dSprites`).
- **Ví dụ trong dự án**: 19 mục trong `sources/manifest.json` chỉ dùng giấy phép hợp lệ; 4 bộ bẫy `MAESTRO`, `MTG-Jamendo`, `dSprites`, `GTZAN` bị chặn trong `sources/blocked_patterns.json`.
- **Thấy ở đâu**: Tab **Kiểm Chứng Nguồn** (`sources`).

### 24. AST & 5-gram Clean-Room (`check-originality`)
- **Giải thích bình dân**: Giống như **máy soi cấu trúc câu văn chống đạo văn**. Máy bóc bỏ tên biến, chú thích của code Python để chỉ giữ lại "bộ khung ngữ pháp" (AST), rồi cắt từng cụm 5 từ liên tiếp (5-gram) so sánh với các dự án GitHub tham khảo để chứng minh 100% logic được viết mới hoàn toàn.
- **Ví dụ trong dự án**: Lệnh `check-originality --src studio/` kiểm tra toàn bộ thư mục `studio/`; ngưỡng báo lỗi là `Jaccard >= 0.35` hoặc `>= 12` từ khóa liên tiếp giống nhau.
- **Thấy ở đâu**: Lệnh CLI `check-originality` và tệp `PROVENANCE.md`.

### 25. Offline Mode & Loopback (`127.0.0.1`)
- **Giải thích bình dân**: Chế độ **"rút dây mạng tuyệt đối"**. Hệ thống chặn toàn bộ cửa đi ra internet, chỉ mở duy nhất một **cổng nội bộ `127.0.0.1`** (chính máy tính của bạn tự nói chuyện với trình duyệt của bạn, dữ liệu không đi đâu ra ngoài).
- **Ví dụ trong dự án**: Biến `OFFLINE_MODE=1` chặn mọi `socket`/`urllib` ra ngoài; nếu ai cố chạy máy chủ web với `--host 0.0.0.0` (mở ra mạng ngoài) sẽ bị từ chối ngay.
- **Thấy ở đâu**: Nhãn xanh `Ngoại tuyến: BẬT (127.0.0.1)` trên góc phải Web UI.

### 26. RAM Đỉnh & Tải Lười (`Peak RSS`, `Lazy Unload`)
- **Giải thích bình dân**: **Tải lười (`Lazy Unload`)** giống như **bàn làm việc nhỏ gọn**: cần quyển sổ nào mới lấy lên bàn, dùng xong cất ngay xuống tủ trước khi lấy quyển khác. Nhờ vậy **RAM đỉnh (`Peak RSS`)** luôn thấp để máy `3.87 GB RAM` không bị tràn bộ nhớ.
- **Ví dụ trong dự án**: `ModelManager` chỉ giữ tối đa 2 mô-đun trong RAM cùng lúc; khi huấn luyện `v2` trên CPU, RAM đỉnh chỉ khoảng `696.93 MB` (dưới trần `1536 MB`).
- **Thấy ở đâu**: Nhãn `RAM: ... MB` trên thanh trạng thái và cột `RAM đỉnh` trong bảng huấn luyện.
