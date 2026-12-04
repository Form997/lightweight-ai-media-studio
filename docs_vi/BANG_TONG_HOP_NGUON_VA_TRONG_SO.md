# Bảng Tổng Hợp Trọng Số & Nguồn Dữ Liệu Hợp Pháp

- **Phiên bản trọng số đang chạy:** `v5`
- **Tổng dung lượng trọng số:** `94.5315 MiB` (24,736,418 tham số)
- **Số nguồn dữ liệu huấn luyện thật:** `29`
- **Số kho GitHub tham khảo nguyên lý (không sao chép):** `8`

## 1. Bảng Trọng Số Có Thể Huấn Luyện Lại Từ Đầu

| Tệp trọng số | Dung lượng (MiB) | Vai trò | Huấn luyện từ đầu | SHA-256 |
| :--- | :---: | :--- | :---: | :--- |
| `character_id.pt` | 11.42 | Khóa nhận diện & giữ đồng nhất nhân vật xuyên suốt khung hình | Có | `b195bb5c` |
| `cond_vocab.pt` | 3.86 | Bộ mã hóa văn bản/mô tả điều kiện (prompt) | Có | `5cd0322d` |
| `image_gen.pt` | 32.49 | Tạo sinh & biến đổi ảnh 64x64 (VAE + Rectified-Flow U-Net) | Có | `8979d823` |
| `music_audio.pt` | 15.22 | Tạo sinh & xử lý âm nhạc / phổ âm thanh (Mel spectrogram) | Có | `2643162a` |
| `scenery_depth.pt` | 12.96 | Tách lớp chiều sâu phong cảnh gần / trung / xa / tùy chỉnh | Có | `d345a60c` |
| `video_motion.pt` | 18.58 | Dự đoán chuyển động & nội suy khung hình video (2x/4x) | Có | `12c84366` |

## 2. Bảng Nguồn Dữ Liệu Huấn Luyện Thật Đã Xác Minh

| Mã nguồn | Loại | Giấy phép | Mô tả nguồn gốc |
| :--- | :--- | :--- | :--- |
| `seed_img_scenery_far_1` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 Mountain_Landscape_2025.jpg |
| `seed_img_scenery_far_2` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 Mountain_landscape_in_kerala.jpg |
| `seed_img_scenery_near_1` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 Snowy_Forest_Path_in_Winter.jpg |
| `seed_img_scenery_near_2_v3` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 Forest River Landscape (v3 expansion) |
| `seed_img_scenery_far_3_v3` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 Ocean_coast_at_sunset_(Unsplash).jpg (v3 expansion) |
| `seed_img_char_1` | image | `CC0-1.0` | Wikimedia Commons / The Met CC0-1.0 Manuel Acuna portrait |
| `seed_img_char_2` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 Alex_cross_character_illustration.jpg |
| `seed_img_fashion_mnist_images` | image | `MIT` | Zalando Research Fashion-MNIST (MIT License) |
| `seed_img_fashion_mnist_labels` | image | `MIT` | Zalando Research Fashion-MNIST Labels (MIT License) |
| `seed_aud_guitar_wav` | audio | `CC-BY-SA-4.0` | Wikimedia Commons contributor (CC-BY-SA-4.0) Electric guitar lick WAV |
| `seed_aud_fx_wav` | audio | `CC0-1.0` | Wikimedia Commons CC0-1.0 Alaa1.wav |
| `seed_aud_synth_mp3` | audio | `CC0-1.0` | Freesound CC0-1.0 synth preview 51230 via Openverse |
| `seed_aud_ambient_mp3` | audio | `CC0-1.0` | Freesound CC0-1.0 ambient preview 223442 via Openverse |
| `seed_img_char_3_v4` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Equestrian Portrait of Cornelis (1639–1680) and Michiel Pompe van Meerdervoort (1638–1653) with Their Tutor and Coachman ("Starting for the Hunt") MET DP146442.jpg (v4 expansion) |
| `seed_img_char_4_v4` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Office of Great Peace Album of Opera Faces 1-02.jpg (v4 expansion) |
| `seed_img_scenery_far_4_v4` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Buddha In Mountains (Unsplash).jpg (v4 expansion) |
| `seed_aud_piano_wav_v4` | audio | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:LL-Q150 (fra)-Benoît Prieur-piano-bar.wav (v4 expansion) |
| `seed_img_char_5_v5` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Faces, Trees, Horses MET 217616.jpg (v5 expansion) |
| `seed_img_scenery_far_5_v5` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Golden city skyline (Unsplash).jpg (v5 expansion) |
| `seed_aud_voice_wav_v5` | audio | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Donk (D major).wav (v5 expansion) |
| `seed_img_char_batch_1` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Portrait of a Child MET 175451.jpg (batch expansion) |
| `seed_img_char_batch_2` | image | `CC0-1.0` | Wikimedia Commons CC0-1.0 File:Portrait of a Child MET 257493.jpg (batch expansion) |
| `seed_img_char_expr_happy_1` | image | `CC0-1.0` | Openverse CC0-1.0 (DWilliam's): d-woman [expression:happy] |
| `seed_img_char_expr_serious_1` | image | `CC0-1.0` | Openverse CC0-1.0 (Kristin Hardwick): Thinking Woman [expression:serious] |
| `seed_img_char_expr_surprised_1` | image | `CC0-1.0` | Openverse CC0-1.0 (Artem Beliaikin): Man with scotch tape [expression:surprised] |
| `seed_img_char_expr_angry_1` | image | `CC0-1.0` | Openverse CC0-1.0 (freestocks.org): Single male eye in black and white [expression:angry] |
| `seed_img_char_expr_sad_1` | image | `CC0-1.0` | Openverse CC0-1.0 (CC0 creator): Girl Portrait [expression:sad] |
| `seed_img_char_expr_laughing_1` | image | `CC0-1.0` | Openverse CC0-1.0 (Wonderlane): Smiling and celebrating, 4 guys in their sofa sled, couch surfing, winter wear,  [expression:laughing] |
| `seed_img_char_expr_thoughtful_1` | image | `CC0-1.0` | Openverse CC0-1.0 (₡ґǘșϯγ Ɗᶏ Ⱪᶅṏⱳդ): A picture of the future [expression:thoughtful] |

## 3. Bảng Kho GitHub Tham Khảo Nguyên Lý (Chỉ Học Hỏi)

| Mã tham khảo | Giấy phép | Mô tả |
| :--- | :--- | :--- |
| `ref_unnir_cvae` | `MIT` | unnir/cVAE (MIT declared in README.md) - architecture study only |
| `ref_julian_conv_vae` | `MIT` | julian-8897/conv-vae-pytorch (MIT LICENSE) - architecture study only |
| `ref_pytorch_examples_vae` | `BSD-3-Clause` | pytorch/examples vae subpath (BSD-3-Clause LICENSE) - architecture study only |
| `ref_teapearce_cond_diffusion` | `MIT` | TeaPearce/Conditional_Diffusion_MNIST (MIT LICENSE) - architecture study only |
| `ref_lucidrains_ddpm` | `MIT` | lucidrains/denoising-diffusion-pytorch (MIT LICENSE) - architecture study only |
| `ref_bharqav_tiny_diffusion` | `MIT` | bharqav/tiny-diffusion (MIT LICENSE) - architecture study only |
| `ref_karpathy_nanogpt` | `MIT` | karpathy/nanoGPT (MIT LICENSE) - architecture study only |
| `ref_magenta_ddsp` | `Apache-2.0` | magenta/ddsp (Apache-2.0 LICENSE) - architecture study only |
