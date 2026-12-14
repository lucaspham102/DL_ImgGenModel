# TỔNG HỢP SỐ LIỆU & NÂNG CẤP KỸ THUẬT CHO SLIDE THUYẾT TRÌNH (ĐỀ TÀI 4)

> **Nhánh làm việc:** `feat/final-polish` (tách từ `feat/demo-bonus`)  
> **Nguyên tắc thực nghiệm:** Không huấn luyện lại mô hình; mọi phép đo mới chạy từ các checkpoint đã chốt trong `outputs/checkpoints/` với `--seed 42` trên GPU `NVIDIA GeForce RTX 5060 Ti`.

---

## 1. Kiểm chứng số liệu gốc & Best Val Loss của VAE (`383.27`)

- **Xác minh VAE `best_val_loss`:**
  - Trong checkpoint `outputs/checkpoints/vae_celeba_best.pt`: `epoch = 40`, `step = 101,720`, `best_val_loss = 383.2683947400648` (làm tròn **383.27**).
  - Khớp 100% với dòng Epoch 40 của `outputs/logs/vae_celeba_training_metrics.csv`:
    - `Train Loss = 385.10` (`Train Recon = 248.65`, `Train KL = 136.45`)
    - `Val Loss = 383.27` (`Val Recon = 247.16`, `Val KL = 136.11`)
- **Bảng chuẩn gốc trên 2,000 mẫu CelebA Test (`outputs/eval_*_celeba.json`):**

| Mô hình / Cấu hình | Tham số | FID ($\downarrow$) | Độ trễ (`ms/img`, $\downarrow$) | Thông lượng (`img/s`, $\uparrow$) | Pairwise LPIPS ($\uparrow$) | Pairwise L2 ($\uparrow$) | Pixel Std ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VAE** (`z=128`, Ep. 40) | 2.35M (`2,354,499`) | 64.678 | 0.207 | 4,824.74 | 0.2441 | 31.5159 | 0.2005 |
| **DCGAN** (`nz=100`, Ep. 25) | 6.34M (`6,342,272`; G: `3,576,704`) | 32.847 | **0.094** | **10,593.31** | 0.3003 | **34.6357** | **0.2211** |
| **DDPM-500** (EMA, Ep. 22) | 6.92M (`6,922,499`) | 29.659 | 317.011 | 3.15 | **0.3124** | 31.4776 | 0.2023 |
| **DDIM-100** ($\eta=1.0$, EMA) | 6.92M | **29.086** | 63.290 | 15.80 | 0.3042 | 30.7834 | 0.1965 |
| **DDIM-50** ($\eta=1.0$, EMA) | 6.92M | 30.819 | 31.894 | 31.35 | 0.2910 | 29.8180 | 0.1900 |
| **DDIM-50** ($\eta=0.0$, ODE, EMA) | 6.92M | 40.959 | 30.919 | 32.34 | 0.3421 | 27.1720 | 0.1730 |

---

## 2. Chỉ số bám sát mắt người: CMMD & CLIP-IQA (`outputs/eval_perceptual_summary.json`)

- **Cấu hình đo (`scripts/eval_perceptual_metrics.py --seed 42`):**
  - Backbone CLIP: `openai/clip-vit-large-patch14-336` trên 2,000 ảnh CelebA Test và 2,000 ảnh sinh mỗi mô hình.
  - **CMMD** (Jayasumana et al., CVPR 2024): RBF kernel $\sigma = 10.0$, $\text{scale} = 1000.0$, sử dụng CLIP image embeddings chuẩn hóa L2 (`normalized_embeddings = true`). Sanity check chia đôi 2,000 ảnh thật (1,000 vs 1,000): `real_split_cmmd_1k_vs_1k = -0.0007` ($\approx 0$).
  - **CLIP-IQA**: zero-shot softmax (`logit_scale = 100.0`) giữa prompt tích cực (`"a high quality, sharp, realistic photo of a human face"`) và prompt tiêu cực (`"a blurry, distorted, low quality, artificial face"`).

| Nguồn / Mô hình | FID ($\downarrow$) | CMMD ($\downarrow$) | CLIP-IQA Mean ± Std ($\uparrow$) | CLIP-IQA Median | P10 / P90 | Cosine Margin Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real CelebA Test (Upper Bound)** | — | `-0.0007` *(1k vs 1k)* | **0.7745 ± 0.2185** | 0.8573 | 0.4442 / 0.9709 | +0.01691 |
| **VAE** (`vae_celeba_best.pt`) | 64.678 | 2.3992 | 0.8761 ± 0.1549 | 0.9381 | 0.6766 / 0.9846 | +0.02563 |
| **DCGAN** (`dcgan_celeba_last.pt`, Ep 25) | 32.847 | 1.4228 | 0.5280 ± 0.2332 | 0.5336 | 0.1992 / 0.8320 | +0.00130 |
| **SmallDDPM (DDIM-50, $\eta=0.0$, ODE, EMA)** | 40.959 | 1.1701 | 0.6271 ± 0.2307 | 0.6651 | 0.2738 / 0.9029 | +0.00666 |
| **SmallDDPM (DDIM-100, $\eta=1.0$, SDE, EMA)** | **29.086** | **0.8774** | **0.7366 ± 0.1983** | 0.7923 | 0.4451 / 0.9419 | +0.01294 |

### Luận điểm rút ra cho Slide thuyết trình (Metric Disagreement & ODE vs. SDE):
1. **CMMD vạch trần điểm yếu mà FID bỏ sót giữa DCGAN và DDPM:** Trên FID, DCGAN (`32.85`) đứng rất gần DDIM-100 (`29.09`) và thắng DDIM-50 ODE (`40.96`). Nhưng trên **CMMD** (không gian CLIP giàu ngữ nghĩa), **DDIM-100 SDE (`0.8774`)** tốt hơn **DCGAN (`1.4228`)** tới **38.3%**, và ngay cả **DDIM-50 ODE (`1.1701`)** cũng vượt DCGAN (`1.4228`)! Trên **CLIP-IQA**, DCGAN tụt xuống thấp nhất (`0.5280`) do tỷ lệ mẫu bị méo hình học / nhiễu cục bộ (thấy rõ ở hàng `Bottom-8 CLIP-IQA` trong `outputs/figures/fig_metric_disagreement.png`, `0.014–0.040`).
2. **Nghịch lý VAE trên CLIP-IQA (`0.8761` > Real `0.7745`) vs. CMMD (`2.3992` tệ nhất):** Vì VAE sinh khuôn mặt chính diện cân đối, ít nền rối và không bị vỡ cấu trúc cục bộ nên prompt cặp của CLIP-IQA ít phạt hơn ảnh Real có nhiều góc nghiêng/ánh sáng gắt (mà vẫn giữ `CMMD = 2.3992` cao nhất vì thiếu hẳn độ chi tiết tần số cao của phân phối thật). Đây là minh họa sắc bén cho lý do phải kết hợp **phân phối (CMMD)**, **thẩm mỹ đơn ảnh (CLIP-IQA)** và **đánh giá mù bằng mắt người**.
3. **ODE ($\eta=0.0$) vs. SDE ($\eta=1.0$):** Cả 3 thước đo độc lập (FID `40.96 → 29.09`, CMMD `1.1701 → 0.8774`, CLIP-IQA `0.6271 → 0.7366`) đều xác nhận việc bổ sung nhiễu ngẫu nhiên $\eta = 1.0$ (SDE) vượt trội hoàn toàn so với quỹ đạo tất định $\eta = 0.0$ (ODE).

---

## 3. Đánh giá định lượng RePaint Inpainting: `U=1` vs. `U=3` (`outputs/eval_repaint_ablation.json`)

- **Thiết lập (`scripts/eval_repaint_metrics.py`):** 50 ảnh đầu tập CelebA Test (`seed=42`), mô hình `ddpm_celeba_linear_best.pt` (EMA), `DDIM-50`, $\eta=1.0$, trên 4 mask preset (`Eyes`, `Mouth`, `Center Block`, `Right Half`).
- **Bảo toàn vùng không che (`L1 outside mask`):** `0.000000` ở mọi mask và mọi giá trị `U`.
- **Tốc độ đơn ảnh đại diện (`Eyes`):** `U=1` = `0.3777 s/img` | `U=3` = `1.1610 s/img` (~3.07×); theo batch 25 ảnh: `0.0343 s/img` (`U=1`) vs `0.0963 s/img` (`U=3`).

| Mask (Diện tích che) | Cấu hình | PSNR Full ($\uparrow$) | SSIM Full ($\uparrow$) | LPIPS Full ($\downarrow$) | PSNR Masked ($\uparrow$) | SSIM Masked ($\uparrow$) | LPIPS Masked ($\downarrow$) | Seam Biên L1 ($\downarrow$) | Sec/Img (Batch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eyes** (12.70%) | `U=1` | 27.416 | 0.9435 | 0.0247 | 18.453 | 0.5755 | 0.0497 | 0.04125 | 0.0384 |
| **Eyes** (12.70%) | **`U=3`** | **28.374** | **0.9517** | **0.0200** | **19.410** | **0.6255** | **0.0416** | **0.03345** | 0.0999 |
| **Mouth** (12.45%) | `U=1` | 28.012 | 0.9410 | 0.0158 | 18.964 | 0.5481 | 0.0376 | 0.04092 | 0.0353 |
| **Mouth** (12.45%) | **`U=3`** | **30.275** | **0.9568** | **0.0119** | **21.228** | **0.6588** | **0.0287** | **0.02923** | 0.1022 |
| **Center Block** (25.00%) | `U=1` | 22.611 | 0.8719 | 0.0529 | 16.591 | 0.5154 | 0.0857 | 0.04915 | 0.0337 |
| **Center Block** (25.00%) | **`U=3`** | **24.614** | **0.8995** | **0.0422** | **18.594** | **0.6052** | **0.0718** | **0.03243** | 0.0958 |
| **Right Half** (50.00%) | `U=1` | 14.280 | 0.6383 | 0.1292 | 11.270 | 0.2855 | 0.2173 | 0.04348 | 0.0300 |
| **Right Half** (50.00%) | **`U=3`** | **14.568** | **0.6646** | **0.1203** | **11.558** | **0.3335** | **0.2033** | **0.02712** | 0.0875 |
| **Trung bình 4 Mask** | `U=1` | 23.080 | 0.8487 | 0.0557 | 16.320 | 0.4811 | 0.0976 | 0.04370 | 0.0343 |
| **Trung bình 4 Mask** | **`U=3`** | **24.458** | **0.8681** | **0.0486** | **17.698** | **0.5557** | **0.0864** | **0.03056** | 0.0963 |
| **Chênh lệch ($\Delta = U_3 - U_1$)** | | **+1.378 dB** | **+0.0194** | **-0.0071** | **+1.378 dB** | **+0.0746** | **-0.0112** | **-0.01314 (-30.1%)** | +0.0620s |

---

## 4. Tiến trình hội tụ DCGAN (`outputs/logs/dcgan_celeba_history.csv` & `eval_dcgan_epoch*.json`)

| Mốc Epoch (Step) | FID ($\downarrow$) | Pairwise LPIPS ($\uparrow$) | `epoch/loss_D` | `epoch/loss_G` | `epoch/D_x` | `epoch/D_G_z` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Epoch 10 (12,710) | 40.417 | 0.2915 | 0.8138 | 2.7509 | 0.7074 | 0.1922 |
| Epoch 15 (19,065) | 34.939 | 0.2990 | 0.7254 | 3.2248 | 0.7545 | 0.1456 |
| Epoch 20 (25,420) | 34.279 | **0.3125** *(Peak)* | 0.6308 | 3.4916 | 0.7892 | 0.1105 |
| Epoch 25 (31,775) | **32.847** *(Best)* | 0.3003 | 0.5682 | 3.7710 | **0.8125** | **0.0873** |

- **Nhận xét:** Từ Epoch 20→25, FID tiếp tục giảm về mức tốt nhất (`32.85`), nhưng Pairwise LPIPS qua đỉnh `0.3125` (Ep 20) giảm nhẹ về `0.3003` (Ep 25) song song với `D(x) → 0.813` và `D(G(z)) → 0.087` — dấu hiệu Discriminator bắt đầu áp đảo nhẹ.

---

## 5. Nâng cấp mã nguồn & Gradio Demo đã hoàn thiện

1. **Tab 5 mới — Đánh giá mù bằng mắt người (`demo/tab_human_eval.py`, gắn vào `app.py`):**
   - Bộ 40 ảnh cố định (`seed=42`, phóng to `256×256`) trong `outputs/human_eval_pack/` kèm `manifest.json` ánh xạ ẩn: 10 Real (CelebA Test) + 10 VAE + 10 DCGAN + 10 DDPM (`DDIM-100, η=1.0, EMA`).
   - Giao diện Mobile-First, xáo ngẫu nhiên thứ tự theo phiên, ghi phiếu thread-safe vào `outputs/logs/human_eval_votes.csv`, Accordion real-time tính **Fooling Rate (%)** và **Mean MOS ± 95% CI**.
2. **Mở khóa Upload ảnh thật trong RePaint (`demo/tab_ddpm.py`):**
   - Bật `sources=("upload",)` trên `gr.ImageEditor`, giữ nguyên 8 nút preset CelebA Test.
   - Tự động phát hiện khuôn mặt bằng **OpenCV Haar Cascade** (`haarcascade_frontalface_default.xml`, OpenCV `4.14.0`) để căn chỉnh tỷ lệ tương đương CelebA `CenterCrop(148)->64×64` (fallback an toàn sang `CenterCrop` vuông nếu không thấy mặt) và hiện thông báo trạng thái rõ ràng.
3. **Đồng bộ VAE SLERP & `evaluate.py`:**
   - Nâng cấp `demo/tab_vae.py` từ `torch.lerp` sang **`slerp_latent`** (giữ nguyên tái tạo bằng $\mu(x)$).
   - Bổ sung `--seed` (mặc định `42`) gọi `set_seed` trong `evaluate.py`; cập nhật `measure_generation_speed` trong `utils/evaluation.py` tự lặp $\ge 10$ batch khi 1 batch $< 0.2\text{ s}$.

---

## 6. Danh sách đường dẫn hình ảnh & dữ liệu mới tạo

- **Hình ảnh mới (300 DPI, sẵn sàng chèn slide Canva):**
  - `outputs/figures/fig_fid_vs_human_metrics.png` — Biểu đồ 3 panel đối chiếu FID, CMMD và CLIP-IQA (kèm Real Upper Bound).
  - `outputs/figures/fig_metric_disagreement.png` — Lưới Top-8 vs Bottom-8 CLIP-IQA giữa DCGAN (Ep 25) và SmallDDPM (DDIM-100, $\eta=1.0$, EMA).
  - `outputs/figures/fig_dcgan_convergence.png` — Biểu đồ 2 panel hội tụ DCGAN (FID/LPIPS theo mốc Ep 10–25 & `D(x)` vs `D(G(z))` Ep 1–25).
  - `outputs/figures/fig_bonus_dcgan.png` — Hình Bonus DCGAN 3 phần: (a) Truncation $\psi$, (b) SLERP vs Tuyến tính kèm $\|z\|$, (c) Tiến hóa Epoch 15 → 20 → 25 kèm FID.
- **Dữ liệu JSON & Blind Human Eval Pack:**
  - `outputs/eval_perceptual_summary.json`
  - `outputs/eval_repaint_ablation.json`
  - `outputs/human_eval_pack/manifest.json` (+ 40 ảnh `item_01.png` .. `item_40.png`)
- **Script mới:**
  - `scripts/eval_perceptual_metrics.py`
  - `scripts/eval_repaint_metrics.py`
  - `scripts/plot_dcgan_convergence.py`
  - `demo/tab_human_eval.py`


---

## 7. Đánh giá mù bằng thị giác — VLM-as-a-Judge (`outputs/eval_vlm_judge_summary.json`)

- **Giao thức chấm mù (`outputs/logs/vlm_judge_raw.json`):** Quan sát độc lập từng ảnh (`256×256` phóng to từ `64×64`) trên toàn bộ 40 ảnh ẩn danh (`item_01`..`item_40`) trước khi mở khóa `manifest.json`.
- **Tương quan toàn cục (N=40) giữa CLIP-IQA và VLM MOS:** Spearman $\rho = -0.2976$ ($p = 0.0622$), cho thấy chỉ số zero-shot CLIP-IQA và đánh giá thị giác có độ lệch pha rõ rệt trên từng mẫu đơn lẻ.

| Nguồn ảnh | Số ảnh ($N$) | Đoán là Ảnh Thật / Fooling Rate ($\uparrow$) | Mean MOS ± 95% CI ($\uparrow$, 1–5) | Phân bố điểm MOS (1 / 2 / 3 / 4 / 5) | CLIP-IQA Subset Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real (CelebA Test)** | 10 | **100.0%** (`10/10` nhận đúng) | **4.90 ± 0.23** | 0 / 0 / 0 / 1 / 9 | 0.6362 |
| **SmallDDPM (`DDIM-100, η=1.0, EMA`)** | 10 | **30.0%** (`3/10` đánh lừa) | **2.90 ± 0.63** | 0 / 4 / 3 / 3 / 0 | 0.7088 |
| **DCGAN (`Ep 25`)** | 10 | 20.0% (`2/10` đánh lừa) | 2.50 ± 0.70 | 1 / 5 / 2 / 2 / 0 | 0.5290 |
| **VAE (`Ep 40`)** | 10 | 0.0% (`0/10` đánh lừa) | 2.10 ± 0.23 | 0 / 9 / 1 / 0 / 0 | **0.9314** |

### Lỗi giải phẫu thường gặp theo từng mô hình (tổng hợp từ `anatomy_note`)
- **VAE:** 10/10 mẫu bị mờ bệt toàn phần (mất chi tiết da, tóc, râu, răng), đường chân tóc và tai dễ hòa lẫn vào hậu cảnh (`9/10` mẫu đạt MOS 2).
- **DCGAN:** Hay gặp mất cân đối hai mắt (lệch kích thước, lệch màu, tròng mắt trắng bệt ở `item_05`, `item_18`, `item_32`), biến dạng cục bộ vùng mũi/kính (`item_12`, `item_21`) và cụm nhiễu màu loang ở góc nền (`item_11`, `item_20`).
- **SmallDDPM:** Ít vỡ giải phẫu mắt hơn DCGAN, nhưng vẫn gặp lỗi ở phụ kiện/góc nghiêng khó (kính râm lem vệt đỏ đen ở `item_31`, miệng méo ở `item_04`), một số mẫu da hơi trơn mịn hoặc vành tai biến dạng nhẹ (`item_07`, `item_27`).

### 3 `img_id` tiêu biểu cho sự lệch pha Metric máy vs. Cảm quan thị giác (Slide Phân tích)
1. **`item_03` (VAE) — `CLIP-IQA = 0.9796` vs. `VLM MOS = 2`, `guessed_real = false`:** CLIP-IQA chấm cao gần tuyệt đối vì mặt chính diện cân đối và không có nhiễu hạt cục bộ, nhưng mắt người nhận ra ngay bề mặt bị làm mờ bệt mất hoàn toàn chi tiết tóc và răng.
2. **`item_21` (DCGAN) — `CLIP-IQA = 0.7267` vs. `VLM MOS = 1`, `guessed_real = false`:** Chỉ số máy vẫn chấm khá cao nhờ sắc độ chân dung rõ, nhưng đánh giá thị giác phát hiện lỗi giải phẫu nặng (chóp mũi sụp thành hốc tối, mắt trái sụp mí, khăn đỏ loang màu).
3. **`item_35` (Real CelebA) — `CLIP-IQA = 0.4482` vs. `VLM MOS = 5`, `guessed_real = true`:** Ảnh chụp thật có nền trắng gắt và tông da sẫm khiến CLIP-IQA chấm thấp hơn nhiều so với ảnh mờ của VAE, trong khi mắt người chấm MOS tối đa `5/5` và nhận diện đúng là ảnh thật.

### Nâng cấp Tab 5 (`demo/tab_human_eval.py`) cho Mini Human Eval
- Mặc định phiên chấm mới: **20 ảnh** (`Nhanh (20 ảnh · ~60–90s)` — rút cân bằng 5 Real + 5 VAE + 5 DCGAN + 5 DDPM, xáo ngẫu nhiên theo từng phiên), vẫn giữ tùy chọn **`Đầy đủ (40 ảnh)`**.
- File dữ liệu bổ sung: `outputs/logs/vlm_judge_raw.json`, `outputs/eval_vlm_judge_summary.json`, `scripts/summarize_vlm_judge.py`.


---

## 8. Kết quả Blind Human Eval thực tế (`outputs/logs/human_eval_votes.csv`, `outputs/eval_human_summary.json`)

- **Quy mô thực tế:** `240` phiếu đánh giá mù từ `8` người chấm độc lập (`60` phiếu/nhóm ảnh).
- **Độ đồng thuận giữa các người chấm (Inter-rater Agreement):**
  - Tỷ lệ đồng thuận từng cặp trên phân loại Thật/AI (`guessed_real`): **`81.1%`** (`507 / 625` cặp ảnh chung).
  - Tỷ lệ điểm MOS chênh nhau $\le 1$ điểm giữa hai người chấm: **`70.6%`** (chênh trung bình `1.03` điểm).

| Nguồn ảnh | Số phiếu ($N$) | Đoán là Ảnh Thật / Fooling Rate ($\uparrow$) | Human MOS ± 95% CI ($\uparrow$, 1–5) | Phân bố điểm MOS (1 / 2 / 3 / 4 / 5) |
| :--- | :---: | :---: | :---: | :---: |
| **Real (CelebA Test)** | 60 | **78.3%** (`47/60`) | **4.32 ± 0.26** | 1 / 2 / 12 / 7 / 38 |
| **SmallDDPM (`DDIM-100, η=1.0, EMA`)** | 60 | **33.3%** (`20/60`) | **2.78 ± 0.36** | 13 / 13 / 20 / 2 / 12 |
| **VAE (`Ep 40`)** | 60 | 6.7% (`4/60`) | 2.72 ± 0.26 | 6 / 19 / 25 / 6 / 4 |
| **DCGAN (`Ep 25`)** | 60 | **0.0%** (`0/60`) | **1.95 ± 0.30** | 29 / 14 / 11 / 3 / 3 |

- **Khớp với VLM & CMMD:** Trên `240` phiếu người thật, **SmallDDPM** dẫn đầu về cả khả năng đánh lừa mắt người (**33.3%**) lẫn điểm thẩm mỹ (**2.78**), trong khi **DCGAN** tuy có FID thấp (`32.85`, gần DDPM) nhưng bị người thật chấm **0.0% đánh lừa** và MOS thấp nhất (**1.95**, `29/60` phiếu mức 1).
- **Trên 3 ca lệch pha tiêu biểu:** `item_03` (VAE, `n=7`): `28.6%` đoán thật, `MOS 4.14`; `item_21` (DCGAN, `n=6`): `0.0%` đoán thật, `MOS 1.17`; `item_35` (Real, `n=7`): `100.0%` đoán thật, `MOS 4.71`.
