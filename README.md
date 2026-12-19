# DL_ImgGenModel · Sinh ảnh khuôn mặt với VAE, DCGAN và SmallDDPM

![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.1-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-%3E%3D4.0-FF7C00?logo=gradio&logoColor=white)
![Resolution](https://img.shields.io/badge/Resolution-64%C3%9764%20RGB-08786E)
![Datasets](https://img.shields.io/badge/Datasets-CelebA%20%26%20Fashion--MNIST-2B6CB0)

Dự án Bài tập lớn môn Học sâu (Deep Learning) xây dựng từ đầu bằng PyTorch, huấn luyện, đối chiếu định lượng/định tính và triển khai demo tương tác cho ba họ mô hình sinh ảnh kinh điển trên ảnh màu `3 × 64 × 64`: **VAE**, **DCGAN** và **SmallDDPM** (kèm lấy mẫu nhanh **DDIM** tổng quát theo `η` và vẽ bù không cần huấn luyện lại **RePaint**). Pipeline dùng **Fashion-MNIST** để kiểm thử nhanh (sanity check) trước khi huấn luyện và đánh giá chính thức trên **CelebA**.

[1. Tổng quan](#1-tổng-quan) · [2. Kết quả thực nghiệm](#2-kết-quả-thực-nghiệm) · [3. Kiến trúc mô hình](#3-kiến-trúc-mô-hình) · [4. Cấu trúc thư mục](#4-cấu-trúc-thư-mục) · [5. Cài đặt môi trường](#5-cài-đặt-môi-trường) · [6. Chuẩn bị dữ liệu](#6-chuẩn-bị-dữ-liệu) · [7. Chạy thử và kiểm thử](#7-chạy-thử-và-kiểm-thử) · [8. Huấn luyện mô hình](#8-huấn-luyện-mô-hình) · [9. Đánh giá và vẽ biểu đồ](#9-đánh-giá-và-vẽ-biểu-đồ) · [10. Ứng dụng demo tương tác](#10-ứng-dụng-demo-tương-tác) · [11. Xử lý lỗi thường gặp](#11-xử-lý-lỗi-thường-gặp) · [12. Tài liệu tham khảo](#12-tài-liệu-tham-khảo)

## 1. Tổng quan

- **Ba mô hình sinh ảnh thuần PyTorch chuẩn hóa chung miền `[-1, 1]`**: **VAE** ([models/vae/vae.py](models/vae/vae.py)), **DCGAN** ([models/dcgan/dcgan.py](models/dcgan/dcgan.py)) và **SmallDDPM** ([models/ddpm/ddpm.py](models/ddpm/ddpm.py)).
- **Pipeline dữ liệu & huấn luyện thống nhất**: [data/dataloader.py](data/dataloader.py) chuẩn hóa CelebA và Fashion-MNIST về `(B, 3, 64, 64)`, hỗ trợ cố định seed tái lập, `subset`, cache kiểm tra ảnh hỏng, `resume` checkpoint đầy đủ (model, optimizer, scheduler, RNG) và ghi log W&B/TensorBoard qua [utils/logger.py](utils/logger.py).
- **Hệ thống đánh giá đa chiều**: Bên cạnh `FID`, tốc độ suy luận (`ms/img`, `img/s`) và độ đa dạng (`Pairwise LPIPS`, `Pairwise L2`, `Pixel Std`) trong [evaluate.py](evaluate.py), dự án bổ sung các thước đo bám sát thị giác người (`CMMD`, `CLIP-IQA`), `VLM-as-a-Judge`, và **đánh giá mù bằng mắt người (Blind Human Evaluation)** với dữ liệu công khai tại [outputs/eval_human_summary.json](outputs/eval_human_summary.json) và [outputs/logs/human_eval_votes.csv](outputs/logs/human_eval_votes.csv).
- **Các ứng dụng mở rộng & Web Demo Gradio 5 tab ([app.py](app.py))**:
  - So sánh song song 4 nguồn (Ảnh thật CelebA Test, VAE, DCGAN, SmallDDPM) kèm đo độ trễ thực tế.
  - Vẽ bù khuôn mặt **Zero-Training RePaint** hỗ trợ tải ảnh chân dung thật với căn chỉnh khuôn mặt 3 tầng (`2-Eye Align → Haar Calibrated → CenterCrop`).
  - Trực quan hóa quá trình khử nhiễu `x_T → x_0` cho `DDIM` và `DDPM-500`.
  - Chỉnh sửa thuộc tính khuôn mặt trên không gian tiềm ẩn VAE (*Nụ cười*, *Kính mắt*, *Tóc vàng*).
  - **DCGAN Studio** (*Truncation trick*, *SLERP vs Linear latent walk*, tiến hóa *Epoch 15 → 20 → 25*).
  - Tab đánh giá mù tối ưu cho điện thoại qua QR Code.

## 2. Kết quả thực nghiệm

Toàn bộ phép đo chính thức được thực hiện trên **2.000 mẫu** từ tập **CelebA Test** (partition `2`), cố định `--seed 42`, trên GPU `NVIDIA GeForce RTX 5060 Ti`.

### 2.1. So sánh định lượng giữa ba mô hình (Generative Learning Trilemma)

| Mô hình / Cấu hình | Tham số | FID (↓) | CMMD (↓) | CLIP-IQA (↑) | Pairwise LPIPS (↑) | Độ trễ `ms/img` (↓) | Thông lượng `img/s` (↑) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Real CelebA Test** *(Upper Bound)* | — | — | `-0.0007`* | `0.775 ± 0.219` | — | — | — |
| **VAE** (`z=128`, Ep. 40) | 2.35M | 64.68 | 2.399 | `0.876 ± 0.155` | 0.244 | 0.207 | 4,824.7 |
| **DCGAN** (`nz=100`, Ep. 25) | 6.34M | 32.85 | 1.423 | `0.528 ± 0.233` | 0.300 | **0.094** | **10,593.3** |
| **SmallDDPM** (`DDPM-500`, EMA, Ep. 22) | 6.92M | 29.66 | — | — | **0.312** | 317.011 | 3.15 |
| **SmallDDPM** (`DDIM-100`, `η=1.0`, SDE, EMA) | 6.92M | **29.09** | **0.877** | `0.737 ± 0.198` | 0.304 | 63.290 | 15.80 |
| **SmallDDPM** (`DDIM-50`, `η=1.0`, SDE, EMA) | 6.92M | 30.82 | — | — | 0.291 | 31.894 | 31.35 |
| **SmallDDPM** (`DDIM-50`, `η=0.0`, ODE, EMA) | 6.92M | 40.96 | 1.170 | `0.627 ± 0.231` | 0.342 | 30.919 | 32.34 |

`*` Kiểm tra sanity check chia đôi 2.000 ảnh thật (`1.000 vs 1.000`) cho `CMMD = -0.0007 ≈ 0`. `CMMD` và `CLIP-IQA` dùng backbone `openai/clip-vit-large-patch14-336`. Với DCGAN, tổng tham số gồm Generator `3.58M` + Discriminator `2.77M`; khi suy luận chỉ chạy Generator.

### 2.2. Đánh giá mù bằng mắt người (Blind Human Evaluation)

Số liệu công khai tại [outputs/eval_human_summary.json](outputs/eval_human_summary.json) và [outputs/logs/human_eval_votes.csv](outputs/logs/human_eval_votes.csv) được thu thập trên bộ 40 ảnh ẩn danh [outputs/human_eval_pack/manifest.json](outputs/human_eval_pack/manifest.json) (10 ảnh/nguồn, `seed=42`, phóng to `256×256`): tổng **240 phiếu** từ **8 người chấm độc lập** (60 phiếu/nguồn). Độ đồng thuận liên người chấm đạt **81.1%** khi phân loại Ảnh Thật / AI Sinh và **70.6%** có điểm MOS chênh `≤ 1`.

| Nguồn ảnh | Số phiếu | Chọn Ảnh Thật / Fooling Rate (↑) | Human MOS ± 95% CI (1–5, ↑) |
| --- | ---: | ---: | :---: |
| **Real (CelebA Test)** | 60 | 78.3% *(nhận đúng ảnh thật)* | `4.32 ± 0.26` |
| **SmallDDPM** (`DDIM-100`, `η=1.0`, EMA) | 60 | **33.3%** | **`2.78 ± 0.36`** |
| **VAE** (`z=128`, Ep. 40) | 60 | 6.7% | `2.72 ± 0.26` |
| **DCGAN** (`nz=100`, Ep. 25) | 60 | 0.0% | `1.95 ± 0.30` |

### 2.3. Các phát hiện chính và Ablation

- **Generative Learning Trilemma & DDIM SDE vs ODE:** **DCGAN** đạt tốc độ sinh cực nhanh (`0.094 ms/img`, nhanh gấp ~3.370× so với `DDPM-500`) nhưng chất lượng cảm quan thấp do dễ méo giải phẫu cục bộ; **VAE** gọn nhẹ, không gian tiềm ẩn liên tục phù hợp tái tạo và chỉnh sửa thuộc tính nhưng ảnh bị mờ đặc trưng do tối ưu MSE (`FID 64.68`); **SmallDDPM** đạt chất lượng cao nhất và `DDIM-100 (η=1.0, SDE)` vừa tăng tốc **~5×** so với `DDPM-500`, vừa đạt `FID 29.09` tốt hơn cả `DDPM-500` (`29.66`) và vượt trội hẳn quỹ đạo tất định `DDIM-50 ODE (η=0.0)` trên cả 3 thước đo (`FID 40.96 → 29.09`, `CMMD 1.170 → 0.877`, `CLIP-IQA 0.627 → 0.737`).
- **Lệch pha chỉ số đánh giá (Metric Disagreement):** Dù `FID` xếp DCGAN (`32.85`) sát SmallDDPM (`29.09`), `CMMD` của SmallDDPM (`0.877`) tốt hơn DCGAN (`1.423`) tới **38.3%** và mắt người chấm DCGAN `0.0%` Fooling Rate (`MOS 1.95`). Ngược lại, `CLIP-IQA` chấm VAE (`0.876`) cao hơn cả ảnh thật (`0.775`) vì khuôn mặt chính diện trơn mịn ít bị prompt tiêu cực phạt, khẳng định cần kết hợp metric phân phối (`FID`/`CMMD`), thẩm mỹ đơn ảnh (`CLIP-IQA`) và đánh giá mù bằng mắt người.
- **Zero-Training RePaint Inpainting (`U=1` vs `U=3`):** Đánh giá trên 50 ảnh đầu CelebA Test (`DDIM-100`, `η=1.0`, EMA, 4 kiểu che *Eyes*, *Mouth*, *Center Block*, *Right Half*) cho thấy vùng ngoài mask được bảo toàn tuyệt đối (`L1 outside = 0.000000`), và cơ chế jump-back resampling `U=3` cải thiện trung bình **+1.36 dB** PSNR vùng che (`16.16 → 17.52 dB`, nhiều nhất ở *Center Block* với `+2.45 dB`), giảm **-0.0151** LPIPS vùng che (`0.0995 → 0.0844`) và giảm **30.6%** sai số đường ghép biên (`0.0434 → 0.0301`), đổi lại tăng thời gian chạy `2.95×` (`57.4 → 169.2 ms/ảnh` theo lô 25; đo đơn ảnh từ `0.64s` lên `1.91s`).
- **Hội tụ DCGAN (`Epoch 10 → 25`):** `FID` giảm liên tục (`40.42 → 34.94 → 34.28 → 32.85`), nhưng `Pairwise LPIPS` đạt đỉnh ở Epoch 20 (`0.3125`) rồi giảm nhẹ về `0.3003` ở Epoch 25 song song với `D(x) → 0.813` và `D(G(z)) → 0.087` (dấu hiệu Discriminator bắt đầu áp đảo nhẹ).

## 3. Kiến trúc mô hình

| Mô hình | File nguồn | Kiến trúc chính | Tổng tham số | Hàm mục tiêu | Điểm kỹ thuật nổi bật |
| --- | --- | --- | ---: | --- | --- |
| **VAE** | [models/vae/vae.py](models/vae/vae.py) | `ConvEncoder` (4 tầng Conv stride-2) + `ConvDecoder` (4 tầng `ConvTranspose2d`, `Tanh`) | `2,354,499` *(Enc: `1,437,728`, Dec: `916,771`)* | Negative ELBO (`SSE/ảnh + β·D_KL`) | Linear KL warm-up (`10` epochs), kẹp `logvar ∈ [-20, 10]`, `ReduceLROnPlateau`, `grad_clip=5.0`, chỉnh sửa thuộc tính tuyến tính trong không gian `μ(x)` |
| **DCGAN** | [models/dcgan/dcgan.py](models/dcgan/dcgan.py) | `Generator` (`nz=100 → 3×64×64`, `Tanh`) + `Discriminator` (5 tầng Conv stride-2, logit) | `6,342,272` *(G: `3,576,704`, D: `2,765,568`)* | `BCEWithLogitsLoss` (non-saturating G) | Theo Radford et al. (2015), khởi tạo `N(0, 0.02)`, không BatchNorm ở tầng đầu D, hỗ trợ one-sided label smoothing (`--real-label 0.9`) |
| **SmallDDPM** | [models/ddpm/ddpm.py](models/ddpm/ddpm.py) | `SmallUNet` 3 cấp `(64 → 128 → 256)` + `SelfAttention2d` 4-head ở bottleneck `8×8` | `6,922,499` | MSE noise prediction (`ε` vs `ε_θ`) | Lịch nhiễu `linear`/`cosine`, `T=500`, AMP tự động trên CUDA, `grad_clip=1.0`, EMA (`0.999`), lấy mẫu `DDPM`/`DDIM(η)`, trajectory và RePaint `inpaint()` |

Ghi chú thêm theo từng kiến trúc:

- **VAE:** `ConvEncoder` nén `3×64×64 → 32×32×32 → 64×16×16 → 128×8×8 → 256×4×4` rồi chiếu ra `fc_mu`, `fc_logvar` (`latent_dim=128`), dùng BatchNorm + LeakyReLU(0.2). `ConvDecoder` giải mã đối xứng và kết thúc bằng `Tanh`. Chỉnh sửa thuộc tính (*Smiling*, *Eyeglasses*, *Blond_Hair*) thực hiện qua [models/vae/attribute_editor.py](models/vae/attribute_editor.py).
- **DCGAN:** `Generator` đi từ `nz×1×1 → 512×4×4 → 256×8×8 → 128×16×16 → 64×32×32 → 3×64×64` (BatchNorm + ReLU, cuối `Tanh`); `Discriminator` không dùng Sigmoid cuối để ổn định số học với AMP. Tối ưu bằng Adam `lr=2e-4`, `betas=(0.5, 0.999)`.
- **SmallDDPM:** Sử dụng `SinusoidalTimeEmbedding`, `ResBlock` (GroupNorm + SiLU + time projection), upsample nearest kèm Conv `3×3`, lịch nhiễu `linear` (`1e-4 → 0.02`) hoặc `cosine`. Hỗ trợ ghi chuỗi khung hình khử nhiễu bằng `sample_with_trajectory()` và vẽ bù zero-training với jump-back resampling `U` bằng `inpaint()`.

## 4. Cấu trúc thư mục

```text
DL_ImgGenModel/
├── app.py                              # Điểm khởi chạy Gradio Interactive Demo (5 tab)
├── evaluate.py                         # Đánh giá chuẩn: FID, tốc độ suy luận, LPIPS/L2/Pixel Std
├── smoke_test.py                       # Kiểm thử đơn vị & tích hợp (DataLoader, VAE, DCGAN, Logger)
├── train_colab.ipynb                   # Notebook huấn luyện VAE trên Google Colab GPU
├── run_demo.ps1                        # Script PowerShell khởi chạy demo cục bộ / Gradio Share
├── requirements.txt                    # Danh sách thư viện Python
├── LOGGING.md                          # Hướng dẫn log thí nghiệm W&B & TensorBoard
├── README.md
├── data/
│   ├── dataloader.py                   # Pipeline nạp dữ liệu chung (CelebA & Fashion-MNIST)
│   ├── FashionMNIST/                   # (Local, gitignored) Dữ liệu tải tự động
│   └── celeba/                         # (Local, gitignored) Ảnh JPG & list_eval_partition.csv/.txt
├── models/
│   ├── vae/
│   │   ├── vae.py                      # Kiến trúc ConvEncoder, ConvDecoder, VAE & ELBO loss
│   │   ├── train.py                    # Script huấn luyện VAE
│   │   └── attribute_editor.py         # Điều chỉnh thuộc tính khuôn mặt trên không gian μ(x)
│   ├── dcgan/
│   │   ├── dcgan.py                    # Kiến trúc Generator, Discriminator, DCGAN
│   │   └── train.py                    # Script huấn luyện DCGAN
│   └── ddpm/
│       ├── ddpm.py                     # SmallUNet, SmallDDPM, DDIM(η) & RePaint inpaint()
│       └── train.py                    # Script huấn luyện SmallDDPM (AMP + EMA)
├── demo/
│   ├── model_loader.py                 # Lazy-load, cache model, warm-up CUDA & nạp ảnh mẫu
│   ├── tab_compare.py                  # Tab 1: So sánh song song 4 nguồn & bảng số liệu chuẩn
│   ├── tab_ddpm.py                     # Tab 2: RePaint Inpainting & Quá trình khử nhiễu
│   ├── tab_vae.py                      # Tab 3: Sinh mẫu, tái tạo, chỉnh thuộc tính & SLERP
│   ├── tab_dcgan.py                    # Tab 4: Sinh mẫu, Truncation, Nội suy & Epoch 15→25
│   └── tab_human_eval.py               # Tab 5: Đánh giá mù & thống kê Fooling Rate / MOS
├── utils/
│   ├── evaluation.py                   # Hàm tính FID, đo tốc độ, Pairwise LPIPS/L2/Pixel Std
│   ├── logger.py                       # API chung cho W&B/TensorBoard, save/load checkpoint, seed
│   ├── plot_comparison_report.py       # Xuất hình so sánh 3 mô hình (300 DPI)
│   └── plot_ddpm_report.py             # Xuất hình loss curve & ablation DDPM/DDIM (300 DPI)
├── scripts/
│   ├── calibrate_celeba_align.py       # Hiệu chuẩn tọa độ căn chỉnh mắt/mặt trên CelebA Test
│   ├── e2e_test_demo.py                # Kiểm thử E2E HTTP/SSE toàn bộ 5 tab Gradio
│   ├── eval_perceptual_metrics.py      # Đo CMMD & CLIP-IQA (CLIP ViT-L/14-336)
│   ├── eval_repaint_metrics.py         # Đánh giá định lượng RePaint (U=1 vs U=3)
│   ├── generate_inpainting_figure.py   # Xuất hình báo cáo RePaint Inpainting (300 DPI)
│   ├── make_qr.py                      # Tạo ảnh QR Code cho link demo công khai
│   ├── make_vlm_disagreement_figure.py # Xuất hình 3 ca lệch pha CLIP-IQA vs VLM MOS
│   ├── plot_dcgan_convergence.py       # Vẽ biểu đồ hội tụ DCGAN (FID, LPIPS, D(x), D(G(z)))
│   ├── summarize_vlm_judge.py          # Tổng hợp kết quả chấm mù VLM-as-a-Judge
│   ├── test_ddpm_inpaint.py            # Kiểm thử hồi quy DDPM, mask consistency & demo headless
│   └── vae_attributes.py               # Trích xuất vector thuộc tính khuôn mặt cho VAE
└── outputs/
    ├── eval_human_summary.json         # (Tracked) Tổng hợp kết quả Blind Human Eval
    ├── human_eval_pack/                # (Tracked) manifest.json + 40 ảnh item_01.png..item_40.png
    ├── logs/
    │   └── human_eval_votes.csv        # (Tracked) 240 phiếu đánh giá mù thực tế
    ├── checkpoints/                    # (Local, gitignored) Trọng số mô hình .pt
    ├── attributes/                     # (Local, gitignored) Vector thuộc tính VAE
    ├── figures/                        # (Local, gitignored) Biểu đồ & hình báo cáo 300 DPI
    ├── samples/                        # (Local, gitignored) Lưới ảnh mẫu sinh ra khi chạy
    └── eval_*.json                     # (Local, gitignored) File JSON kết quả đánh giá
```

## 5. Cài đặt môi trường

Chuẩn bị **Git** và **Python 3.11+** (dự án đã kiểm thử tới Python 3.14). CPU đủ để kiểm tra chức năng; nên dùng **GPU NVIDIA (CUDA)** khi huấn luyện trên CelebA (đặc biệt với DDPM) và khi chạy demo mượt. Các script tự động chọn CUDA nếu PyTorch nhận GPU, nếu không sẽ chạy trên CPU.

Nếu chưa có mã nguồn, clone repo và di chuyển vào thư mục gốc (chứa `requirements.txt` và `evaluate.py`):

```bash
git clone https://github.com/lucaspham102/DL_ImgGenModel.git
cd DL_ImgGenModel
```

### Tạo và kích hoạt môi trường ảo

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
```

**Linux hoặc macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Mỗi khi mở terminal mới, hãy kích hoạt lại môi trường. Nếu PowerShell chặn `Activate.ps1`, có thể thay `python` trong các lệnh bên dưới bằng `.\.venv\Scripts\python.exe`.

### Cài thư viện và kiểm tra thiết bị

1. Cập nhật `pip`: `python -m pip install --upgrade pip`.
2. Nếu dùng GPU NVIDIA, chọn hệ điều hành, Pip, Python và phiên bản CUDA phù hợp tại [PyTorch Get Started](https://pytorch.org/get-started/locally/), rồi cài `torch` và `torchvision` theo lệnh mà trang cung cấp. Nếu dùng CPU, bỏ qua bước này.
3. Cài các gói trong [requirements.txt](requirements.txt) và kiểm tra môi trường:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print('PyTorch', torch.__version__, 'torchvision', torchvision.__version__); print('Device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('GradScaler', hasattr(torch.amp, 'GradScaler'))"
```

Nếu định huấn luyện DDPM, cần đảm bảo dòng kiểm tra in ra `GradScaler True` (script gọi `torch.amp.GradScaler` kể cả khi tắt AMP). Nếu thiếu API này, hãy cập nhật đồng thời `torch` và `torchvision` theo bước 2.

## 6. Chuẩn bị dữ liệu

Cả ba mô hình dùng chung [data/dataloader.py](data/dataloader.py). Ảnh đầu ra có dạng `(batch, 3, 64, 64)` chuẩn hóa trong miền `[-1, 1]`. Hàm `denormalize(x)` (bí danh `to_01`) chuyển tensor về `[0, 1]` để lưu hoặc hiển thị ảnh.

| Giá trị `--dataset` | Train | Validation | Test | Tiền xử lý |
| --- | ---: | ---: | ---: | --- |
| `fashion_mnist` | 54,000 | 6,000 | 10,000 | Phóng ảnh xám `28 × 28` lên `64 × 64` và nhân thành 3 kênh RGB |
| `celeba` | 162,770 | 19,867 | 19,962 | Cắt giữa `148 × 148`, đổi kích thước về `64 × 64`, chỉ lật ngang ngẫu nhiên khi train |

### Fashion-MNIST

```bash
python -m data.dataloader fashion_mnist
```

Torchvision tự tải dữ liệu vào `data/FashionMNIST/`, tách 6.000 ảnh từ 60.000 ảnh train gốc làm validation, giữ nguyên tập test và lưu lưới mẫu tại `outputs/samples/sample_fashion_mnist.png`.

### CelebA tự động qua KaggleHub

```bash
python -m data.dataloader celeba
```

Nếu chưa thấy file `.jpg` dưới `data/celeba/`, loader sẽ dùng `kagglehub` tải [CelebA trên Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) và đọc trực tiếp từ thư mục cache mà KaggleHub trả về. Nếu Kaggle yêu cầu xác thực, chạy `python -c "import kagglehub; kagglehub.login()"` rồi thử lại.

### CelebA có sẵn trên máy

Nếu đã có `celeba.tar`, kiểm tra cấu trúc bên trong bằng `tar -tf celeba.tar`. Nếu các mục bắt đầu bằng `celeba/`, chạy `tar -xf celeba.tar -C data`. Nếu tệp nén chứa trực tiếp `img_align_celeba/` và metadata, tạo thư mục `data/celeba/` trước rồi giải nén vào đó:

```text
data/
├── dataloader.py
├── FashionMNIST/
└── celeba/
    ├── list_eval_partition.csv
    └── img_align_celeba/
        ├── 000001.jpg
        ├── 000002.jpg
        └── ...
```

- Loader tìm đệ quy và chấp nhận cả `list_eval_partition.csv` lẫn `list_eval_partition.txt` (`0`=train, `1`=validation, `2`=test). Giữ nguyên tên ảnh để khớp metadata.
- Chỉ cần có một ảnh `.jpg` cục bộ, loader sẽ ưu tiên thư mục đó và không tự tải bù từ Kaggle.
- Chạy `python -m data.dataloader celeba` để kiểm tra. Lần đầu có thể mất thời gian vì loader kiểm tra từng ảnh rồi lưu `.celeba_validation_cache.json`. Đối chiếu số ảnh với bảng trên và mở `outputs/samples/sample_celeba.png`.
- Khi huấn luyện có thể chỉ định thư mục khác qua `--data-root <PATH>`. Tuy nhiên, **`evaluate.py` luôn đọc `./data`** và demo/script đánh giá đọc `data/celeba/test` (hoặc `data/celeba/img_align_celeba`), vì vậy nên đặt hoặc liên kết thư mục CelebA tại `data/celeba/`.

Khi chỉ cần kiểm tra nhanh một tập ảnh con chưa đầy đủ bằng Python API:

```python
from data.dataloader import get_dataloaders

train, val, test = get_dataloaders(
    "celeba", root="./data", batch_size=8, strict_celeba_counts=False
)
print([len(loader.dataset) for loader in (train, val, test)])
```

## 7. Chạy thử và kiểm thử

### Chạy thử nhanh (Fashion-MNIST)

Ba lệnh dưới đây kiểm tra toàn bộ luồng dữ liệu → huấn luyện → đánh giá trên 512 ảnh train trong 1 epoch mà không cần tải trọng số FID/LPIPS:

```bash
python -m data.dataloader fashion_mnist
python models/vae/train.py --dataset fashion_mnist --subset 512 --batch-size 32 --epochs 1 --ckpt-dir outputs/checkpoints/quick
python evaluate.py --model vae --dataset fashion_mnist --ckpt outputs/checkpoints/quick/vae_fashion_mnist_last.pt --num-samples 64 --batch-size 16 --no-fid --no-lpips
```

| Sau bước | Dấu hiệu chạy thành công |
| --- | --- |
| Tải dữ liệu | Có lưới ảnh mẫu tại `outputs/samples/sample_fashion_mnist.png` |
| Huấn luyện | Có `outputs/checkpoints/quick/vae_fashion_mnist_last.pt` |
| Đánh giá | Terminal xác nhận đã nạp checkpoint và ghi `outputs/eval_vae_fashion_mnist.json` |

Trong lần chạy thử này, hai trường `FID` và `pairwise_lpips` trong JSON sẽ là `null`. Cờ `--subset` chỉ giới hạn tập train nên VAE vẫn tính validation loss trên 6.000 ảnh validation.

### Bộ kiểm thử tự động

- **Kiểm thử đơn vị & tích hợp cơ bản:**
  ```bash
  python smoke_test.py
  ```
  Kiểm tra DataLoader, VAE, DCGAN, lưu/nạp checkpoint, `resume` và pipeline đánh giá bằng dữ liệu giả lập (chưa bao gồm huấn luyện DDPM; hỗ trợ `--backend wandb` và `--full-metrics`).
- **Kiểm thử hồi quy DDPM, RePaint & Demo headless** *(cần đủ 3 checkpoint CelebA trong `outputs/checkpoints/`)*:
  ```bash
  python scripts/test_ddpm_inpaint.py
  ```
  Kiểm tra `SmallDDPM.sample()`, độ nhất quán vùng mask `RePaint` (sai số `< 1e-5`), căn chỉnh khuôn mặt 3 tầng và chạy thử các hàm xử lý của từng tab demo.
- **Kiểm thử End-to-End (E2E) trên server Gradio thật** *(cần đủ 3 checkpoint CelebA và `outputs/attributes/vae_attributes.pt` cho kiểm thử slider thuộc tính VAE)*:
  ```bash
  python scripts/e2e_test_demo.py --port 7865
  ```
  Khởi chạy `app.py`, gọi trực tiếp HTTP/SSE API cho cả 5 tab, cô lập dữ liệu Tab 5 qua biến môi trường `HUMAN_EVAL_VOTES_CSV` để không thay đổi file [outputs/logs/human_eval_votes.csv](outputs/logs/human_eval_votes.csv).

## 8. Huấn luyện mô hình

Nếu bỏ cờ `--dataset`, cả ba script đều mặc định dùng `fashion_mnist`. Có thể giảm `--batch-size` tùy VRAM GPU. Các lệnh dưới đây là cấu hình chính trên **CelebA** khớp với các checkpoint đã chốt của dự án.

### VAE

```bash
python models/vae/train.py --dataset celeba --epochs 40 --batch-size 64 --lr 5e-4 --latent-dim 128 --kl-weight 1.0 --kl-warmup-epochs 10 --seed 42 --backend tensorboard --run-name vae-celeba-z128-bs64
```

- `--latent-dim`: số chiều vector tiềm ẩn `z`.
- `--kl-warmup-epochs`: số epoch tăng tuyến tính hệ số KL `β` từ gần `0` lên `--kl-weight`.
- Scheduler `ReduceLROnPlateau` tự giảm learning rate theo validation loss. Checkpoint tốt nhất (`vae_celeba_best.pt`) đạt validation loss `383.27` tại epoch 40.

### DCGAN

```bash
python models/dcgan/train.py --dataset celeba --epochs 25 --batch-size 128 --nz 100 --lr-g 2e-4 --lr-d 2e-4 --beta1 0.5 --real-label 0.9 --save-every 5 --seed 42 --backend tensorboard --run-name dcgan-celeba-z100-bs128
```

- `--real-label 0.9` bật one-sided label smoothing giúp ổn định Discriminator.
- `--save-every 5` lưu snapshot `epoch005..epoch025` để phân tích hội tụ và dùng cho chế độ tiến hóa epoch trên Tab 4.
- Theo dõi `Loss_D`, `Loss_G`, `D(x)`, `D(G(z))` và lưới ảnh tại `outputs/samples/dcgan/`.

### SmallDDPM

```bash
python models/ddpm/train.py --dataset celeba --epochs 25 --batch-size 128 --lr 2e-4 --timesteps 500 --schedule linear --base-channels 64 --ema-decay 0.999 --sample-every 5 --save-every 5 --seed 42 --run-tag linear --backend none
```

- `--schedule` chọn lịch nhiễu `linear` hoặc `cosine`; `--ema-decay 0.999` duy trì trung bình trượt trọng số (đặt `0` để tắt khi làm ablation).
- AMP tự động bật trên CUDA (truyền `--no-amp` để tắt).
- `--run-tag` thêm hậu tố để tách biệt checkpoint (`ddpm_celeba_linear_best.pt`), lịch sử (`outputs/logs/ddpm_celeba_linear_history.json`) và ảnh mẫu (`outputs/samples/ddpm/`).
- Mỗi lượt tạo lưới định kỳ, script sinh **64 ảnh** (và tạo thêm trajectory `x_T → x_0` ở epoch cuối). Dùng `--sample-every 0` để tắt các lượt sinh ảnh định kỳ.

### Theo dõi thí nghiệm và Checkpoint

- **TensorBoard:** Mở terminal thứ hai, kích hoạt cùng môi trường rồi chạy `tensorboard --logdir runs`.
- **Weights & Biases:** Chạy `wandb login`, sau đó truyền `--backend wandb --project DL_ImageGenModel --entity <TEN_TAI_KHOAN_HOAC_TEAM>` (hoặc team mặc định ghi trong [LOGGING.md](LOGGING.md)).

| Mô hình | File trong `outputs/checkpoints/` theo các lệnh trên | Cách chọn |
| --- | --- | --- |
| VAE | `vae_celeba_last.pt`, `vae_celeba_best.pt` | `best` có validation loss thấp nhất |
| DCGAN | `dcgan_celeba_last.pt`, `dcgan_celeba_epoch005.pt`, …, `dcgan_celeba_epoch025.pt` | Lưu cả G, D và hai optimizer (không có `best`) |
| SmallDDPM | `ddpm_celeba_linear_last.pt`, `ddpm_celeba_linear_best.pt`, `ddpm_celeba_linear_epoch005.pt`, … | `best` có validation loss thấp nhất |

Dùng `--ckpt-dir` riêng cho từng thí nghiệm để tránh ghi đè checkpoint.

### Tiếp tục huấn luyện (`--resume`)

Ví dụ chạy tiếp VAE từ mục 7 đến **tổng cộng 3 epoch** (tức chạy tiếp epoch 2 và 3):

```bash
python models/vae/train.py --dataset fashion_mnist --subset 512 --batch-size 32 --epochs 3 --ckpt-dir outputs/checkpoints/quick --resume outputs/checkpoints/quick/vae_fashion_mnist_last.pt
```

Với DCGAN hoặc SmallDDPM, giữ nguyên dataset, seed, subset và cấu hình kiến trúc, đặt `--epochs` lớn hơn epoch đã lưu và truyền `--resume <duong_dan_checkpoint_last.pt>`. Xem toàn bộ tham số bằng `--help` trên từng `train.py`.

### Huấn luyện VAE trên Google Colab

Mở [train_colab.ipynb](train_colab.ipynb) với runtime GPU, chạy mục 1–6 để kết nối Google Drive, kiểm tra GPU, chọn nguồn dữ liệu, đồng bộ mã nguồn và cài thư viện (kiểm tra biến `REPO_URL` và `REPO_BRANCH` trước khi đồng bộ vì notebook đang đặt nhánh `khanh`).

Chạy mục 7 để thử Fashion-MNIST (`sanity_local/vae_sanity_fashion_mnist.zip`), mục 8 để huấn luyện CelebA (`vae_train_celeba.zip` trong `My Drive/DL_ImgGenModel_storage/checkpoints/`), sau đó dùng mục 9–10 để kiểm tra checkpoint và xem ảnh.

## 9. Đánh giá và vẽ biểu đồ

### Đánh giá chuẩn bằng [evaluate.py](evaluate.py)

Script luôn dùng tập **test** tại `./data`. Luôn truyền đúng `--model`, `--dataset` và `--ckpt` (**nếu thiếu `--ckpt`, script vẫn chạy với trọng số ngẫu nhiên**). Mặc định với DDPM, script ưu tiên nạp trọng số **EMA** nếu có trong checkpoint (thêm `--no-ema` để đo trọng số gốc). **Chạy lại cùng `(model, sampler, dataset)` sẽ ghi đè file JSON đầu ra.**

```bash
python evaluate.py --model vae --dataset celeba --ckpt outputs/checkpoints/vae_celeba_best.pt --num-samples 2000 --batch-size 64 --seed 42
python evaluate.py --model dcgan --dataset celeba --ckpt outputs/checkpoints/dcgan_celeba_epoch025.pt --num-samples 2000 --batch-size 64 --seed 42
python evaluate.py --model ddpm --dataset celeba --ckpt outputs/checkpoints/ddpm_celeba_linear_best.pt --num-samples 2000 --batch-size 64 --seed 42 --sampler ddim --sample-steps 100 --eta 1.0
python evaluate.py --model ddpm --dataset celeba --ckpt outputs/checkpoints/ddpm_celeba_linear_best.pt --num-samples 2000 --batch-size 64 --seed 42 --sampler ddpm
```

Bốn lệnh lần lượt ghi: `outputs/eval_vae_celeba.json`, `outputs/eval_dcgan_celeba.json`, `outputs/eval_ddpm_ddim100_eta1_celeba.json`, và `outputs/eval_ddpm_celeba.json`. Lần đầu tính FID/LPIPS cần Internet để tải trọng số InceptionV3 và SqueezeNet.

| Trường JSON | Ý nghĩa |
| --- | --- |
| `FID` | Càng thấp càng tốt (phân phối đặc trưng InceptionV3 gần ảnh thật hơn khi so cùng tập dữ liệu và số mẫu) |
| `diversity.pairwise_lpips` | Khoảng cách cảm nhận trung bình giữa các cặp ảnh sinh ngẫu nhiên (cao hơn là đa dạng hơn) |
| `diversity.pairwise_L2`, `diversity.pixel_std` | Độ khác biệt theo pixel giữa các ảnh sinh (nên đọc kèm lưới ảnh và FID) |
| `speed.ms_per_image`, `speed.image_per_sec` | Độ trễ mỗi ảnh (thấp hơn là nhanh hơn) và thông lượng (cao hơn là nhanh hơn) |
| `speed.total_time_sec` | Thời gian riêng của lượt đo tốc độ trên tối đa 128 ảnh |

### Các script đánh giá nâng cao và xuất hình báo cáo 300 DPI

| Tác vụ | Lệnh thực thi | Đầu ra chính |
| --- | --- | --- |
| CMMD & CLIP-IQA (`2.000` mẫu, CLIP ViT-L/14-336)* | `python scripts/eval_perceptual_metrics.py --seed 42` | `outputs/eval_perceptual_summary.json`, `outputs/figures/fig_fid_vs_human_metrics.png`, `outputs/figures/fig_metric_disagreement.png` |
| Ablation RePaint (`DDIM-100`, `U=1` vs `U=3`, 50 ảnh Test, 4 mask) | `python scripts/eval_repaint_metrics.py` | `outputs/eval_repaint_ablation.json` |
| Trích xuất vector thuộc tính khuôn mặt cho VAE | `python scripts/vae_attributes.py` *(hoặc `--report-only`)* | `outputs/attributes/vae_attributes.pt`, `outputs/attributes/VAE_CelebA.png` |
| Hình Bonus RePaint Inpainting (300 DPI) | `python scripts/generate_inpainting_figure.py` | `outputs/figures/bonus_ddpm_inpainting.png` |
| Hình Bonus DCGAN (Truncation, SLERP/Linear, Ep 15→25) | `python -m demo.tab_dcgan --export-figure outputs/figures/fig_bonus_dcgan.png` | `outputs/figures/fig_bonus_dcgan.png` |
| Tạo lại bộ 40 ảnh Blind Human Eval | `python -m demo.tab_human_eval --build-pack --seed 42` | `outputs/human_eval_pack/` |
| Biểu đồ hội tụ DCGAN (`Ep 10–25`)** | `python scripts/plot_dcgan_convergence.py` | `outputs/figures/fig_dcgan_convergence.png` |
| Biểu đồ loss & ablation DDPM/DDIM | `python utils/plot_ddpm_report.py` | `outputs/figures/ddpm_loss_curve.png`, `ddpm_ablation_tradeoff.png`, `ddpm_ablation_visual_strip.png` |
| Biểu đồ so sánh 3 mô hình | `python utils/plot_comparison_report.py` | `outputs/figures/compare_models_trilemma.png`, `outputs/figures/compare_models_visual.png` |
| Tổng hợp VLM-as-a-Judge & hình 3 ca lệch pha | `python scripts/summarize_vlm_judge.py` & `python scripts/make_vlm_disagreement_figure.py` | `outputs/eval_vlm_judge_summary.json`, `outputs/figures/fig_vlm_disagreement_3cases.png` |
| Hiệu chuẩn tọa độ căn chỉnh mắt/mặt CelebA | `python scripts/calibrate_celeba_align.py` | In hằng số hiệu chuẩn trên terminal |

Ghi chú: `*` `eval_perceptual_metrics.py` và `plot_comparison_report.py` đọc `dcgan_celeba_last.pt` (nếu chỉ có `dcgan_celeba_epoch025.pt`, tạo bản sao cùng tên). `**` `plot_dcgan_convergence.py` cần thêm `outputs/logs/dcgan_celeba_history.csv` và các file `eval_dcgan_epoch0{10,15,20,25}_celeba.json`.

## 10. Ứng dụng demo tương tác

### Điều kiện chuẩn bị

Do file trọng số `.pt` không được lưu trên Git, cần đặt 3 checkpoint đã huấn luyện vào `outputs/checkpoints/`:

- `outputs/checkpoints/vae_celeba_best.pt`
- `outputs/checkpoints/dcgan_celeba_epoch025.pt` *(tùy chọn thêm `dcgan_celeba_epoch015.pt`, `dcgan_celeba_epoch020.pt` cho chế độ tiến hóa epoch trên Tab 4)*
- `outputs/checkpoints/ddpm_celeba_linear_best.pt`

Tùy chọn: chạy `python scripts/vae_attributes.py` để tạo `outputs/attributes/vae_attributes.pt` mở khóa 3 thanh trượt chỉnh sửa thuộc tính trên Tab 3; đặt các file `outputs/eval_*_celeba.json` để hiển thị số liệu FID/LPIPS chuẩn trên Tab 1.

### Tổng quan 5 tab trên giao diện Gradio

| Tab | Module | Chức năng chính |
| --- | --- | --- |
| **So sánh** | [demo/tab_compare.py](demo/tab_compare.py) | Sinh song song 4 hoặc 8 ảnh từ **Ảnh thật (CelebA Test)**, **VAE**, **DCGAN**, **SmallDDPM (`DDIM-100`, `η=1.0`, EMA)** kèm thời gian chạy thực tế và bảng số liệu chuẩn 2.000 mẫu |
| **SmallDDPM** | [demo/tab_ddpm.py](demo/tab_ddpm.py) | **Vẽ bù (RePaint):** 8 ảnh CelebA Test + tải ảnh chân dung thật tự căn chỉnh 3 tầng (`2-Eye Align → Haar Calibrated → CenterCrop`, không viền đen), cọ vẽ tay + 5 preset (*Mắt*, *Miệng*, *Giữa*, *Nửa mặt*, *Che hết*), chỉnh `Steps`, `η`, `Jump-back U`, 1 hoặc 4 phương án, thanh kéo `ImageSlider` đối chiếu tức thì. **Quá trình khử nhiễu:** chọn `DDIM`/`DDPM-500`, `Steps`, `η`, bật/tắt `EMA`, xem lưới ảnh và trajectory 8 bước `x_T → x_0` |
| **VAE** | [demo/tab_vae.py](demo/tab_vae.py) | Sinh mẫu `z ~ N(0, I)`, tái tạo ảnh CelebA Test kèm 3 thanh trượt chỉnh thuộc tính (*Nụ cười*, *Kính mắt*, *Tóc vàng*), nội suy cầu **SLERP** 7 bước giữa hai seed |
| **DCGAN** | [demo/tab_dcgan.py](demo/tab_dcgan.py) | 4 chế độ: *Sinh mẫu* (Epoch 25), *Truncation* (`z' = ψ·z`, `ψ ∈ [0.6, 1.5]`), *Nội suy* (*SLERP* vs *Tuyến tính* kèm chuẩn `‖z‖` từng khung), và *Epoch* (cùng vector `z` qua Epoch `15 → 20 → 25`) |
| **Đánh giá mù** | [demo/tab_human_eval.py](demo/tab_human_eval.py) | Chấm mù trên điện thoại (phiên *Nhanh 20 ảnh* cân bằng 5/nguồn hoặc *Đầy đủ 40 ảnh*), ghi phiếu thread-safe vào [outputs/logs/human_eval_votes.csv](outputs/logs/human_eval_votes.csv), bảng tổng hợp real-time **Fooling Rate (%)** và **MOS ± 95% CI** |

Ứng dụng dùng hàng đợi bảo vệ VRAM (`concurrency_limit=1`, `max_size=20`), hỗ trợ dark mode, bố cục mobile (`390px`), và tích hợp bản vá tránh lỗi race-condition khi upload file trùng SHA256 trên Windows (Gradio 6.33).

### Lệnh khởi chạy

**Chạy cục bộ (mọi hệ điều hành):**

```bash
python app.py --host 127.0.0.1 --port 7860
```

**Tạo link công khai bằng Gradio Share:**

```bash
python app.py --host 0.0.0.0 --port 7860 --share
```

**Thuyết trình bằng Cloudflare Tunnel + mã QR gắn slide:**

```bash
cloudflared tunnel --url http://127.0.0.1:7860
python scripts/make_qr.py --url "https://xxxx.trycloudflare.com" --out outputs/demo_qr.png
```

Trên Windows PowerShell có sẵn script tiện ích [run_demo.ps1](run_demo.ps1) (`.\run_demo.ps1` hoặc `.\run_demo.ps1 -Share -Port 7860`). Lưu ý script này gọi mặc định `py -3.14`; nếu máy dùng phiên bản Python hoặc `.venv` khác, hãy chạy trực tiếp `python app.py`.

## 11. Xử lý lỗi thường gặp

| Hiện tượng | Cách kiểm tra và xử lý |
| --- | --- |
| `ModuleNotFoundError` | Kiểm tra `python -c "import sys; print(sys.executable)"`, kích hoạt đúng `.venv` và chạy lại `python -m pip install -r requirements.txt` tại thư mục gốc |
| Có GPU NVIDIA nhưng hiện `CPU` | Kiểm tra `nvidia-smi` và `torch.version.cuda`; nếu là `None`, cài lại bản PyTorch hỗ trợ CUDA trong đúng môi trường |
| `CUDA out of memory` | Giảm `--batch-size` (`32 → 16 → 8`); với `evaluate.py` thử `--no-lpips`; với DDPM lưu ý bước tạo lưới định kỳ luôn sinh 64 ảnh (tắt bằng `--sample-every 0`) |
| Thiếu ảnh, metadata hoặc sai số lượng CelebA | Kiểm tra đường dẫn loader in ra, tên file `.jpg`, file `list_eval_partition.csv/.txt` và đảm bảo đã giải nén đầy đủ |
| Tập train nhỏ hơn batch | Đặt `--subset` lớn hơn hoặc bằng `--batch-size` (DataLoader bật `drop_last=True` cho tập train) |
| Không tìm thấy checkpoint | Kiểm tra đúng tên file trong `outputs/checkpoints/`: `vae_celeba_best.pt`, `dcgan_celeba_epoch025.pt` (hoặc `dcgan_celeba_last.pt`), `ddpm_celeba_linear_best.pt` |
| `FID` hoặc `LPIPS` là `null` | Bỏ cờ `--no-fid` / `--no-lpips` và kiểm tra kết nối mạng ở lần chạy đầu để tải trọng số InceptionV3 / SqueezeNet |
| Tab 3 VAE không hiện 3 thanh trượt thuộc tính | Chạy `python scripts/vae_attributes.py` để tạo `outputs/attributes/vae_attributes.pt` rồi khởi động lại `app.py` |
| `run_demo.ps1` báo thiếu `py -3.14` | Kích hoạt `.venv` và chạy trực tiếp `python app.py --host 127.0.0.1 --port 7860` |

## 12. Tài liệu tham khảo

1. Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes*. ICLR 2014.
2. Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*. ICLR 2016.
3. Salimans, T., et al. (2016). *Improved Techniques for Training GANs*. NeurIPS 2016.
4. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS 2020.
5. Song, J., Meng, C., & Ermon, S. (2020). *Denoising Diffusion Implicit Models*. ICLR 2021.
6. Nichol, A. Q., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML 2021.
7. Lugmayr, A., et al. (2022). *RePaint: Inpainting using Denoising Diffusion Probabilistic Models*. CVPR 2022.
8. Heusel, M., et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (FID). NeurIPS 2017.
9. Zhang, R., et al. (2018). *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS). CVPR 2018.
10. Wang, J., Chan, K. C., & Loy, C. C. (2023). *Exploring CLIP for Assessing the Look and Feel of Images* (CLIP-IQA). AAAI 2023.
11. Jayasumana, S., et al. (2024). *Rethinking FID: Towards a Better Evaluation Metric for Image Generation* (CMMD). CVPR 2024.
