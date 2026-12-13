# DL_ImgGenModel · Sinh ảnh bằng VAE, DCGAN và DDPM

Dự án dùng PyTorch để huấn luyện và so sánh ba mô hình sinh ảnh RGB 64 × 64. **VAE** học cách mã hóa và tái tạo ảnh, **DCGAN** huấn luyện hai mạng sinh và phân biệt, còn **DDPM** học khử nhiễu qua nhiều bước. Dùng Fashion-MNIST để kiểm tra quy trình trước khi chạy thí nghiệm chính trên CelebA.

[1. Cài đặt](#1-cài-đặt) · [2. Chạy thử](#2-chạy-thử) · [3. Dữ liệu](#3-dữ-liệu) · [4. Huấn luyện](#4-huấn-luyện) · [5. Đánh giá](#5-đánh-giá) · [6. Xử lý lỗi](#6-xử-lý-lỗi)

## 1. Cài đặt

Chuẩn bị Git và Python (gợi ý 3.11). CPU đủ để kiểm tra chức năng. Nên dùng GPU NVIDIA khi huấn luyện trên CelebA, đặc biệt với DDPM. Các script tự chọn CUDA nếu PyTorch nhận GPU, nếu không sẽ dùng CPU.

Nếu đã có mã nguồn, mở terminal tại thư mục chứa `requirements.txt` và `evaluate.py`. Nếu chưa có, chạy hai lệnh sau.

```bash
git clone https://github.com/lucaspham102/DL_ImgGenModel.git
cd DL_ImgGenModel
```

### Tạo môi trường riêng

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

Khi mở terminal mới, kích hoạt lại môi trường. Nếu PowerShell chặn `Activate.ps1`, có thể thay `python` trong các lệnh bên dưới bằng `.\.venv\Scripts\python.exe`.

### Cài thư viện và kiểm tra thiết bị

1. Chạy `python -m pip install --upgrade pip`.
2. Nếu dùng GPU NVIDIA, chọn hệ điều hành, Pip, Python và bản CUDA phù hợp tại [PyTorch Get Started](https://pytorch.org/get-started/locally/). Chạy lệnh cài `torch` và `torchvision` mà trang cung cấp trong môi trường vừa tạo. Nếu dùng CPU, có thể đi thẳng đến bước 3.
3. Cài các gói trong [requirements.txt](requirements.txt) và kiểm tra môi trường.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print('PyTorch', torch.__version__, 'torchvision', torchvision.__version__); print('Device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('GradScaler', hasattr(torch.amp, 'GradScaler'))"
```

Nếu định chạy DDPM, kiểm tra dòng `GradScaler True`. Script gọi `torch.amp.GradScaler` cả khi tắt AMP. Nếu thiếu API này, cập nhật đồng thời PyTorch và torchvision bằng bộ cài phù hợp ở bước 2.

## 2. Chạy thử

Chạy lần lượt từ thư mục gốc. Quy trình này tải Fashion-MNIST, huấn luyện VAE trong một epoch rồi dùng chính checkpoint vừa lưu để kiểm tra khâu sinh ảnh và ghi kết quả.

```bash
python -m data.dataloader fashion_mnist
python models/vae/train.py --dataset fashion_mnist --subset 512 --batch-size 32 --epochs 1 --ckpt-dir outputs/checkpoints/quick
python evaluate.py --model vae --dataset fashion_mnist --ckpt outputs/checkpoints/quick/vae_fashion_mnist_last.pt --num-samples 64 --batch-size 16 --no-fid --no-lpips
```

| Sau bước | Dấu hiệu chạy thành công |
| --- | --- |
| Tải dữ liệu | Có lưới ảnh quần áo tại `outputs/samples/sample_fashion_mnist.png` |
| Huấn luyện | Có `vae_fashion_mnist_last.pt` trong `outputs/checkpoints/quick/` |
| Đánh giá | Terminal xác nhận đã nạp checkpoint và ghi `outputs/eval_vae_fashion_mnist.json` |

Lần chạy này bỏ qua FID và LPIPS để tránh tải thêm trọng số. Hai trường tương ứng trong JSON sẽ là `null`. `--subset` chỉ giới hạn tập train nên VAE vẫn đánh giá trên 6.000 ảnh validation.

Có thể chạy thêm `python smoke_test.py` để kiểm tra DataLoader, VAE, DCGAN, lưu và nạp checkpoint, huấn luyện tiếp và đánh giá trên dữ liệu thử. Bộ kiểm thử này chưa bao gồm huấn luyện DDPM.

## 3. Dữ liệu

Cả ba mô hình dùng chung [data/dataloader.py](data/dataloader.py). Ảnh đầu vào có dạng `(batch, 3, 64, 64)` với giá trị trong `[-1, 1]`. Hàm `denormalize(x)` chuyển về `[0, 1]` để hiển thị hoặc lưu ảnh.

| Tên truyền cho `--dataset` | Train | Validation | Test | Tiền xử lý |
| --- | ---: | ---: | ---: | --- |
| `fashion_mnist` | 54.000 | 6.000 | 10.000 | Phóng ảnh xám 28 × 28 lên 64 × 64 và nhân thành 3 kênh |
| `celeba` | 162.770 | 19.867 | 19.962 | Cắt giữa 148 × 148, đổi kích thước về 64 × 64 và chỉ lật ngang ngẫu nhiên khi train |

### Fashion-MNIST

```bash
python -m data.dataloader fashion_mnist
```

Torchvision tự tải dữ liệu vào `data/FashionMNIST/` khi cần. Loader tách 6.000 ảnh từ 60.000 ảnh huấn luyện gốc làm validation và giữ nguyên tập test. Nếu đã chạy mục 2, có thể dùng lại dữ liệu.

### CelebA tự động

```bash
python -m data.dataloader celeba
```

Nếu chưa thấy file `.jpg` dưới `data/celeba/`, loader dùng `kagglehub` tải [CelebA trên Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset). Loader đọc trực tiếp đường dẫn mà KaggleHub trả về, có thể nằm ngoài repo. Xem đường dẫn thực tế trong terminal. Nếu Kaggle yêu cầu xác thực, chạy `python -c "import kagglehub; kagglehub.login()"` rồi thử lại.

### CelebA có sẵn trên máy

Giải nén ảnh và tệp phân chia tập vào cùng cây thư mục. Nếu đã có `celeba.tar`, dùng `tar -tf celeba.tar` để xem đường dẫn bên trong. Nếu các mục bắt đầu bằng `celeba/`, chạy `tar -xf celeba.tar -C data`. Nếu tệp nén chứa trực tiếp `img_align_celeba/` và metadata, tạo `data/celeba/` trước rồi giải nén vào đó.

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

- Loader tìm đệ quy và chấp nhận cả `list_eval_partition.txt`. Mã `0`, `1`, `2` lần lượt là train, validation và test. Giữ nguyên tên ảnh để khớp metadata.
- Chỉ cần có một ảnh JPG cục bộ, loader sẽ ưu tiên thư mục đó và không tự tải bù. Tùy chọn `--subset` vẫn yêu cầu bộ CelebA đầy đủ.
- Chạy lại `python -m data.dataloader celeba`. Lần đầu có thể lâu vì loader kiểm tra từng ảnh rồi lưu `.celeba_validation_cache.json` nếu có quyền ghi. Đối chiếu số ảnh với bảng trên và mở `outputs/samples/sample_celeba.png`. Lệnh kiểm tra có thể in lỗi rồi kết thúc mà không trả mã lỗi.

Nếu dữ liệu nằm tại `D:/datasets/celeba/`, thêm `--data-root D:/datasets` khi huấn luyện. **`evaluate.py` luôn đọc `./data`**. Để đánh giá cùng bộ dữ liệu, đặt hoặc liên kết thư mục CelebA tại `data/celeba/` trước khi chạy.

Khi cần kiểm tra một bộ ảnh chưa đủ, có thể gọi API Python bên dưới. Validation hoặc test có thể rỗng nếu thiếu ảnh tương ứng. Chỉ dùng cách này để kiểm tra dữ liệu.

```python
from data.dataloader import get_dataloaders

train, val, test = get_dataloaders(
    "celeba", root="./data", batch_size=8, strict_celeba_counts=False
)
print([len(loader.dataset) for loader in (train, val, test)])
```

## 4. Huấn luyện

Chọn lệnh cho mô hình cần chạy. Các ví dụ dùng CelebA đầy đủ, seed 42 và TensorBoard để theo dõi ảnh. Batch size bên dưới là gợi ý ban đầu, có thể giảm theo bộ nhớ GPU. Nếu bỏ `--dataset`, cả ba script đều dùng Fashion-MNIST.

### VAE

```bash
python models/vae/train.py --dataset celeba --epochs 30 --batch-size 64 --lr 5e-4 --latent-dim 128 --kl-weight 1.0 --kl-warmup-epochs 10 --seed 42 --backend tensorboard --run-name vae-celeba
```

Theo dõi sai số tái tạo (Recon), KL và tổng loss trên validation. `--latent-dim` đặt số chiều vector ẩn. `--kl-warmup-epochs` điều chỉnh thời gian tăng dần trọng số KL lên mức `--kl-weight`. So sánh ảnh gốc, ảnh tái tạo và ảnh sinh từ nhiễu trong `outputs/samples/`.

### DCGAN

```bash
python models/dcgan/train.py --dataset celeba --epochs 25 --batch-size 64 --nz 100 --lr-g 2e-4 --lr-d 2e-4 --save-every 5 --seed 42 --backend tensorboard --run-name dcgan-celeba
```

`--nz` là số chiều vector nhiễu. `--lr-g` và `--lr-d` điều khiển tốc độ học của Generator và Discriminator. Theo dõi cả hai loss và lưới ảnh tại `outputs/samples/dcgan/`. Nếu ảnh sinh dần giống hệt nhau dù đầu vào khác nhau, mô hình có thể đang mất đa dạng.

### DDPM

```bash
python models/ddpm/train.py --dataset celeba --epochs 30 --batch-size 16 --lr 2e-4 --timesteps 500 --schedule linear --base-channels 64 --ema-decay 0.999 --sample-every 5 --save-every 5 --seed 42 --backend tensorboard --run-name ddpm-celeba
```

- `--timesteps` là số bước khuếch tán. `--schedule` chọn lịch nhiễu `linear` hoặc `cosine`. `--base-channels` điều chỉnh độ rộng U-Net.
- `--ema-decay` điều khiển trung bình trượt của trọng số (EMA). Script tự bật tính toán hỗn hợp trên CUDA, có thể tắt bằng `--no-amp`.
- Xem loss tại `outputs/logs/ddpm_celeba_history.json` và ảnh tại `outputs/samples/ddpm/`. File `ddpm_celeba_trajectory.png` minh họa quá trình khử nhiễu.
- Mỗi lần tạo lưới, script sinh 64 ảnh bằng DDPM. `--sample-every 0` tắt các lần định kỳ, epoch cuối vẫn tạo ảnh. Giảm `--batch-size` khi train không thay đổi số ảnh trong lưới này.

### Theo dõi và lưu thí nghiệm

Mở terminal thứ hai tại thư mục gốc, kích hoạt cùng môi trường rồi chạy lệnh sau. Mở địa chỉ mà TensorBoard in ra.

```bash
tensorboard --logdir runs
```

`--backend none` là mặc định, vẫn lưu checkpoint. Với VAE và DCGAN, chọn `tensorboard` hoặc `wandb` để lưu thêm lưới ảnh. Nếu dùng W&B, chạy `wandb login` và truyền `--backend wandb --entity TEN_TAI_KHOAN_HOAC_TEAM --project DL_ImgGenModel` với tài khoản hoặc nhóm của bạn. Xem thêm [LOGGING.md](LOGGING.md).

| Mô hình | File trong `outputs/checkpoints/` theo các lệnh trên | Cách chọn |
| --- | --- | --- |
| VAE | `vae_celeba_last.pt`, `vae_celeba_best.pt` | `best` có validation loss thấp nhất |
| DCGAN | `dcgan_celeba_last.pt`, `dcgan_celeba_epoch005.pt`, … | Lưu cả G, D và hai optimizer. Không có file `best` |
| DDPM | `ddpm_celeba_last.pt`, `ddpm_celeba_best.pt`, `ddpm_celeba_epoch005.pt`, … | `best` có validation loss thấp nhất |

`last` lưu trạng thái sau epoch đã hoàn thành. Dùng `--ckpt-dir` riêng cho từng thí nghiệm để tránh ghi đè. `--run-name` đặt tên cho log. Với DDPM, có thể thêm `--run-tag` để phân biệt cả checkpoint, lịch sử và ảnh.

### Tiếp tục từ checkpoint

Ví dụ sau tiếp tục VAE ở mục 2 đến **tổng cộng 3 epoch**. Nếu checkpoint lưu sau epoch 1, script chạy tiếp epoch 2 và 3.

```bash
python models/vae/train.py --dataset fashion_mnist --subset 512 --batch-size 32 --epochs 3 --ckpt-dir outputs/checkpoints/quick --resume outputs/checkpoints/quick/vae_fashion_mnist_last.pt
```

Với DCGAN hoặc DDPM, giữ lệnh huấn luyện ban đầu, đặt `--epochs` lớn hơn epoch đã lưu và thêm `--resume outputs/checkpoints/dcgan_celeba_last.pt` hoặc `--resume outputs/checkpoints/ddpm_celeba_last.pt` tương ứng. Giữ nguyên dataset, seed, subset và cấu hình kiến trúc. Kiểm tra dòng báo epoch bắt đầu trước khi để máy chạy lâu.

Để xem toàn bộ tham số, chạy `python models/vae/train.py --help`, `python models/dcgan/train.py --help` hoặc `python models/ddpm/train.py --help`.

### Chạy VAE trên Google Colab

Mở [train_colab.ipynb](train_colab.ipynb) với runtime GPU. Chạy mục 1–6 để kết nối Drive, kiểm tra GPU, chọn nguồn dữ liệu, đồng bộ mã và cài thư viện. Kiểm tra `REPO_URL` và `REPO_BRANCH` trước bước đồng bộ vì notebook đang đặt nhánh `khanh`.

Chạy mục 7 để thử Fashion-MNIST, mục 8 để huấn luyện CelebA, sau đó dùng mục 9–10 để kiểm tra checkpoint và xem ảnh. Tìm `sanity_local/vae_sanity_fashion_mnist.zip` hoặc `vae_train_celeba.zip` trong `My Drive/DL_ImgGenModel_storage/checkpoints/`. Giải nén và dùng đường dẫn đến file `.pt` khi đánh giá.

## 5. Đánh giá

[evaluate.py](evaluate.py) dùng tập **test** làm nguồn ảnh thật. Luôn chỉ định đúng `--model`, `--dataset` và `--ckpt`. **Thiếu `--ckpt`, script vẫn chạy với trọng số ngẫu nhiên.** Chỉ nạp checkpoint từ nguồn tin cậy.

### Tính FID, độ đa dạng và tốc độ

Các lệnh sau dùng checkpoint của mục 4. Lần đầu tính FID và LPIPS có thể cần Internet để tải trọng số Inception và SqueezeNet. Ví dụ dùng 5.000 ảnh mỗi loại để so sánh trên cùng quy mô. Với DDPM, có thể thử trước bằng 64 ảnh và thêm `--no-fid --no-lpips` để ước lượng thời gian.

```bash
python evaluate.py --model vae --dataset celeba --ckpt outputs/checkpoints/vae_celeba_best.pt --num-samples 5000 --batch-size 32
python evaluate.py --model dcgan --dataset celeba --ckpt outputs/checkpoints/dcgan_celeba_last.pt --num-samples 5000 --batch-size 32
python evaluate.py --model ddpm --dataset celeba --ckpt outputs/checkpoints/ddpm_celeba_best.pt --num-samples 5000 --batch-size 32 --sampler ddim --sample-steps 50 --eta 0
```

Lệnh thứ ba dùng DDIM với 50 bước. Để đo bộ lấy mẫu DDPM đầy đủ, thay `--sampler ddim --sample-steps 50 --eta 0` bằng `--sampler ddpm`. Mặc định script ưu tiên EMA nếu checkpoint có lưu. Thêm `--no-ema` để đo trọng số gốc.

### Đọc kết quả

Ba lệnh lần lượt ghi `outputs/eval_vae_celeba.json`, `outputs/eval_dcgan_celeba.json` và `outputs/eval_ddpm_ddim50_celeba.json`. Xem [utils/evaluation.py](utils/evaluation.py) để kiểm tra cách tính.

| Trường JSON | Cách diễn giải |
| --- | --- |
| `FID` | Thấp hơn cho thấy phân phối đặc trưng ảnh sinh gần ảnh thật hơn khi so cùng dữ liệu và số mẫu. FID trên rất ít ảnh dễ dao động. |
| `diversity.pairwise_lpips` | Khoảng cách cảm nhận trung bình giữa các cặp ảnh sinh ngẫu nhiên. Giá trị lớn hơn cho thấy các ảnh khác nhau nhiều hơn. |
| `diversity.pairwise_L2`, `diversity.pixel_std` | Độ khác biệt theo pixel giữa các ảnh sinh. Nhiễu cũng có thể làm các số này tăng, nên xem cùng lưới ảnh và FID. |
| `speed.ms_per_image`, `speed.image_per_sec` | Thời gian mỗi ảnh càng thấp và số ảnh mỗi giây càng cao thì sinh ảnh càng nhanh. |
| `speed.total_time_sec` | Thời gian đo tốc độ trên tối đa 128 ảnh, chỉ bao gồm lượt đo riêng này. |

Để so sánh công bằng, dùng cùng thiết bị, batch size và số mẫu. Chọn `--num-samples` từ 2 đến số ảnh test vì loader chỉ duyệt tập thật một lượt. Chốt checkpoint trước khi đánh giá test. Lưu lại lệnh, tên checkpoint, phần cứng và cấu hình sampler cùng JSON. **Chạy lại cùng tên mô hình, sampler và dataset có thể ghi đè file**, kể cả khi đổi checkpoint hoặc số mẫu.

## 6. Xử lý lỗi

| Hiện tượng | Cách kiểm tra và xử lý |
| --- | --- |
| `ModuleNotFoundError` | Kiểm tra `python -c "import sys; print(sys.executable)"`, kích hoạt đúng môi trường và chạy lại bước cài thư viện tại thư mục gốc. |
| Máy có GPU NVIDIA nhưng hiện CPU | Kiểm tra `nvidia-smi`, sau đó kiểm tra `torch.version.cuda` bằng Python. Nếu là `None`, cài lại bản PyTorch hỗ trợ CUDA trong đúng môi trường. |
| `CUDA out of memory` | Giảm `--batch-size` từ 32 xuống 16 hoặc 8. Nếu lỗi khi tính LPIPS, thử `--no-lpips` để xác định nguyên nhân. Nếu lỗi ở bước tạo lưới DDPM, xem lưu ý về 64 ảnh ở mục 4. |
| Thiếu ảnh, metadata hoặc sai số lượng CelebA | Kiểm tra đường dẫn loader in ra, tên JPG và file phân chia. Hoàn tất giải nén trước khi chạy lại. |
| Tập train nhỏ hơn batch | Đặt `--subset` lớn hơn hoặc bằng `--batch-size`. Loader bỏ batch train cuối nếu không đủ ảnh. |
| Không tìm thấy checkpoint | Kiểm tra `--ckpt-dir`, dataset và tên file thực tế. Với DCGAN dùng `last` hoặc `epochXXX`. |
| FID hoặc LPIPS là `null` | Kiểm tra các cờ bỏ qua metric và cảnh báo tải trọng số trong terminal. Bỏ các cờ này khi cần báo cáo đầy đủ. |
