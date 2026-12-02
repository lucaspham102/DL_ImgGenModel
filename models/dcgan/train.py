"""
models/dcgan/train.py - Script huấn luyện độc lập cho mô hình DCGAN.

Cách chạy từ thư mục gốc của project:
    python models/dcgan/train.py
    python models/dcgan/train.py --dataset fashion_mnist --subset 2000 --epochs 5 --ckpt-dir outputs/checkpoints/sanity_dcgan
    python models/dcgan/train.py --dataset celeba --epochs 25 --batch-size 128 --backend wandb

Train tiếp khi Colab bị ngắt:
    python models/dcgan/train.py --dataset celeba --epochs 25 --resume outputs/checkpoints/dcgan_celeba_last.pt
"""

import argparse
import os
import sys
import time

# Tự động định vị thư mục gốc của dự án (DL_ImgGenModel) và đưa vào sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.optim as optim

from data.dataloader import get_dataloaders
from models.dcgan.dcgan import DCGAN
from utils.logger import Logger, load_checkpoint, save_checkpoint, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình DCGAN")

    # Dữ liệu
    parser.add_argument("--dataset", type=str, default="fashion_mnist", choices=["celeba", "fashion_mnist"],
                        help="Bộ dữ liệu (celeba hoặc fashion_mnist)")
    parser.add_argument("--data-root", type=str, default=os.path.join(PROJECT_ROOT, "data"),
                        help="Đường dẫn đến thư mục chứa dữ liệu")
    parser.add_argument("--subset", type=int, default=None,
                        help="Số lượng mẫu lấy để kiểm tra nhanh luồng train (None = toàn bộ)")

    # Kiến trúc
    parser.add_argument("--nz", type=int, default=100, help="Số chiều vector nhiễu z")
    parser.add_argument("--ngf", type=int, default=64, help="Số feature map cơ sở của Generator")
    parser.add_argument("--ndf", type=int, default=64, help="Số feature map cơ sở của Discriminator")

    # Siêu tham số (mặc định theo DCGAN paper)
    parser.add_argument("--epochs", type=int, default=25, help="Tổng số epoch huấn luyện")
    parser.add_argument("--batch-size", type=int, default=128, help="Kích thước batch")
    parser.add_argument("--lr-g", type=float, default=2e-4, help="Learning rate của Generator")
    parser.add_argument("--lr-d", type=float, default=2e-4, help="Learning rate của Discriminator")
    parser.add_argument("--beta1", type=float, default=0.5, help="beta1 của Adam")
    parser.add_argument("--real-label", type=float, default=1.0,
                        help="Nhãn cho ảnh thật khi train D; 0.9 = one-sided label smoothing")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định tính ngẫu nhiên")

    # Logging & Checkpoints
    parser.add_argument("--backend", type=str, default="none", choices=["wandb", "tensorboard", "none"],
                        help="Backend ghi log")
    parser.add_argument("--project", type=str, default="DL_ImageGenModel", help="Tên project W&B")
    parser.add_argument("--entity", type=str, default="24022367-vietnam-national-university-hanoi", help="Tên team W&B")
    parser.add_argument("--run-name", type=str, default=None, help="Tên run hiển thị trên W&B")
    parser.add_argument("--log-interval", type=int, default=50, help="Chu kỳ ghi log metric theo step")
    parser.add_argument("--ckpt-dir", type=str, default=os.path.join(PROJECT_ROOT, "outputs", "checkpoints"),
                        help="Thư mục lưu các file checkpoint .pt")
    parser.add_argument("--save-every", type=int, default=5,
                        help="Lưu thêm snapshot dcgan_<dataset>_epochXXX.pt mỗi N epoch (0 = tắt)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Đường dẫn tới file checkpoint .pt để train tiếp khi Colab bị ngắt")

    args = parser.parse_args(argv)
    if not 0.0 < args.real_label <= 1.0:
        parser.error("--real-label phải nằm trong (0, 1]")
    if args.epochs < 1 or args.batch_size < 1 or args.log_interval < 1 or args.save_every < 0:
        parser.error("--epochs, --batch-size, --log-interval phải >= 1 và --save-every >= 0")
    return args


def train_one_epoch(model, dataloader, opt_g, opt_d, device, epoch, step, logger, args):
    """Huấn luyện G và D xen kẽ qua 1 epoch. Trả về trung bình các metric và global step mới."""
    netG, netD = model.generator, model.discriminator
    netG.train()
    netD.train()

    sums = {"loss_d": 0.0, "loss_g": 0.0, "d_x": 0.0, "d_g_z1": 0.0, "d_g_z2": 0.0}
    num_batches = len(dataloader)

    t0 = time.time()
    for batch_idx, batch in enumerate(dataloader):
        real = batch[0] if isinstance(batch, (list, tuple)) else batch
        real = real.to(device, non_blocking=True)
        b = real.size(0)

        # ---- (1) Cập nhật D: max log D(x) + log(1 - D(G(z))) ----
        z = torch.randn(b, args.nz, device=device)
        fake = netG(z)

        opt_d.zero_grad(set_to_none=True)
        real_logits = netD(real)
        fake_logits = netD(fake.detach())
        d_losses = model.discriminator_loss(real_logits, fake_logits, real_label=args.real_label)
        d_losses["loss"].backward()
        opt_d.step()

        # ---- (2) Cập nhật G: max log D(G(z)) (non-saturating) ----
        opt_g.zero_grad(set_to_none=True)
        fake_logits_g = netD(fake)
        loss_g = model.generator_loss(fake_logits_g)
        loss_g.backward()
        opt_g.step()

        # Xác suất trung bình D gán cho ảnh thật / ảnh giả (trước và sau khi cập nhật D)
        d_x = torch.sigmoid(real_logits).mean().item()
        d_g_z1 = torch.sigmoid(fake_logits).mean().item()
        d_g_z2 = torch.sigmoid(fake_logits_g).mean().item()

        sums["loss_d"] += d_losses["loss"].item()
        sums["loss_g"] += loss_g.item()
        sums["d_x"] += d_x
        sums["d_g_z1"] += d_g_z1
        sums["d_g_z2"] += d_g_z2
        step += 1

        if step % args.log_interval == 0 and logger is not None:
            logger.log_scalars({
                "train/loss_D": d_losses["loss"].item(),
                "train/loss_D_real": d_losses["loss_real"].item(),
                "train/loss_D_fake": d_losses["loss_fake"].item(),
                "train/loss_G": loss_g.item(),
                "train/D_x": d_x,
                "train/D_G_z1": d_g_z1,
                "train/D_G_z2": d_g_z2,
            }, step=step)

        if (batch_idx + 1) % max(1, num_batches // 5) == 0 or (batch_idx + 1) == num_batches:
            print(f"Epoch [{epoch}/{args.epochs}] | Batch [{batch_idx + 1}/{num_batches}] | "
                  f"Loss_D: {d_losses['loss'].item():.4f} | Loss_G: {loss_g.item():.4f} | "
                  f"D(x): {d_x:.3f} | D(G(z)): {d_g_z1:.3f} -> {d_g_z2:.3f} | "
                  f"Thời gian: {time.time() - t0:.1f}s")

    avgs = {k: v / max(1, num_batches) for k, v in sums.items()}
    return avgs, step


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"[*] Thiết bị huấn luyện DCGAN: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 1. DataLoaders dùng chung
    print(f"[*] Đang nạp dữ liệu '{args.dataset}' từ '{args.data_root}'...")
    train_loader, val_loader, _ = get_dataloaders(
        name=args.dataset,
        root=args.data_root,
        batch_size=args.batch_size,
        subset=args.subset,
        seed=args.seed,
    )
    print(f"[+] Dữ liệu sẵn sàng: {len(train_loader)} batches train")

    # 2. Mô hình & optimizer (Adam, beta1 = 0.5 theo paper)
    model = DCGAN(nz=args.nz, ngf=args.ngf, ndf=args.ndf, channels=3).to(device)
    opt_g = optim.Adam(model.generator.parameters(), lr=args.lr_g, betas=(args.beta1, 0.999))
    opt_d = optim.Adam(model.discriminator.parameters(), lr=args.lr_d, betas=(args.beta1, 0.999))
    n_g = sum(p.numel() for p in model.generator.parameters())
    n_d = sum(p.numel() for p in model.discriminator.parameters())
    print(f"[+] Generator: {n_g / 1e6:.2f}M tham số | Discriminator: {n_d / 1e6:.2f}M tham số")

    start_epoch = 1
    global_step = 0
    sample_size = min(64, args.batch_size)
    fixed_noise = None

    # 3. Resume
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"[*] Đang tải checkpoint từ: {args.resume}")
            info = load_checkpoint(
                args.resume,
                models={"G": model.generator, "D": model.discriminator},
                optimizers={"G": opt_g, "D": opt_d},
                map_location=device,
            )
            start_epoch = info["epoch"] + 1
            global_step = info["step"]
            saved_noise = (info.get("extra") or {}).get("fixed_noise")
            if saved_noise is not None and saved_noise.shape[1] == args.nz:
                fixed_noise = saved_noise.to(device)
            print(f"[+] Khôi phục thành công! Bắt đầu từ epoch {start_epoch}, step {global_step}")
        else:
            print(f"[!] Cảnh báo: File '{args.resume}' không tồn tại. Bắt đầu huấn luyện mới.")

    # Cố định vector nhiễu để so sánh ảnh sinh qua các epoch (giữ nguyên khi resume)
    if fixed_noise is None:
        fixed_noise = torch.randn(sample_size, args.nz, device=device)

    # 4. Logger
    if args.run_name is None:
        args.run_name = f"dcgan-{args.dataset}-z{args.nz}-bs{args.batch_size}"
    logger = None
    if args.backend != "none":
        print(f"[*] Khởi tạo Logger ({args.backend}) | Project: {args.project} | Run: {args.run_name}")
        logger = Logger(
            backend=args.backend,
            project=args.project,
            entity=args.entity,
            run_name=args.run_name,
            config=vars(args),
            sample_dir=os.path.join("outputs", "samples", "dcgan"),
        )
        if start_epoch == 1:
            loader = val_loader if len(val_loader) > 0 else train_loader
            first_batch = next(iter(loader))
            real = (first_batch[0] if isinstance(first_batch, (list, tuple)) else first_batch)[:sample_size]
            logger.log_image_grid(real, step=0, tag="real", value_range=(-1, 1))

    # 5. Vòng lặp huấn luyện
    print(f"\n{'=' * 30} BẮT ĐẦU HUẤN LUYỆN DCGAN ({args.epochs} EPOCHS) {'=' * 30}")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    last_ckpt_path = os.path.join(args.ckpt_dir, f"dcgan_{args.dataset}_last.pt")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t_epoch = time.time()
            avgs, global_step = train_one_epoch(
                model, train_loader, opt_g, opt_d, device, epoch, global_step, logger, args,
            )
            print(f"[Epoch {epoch:02d}/{args.epochs:02d} - {time.time() - t_epoch:.1f}s] "
                  f"Loss_D: {avgs['loss_d']:.4f} | Loss_G: {avgs['loss_g']:.4f} | "
                  f"D(x): {avgs['d_x']:.3f} | D(G(z)): {avgs['d_g_z1']:.3f}")

            if logger is not None:
                # Dùng global_step (không phải epoch) để W&B nhận step tăng dần đơn điệu.
                logger.log_scalars({
                    "epoch/epoch": epoch,
                    "epoch/loss_D": avgs["loss_d"],
                    "epoch/loss_G": avgs["loss_g"],
                    "epoch/D_x": avgs["d_x"],
                    "epoch/D_G_z": avgs["d_g_z1"],
                }, step=global_step)
                model.generator.eval()
                with torch.no_grad():
                    samples = model.generator(fixed_noise)
                model.generator.train()
                logger.log_image_grid(samples, step=global_step, tag="samples", value_range=(-1, 1))

            checkpoint_args = dict(
                models={"G": model.generator, "D": model.discriminator},
                optimizers={"G": opt_g, "D": opt_d},
                epoch=epoch,
                step=global_step,
                config=vars(args),
                extra={"fixed_noise": fixed_noise.cpu(), "train_metrics": avgs},
            )
            save_checkpoint(path=last_ckpt_path, **checkpoint_args)
            if args.save_every and epoch % args.save_every == 0:
                snap = os.path.join(args.ckpt_dir, f"dcgan_{args.dataset}_epoch{epoch:03d}.pt")
                save_checkpoint(path=snap, **checkpoint_args)
                print(f"[*] Đã lưu snapshot: {snap}")

    except KeyboardInterrupt:
        print(f"\n[!] Đã dừng huấn luyện theo yêu cầu. Checkpoint an toàn tại '{last_ckpt_path}'.")

    finally:
        if logger is not None:
            logger.finish()
        print("\n[+] Quá trình hoàn tất.")


if __name__ == "__main__":
    main()
