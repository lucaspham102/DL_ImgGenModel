"""
models/ddpm/train.py - Script huấn luyện độc lập cho mô hình Small DDPM.

Cách chạy từ thư mục gốc của project:
    python -m models.ddpm.train --dataset fashion_mnist --subset 512 --epochs 2 --batch-size 64 --timesteps 100 --sample-every 1 --run-tag smoke
    python -m models.ddpm.train --dataset fashion_mnist --epochs 30 --batch-size 128 --timesteps 500
    python -m models.ddpm.train --dataset celeba --epochs 30 --batch-size 128 --timesteps 500 --schedule cosine --run-tag cosine

Train tiếp khi bị ngắt:
    python -m models.ddpm.train --dataset celeba --epochs 30 --resume outputs/checkpoints/ddpm_celeba_last.pt
"""

import argparse
import copy
import json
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
from torchvision.utils import save_image

from data.dataloader import denormalize, get_dataloaders
from models.ddpm.ddpm import SmallDDPM
from utils.logger import Logger, load_checkpoint, save_checkpoint, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Small DDPM")

    # Dữ liệu
    parser.add_argument("--dataset", type=str, default="fashion_mnist", choices=["celeba", "fashion_mnist"],
                        help="Bộ dữ liệu (celeba hoặc fashion_mnist)")
    parser.add_argument("--data-root", type=str, default=os.path.join(PROJECT_ROOT, "data"),
                        help="Đường dẫn đến thư mục chứa dữ liệu")
    parser.add_argument("--subset", type=int, default=None,
                        help="Số lượng mẫu lấy để kiểm tra nhanh luồng train (None = toàn bộ)")

    # Huấn luyện
    parser.add_argument("--epochs", type=int, default=30, help="Tổng số epoch huấn luyện")
    parser.add_argument("--batch-size", type=int, default=128, help="Kích thước batch")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate cho Adam")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định tính ngẫu nhiên")
    parser.add_argument("--amp", action="store_true", help="Bật mixed precision (mặc định tự bật trên CUDA)")
    parser.add_argument("--no-amp", action="store_true", help="Tắt mixed precision AMP")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Ngưỡng kẹp gradient norm (0 = tắt)")

    # Siêu tham số DDPM
    parser.add_argument("--timesteps", type=int, default=500, help="Tổng số bước khuếch tán T")
    parser.add_argument("--schedule", type=str, default="linear", choices=["linear", "cosine"],
                        help="Lịch phương sai beta_t (linear hoặc cosine)")
    parser.add_argument("--base-channels", type=int, default=64, help="Số kênh cơ sở của SmallUNet")
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="Hệ số EMA (đặt 0 để tắt EMA cho thí nghiệm ablation)")

    # Lưu trữ local & Logging
    parser.add_argument("--ckpt-dir", type=str, default=os.path.join(PROJECT_ROOT, "outputs", "checkpoints"),
                        help="Thư mục lưu các file checkpoint .pt")
    parser.add_argument("--sample-dir", type=str, default=os.path.join(PROJECT_ROOT, "outputs", "samples", "ddpm"),
                        help="Thư mục lưu ảnh mẫu PNG")
    parser.add_argument("--log-dir", type=str, default=os.path.join(PROJECT_ROOT, "outputs", "logs"),
                        help="Thư mục lưu lịch sử train dạng JSON")
    parser.add_argument("--sample-every", type=int, default=5, help="Chu kỳ sinh ảnh mẫu theo epoch")
    parser.add_argument("--save-every", type=int, default=5,
                        help="Lưu snapshot theo epoch mỗi N epoch (0 = tắt)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Đường dẫn tới file checkpoint .pt để train tiếp")
    parser.add_argument("--run-tag", type=str, default="",
                        help="Hậu tố đặt tên file khi chạy ablation (vd 'cosine' hoặc 'noema')")

    parser.add_argument("--backend", type=str, default="none", choices=["none", "wandb", "tensorboard"],
                        help="Backend ghi log")
    parser.add_argument("--project", type=str, default="DL_ImageGenModel", help="Tên project W&B")
    parser.add_argument("--entity", type=str, default="24022367-vietnam-national-university-hanoi",
                        help="Tên team W&B")
    parser.add_argument("--run-name", type=str, default=None, help="Tên run trên W&B / TensorBoard")
    parser.add_argument("--log-interval", type=int, default=50, help="Chu kỳ ghi log metric theo step")

    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.timesteps < 2:
        parser.error("--epochs, --batch-size phải >= 1 và --timesteps >= 2")
    if not 0.0 <= args.ema_decay < 1.0:
        parser.error("--ema-decay phải nằm trong [0, 1)")
    if args.sample_every < 0 or args.save_every < 0 or args.log_interval < 1 or args.grad_clip < 0:
        parser.error("--sample-every, --save-every, --grad-clip phải >= 0 và --log-interval >= 1")
    return args


def _format_tag(run_tag: str) -> str:
    clean = run_tag.strip().strip("_")
    return f"_{clean}" if clean else ""


@torch.no_grad()
def update_ema(ema_model: SmallDDPM, model: SmallDDPM, decay: float) -> None:
    """Cập nhật trọng số EMA: theta_ema = decay * theta_ema + (1 - decay) * theta."""
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_one_epoch(model, ema_model, dataloader, optimizer, scaler, device, epoch, step, logger, args, use_amp):
    """Huấn luyện DDPM qua 1 epoch và trả về (avg_train_loss, global_step)."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    t0 = time.time()

    for batch_idx, batch in enumerate(dataloader):
        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        images = images.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            loss = model.compute_loss(images)

        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if ema_model is not None:
            update_ema(ema_model, model, decay=args.ema_decay)

        loss_val = loss.item()
        total_loss += loss_val
        step += 1

        if step % args.log_interval == 0 and logger is not None:
            logger.log_scalars({"train/loss": loss_val, "train/lr": optimizer.param_groups[0]["lr"]}, step=step)

        if (batch_idx + 1) % max(1, num_batches // 5) == 0 or (batch_idx + 1) == num_batches:
            print(f"Epoch [{epoch}/{args.epochs}] | Batch [{batch_idx + 1}/{num_batches}] | "
                  f"Loss: {loss_val:.4f} | Thời gian: {time.time() - t0:.1f}s")

    return total_loss / max(1, num_batches), step


@torch.no_grad()
def evaluate_val_loss(eval_model, val_loader, device, use_amp: bool, max_batches: int = 50) -> float:
    """Tính validation MSE loss trên tối đa max_batches batch để chạy nhanh trên CelebA."""
    eval_model.eval()
    total_loss = 0.0
    count = 0
    for batch_idx, batch in enumerate(val_loader):
        if batch_idx >= max_batches:
            break
        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            loss = eval_model.compute_loss(images)
        total_loss += loss.item()
        count += 1
    return total_loss / max(1, count)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and not args.no_amp
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"[*] Thiết bị huấn luyện DDPM: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
          + f" | AMP: {'ON' if use_amp else 'OFF'}")

    # 1. DataLoaders dùng chung
    print(f"[*] Đang nạp dữ liệu '{args.dataset}' từ '{args.data_root}'...")
    train_loader, val_loader, _ = get_dataloaders(
        name=args.dataset,
        root=args.data_root,
        batch_size=args.batch_size,
        subset=args.subset,
        seed=args.seed,
    )
    print(f"[+] Dữ liệu sẵn sàng: {len(train_loader)} batches train | {len(val_loader)} batches val")

    # 2. Khởi tạo SmallDDPM, EMA & Optimizer
    model = SmallDDPM(
        in_channels=3,
        image_size=64,
        base_channels=args.base_channels,
        timesteps=args.timesteps,
        schedule=args.schedule,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[+] SmallDDPM: {n_params:,} tham số ({n_params / 1e6:.2f}M) | "
          f"T={args.timesteps}, schedule={args.schedule}, ema_decay={args.ema_decay}")

    ema_model = None
    if args.ema_decay > 0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tag = _format_tag(args.run_tag)
    prefix = f"ddpm_{args.dataset}{tag}"

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    history_path = os.path.join(args.log_dir, f"{prefix}_history.json")

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    history = []

    # 3. Resume nếu có --resume
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"[*] Đang tải checkpoint từ: {args.resume}")
            ckpt_models = {"ddpm": model}
            if ema_model is not None:
                ckpt_peek = torch.load(args.resume, map_location="cpu", weights_only=False)
                if "ema" in (ckpt_peek.get("models") or {}):
                    ckpt_models["ema"] = ema_model

            info = load_checkpoint(
                args.resume,
                models=ckpt_models,
                optimizers={"ddpm": optimizer},
                map_location=device,
            )
            if ema_model is not None and "ema" not in ckpt_models:
                ema_model.load_state_dict(model.state_dict())

            start_epoch = info["epoch"] + 1
            global_step = info["step"]
            best_val_loss = (info.get("extra") or {}).get("best_val_loss", best_val_loss)
            if os.path.isfile(history_path):
                with open(history_path, "r", encoding="utf-8") as f:
                    history = [h for h in json.load(f) if h.get("epoch", 0) <= info["epoch"]]
            print(f"[+] Khôi phục thành công! Bắt đầu từ epoch {start_epoch}, step {global_step} "
                  f"(Best val loss: {best_val_loss:.4f})")
        else:
            print(f"[!] Cảnh báo: File '{args.resume}' không tồn tại. Bắt đầu huấn luyện mới.")

    # 4. Logger tùy chọn (mặc định --backend none -> chạy local hoàn toàn)
    if args.run_name is None:
        args.run_name = f"ddpm-{args.dataset}-{args.schedule}-t{args.timesteps}-bs{args.batch_size}{tag}"
    ckpt_config = {**vars(args), "in_channels": 3, "image_size": 64, "use_amp": use_amp}

    logger = None
    if args.backend != "none":
        print(f"[*] Khởi tạo Logger ({args.backend}) | Project: {args.project} | Run: {args.run_name}")
        logger = Logger(
            backend=args.backend,
            project=args.project,
            entity=args.entity,
            run_name=args.run_name,
            config=ckpt_config,
            sample_dir=args.sample_dir,
        )

    # 5. Vòng lặp huấn luyện
    print(f"\n{'=' * 30} BẮT ĐẦU HUẤN LUYỆN DDPM ({args.epochs} EPOCHS) {'=' * 30}")
    last_ckpt_path = os.path.join(args.ckpt_dir, f"{prefix}_last.pt")
    best_ckpt_path = os.path.join(args.ckpt_dir, f"{prefix}_best.pt")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t_epoch = time.time()
            train_loss, global_step = train_one_epoch(
                model=model,
                ema_model=ema_model,
                dataloader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                epoch=epoch,
                step=global_step,
                logger=logger,
                args=args,
                use_amp=use_amp,
            )

            eval_model = ema_model if ema_model is not None else model
            val_loss = evaluate_val_loss(eval_model, val_loader, device, use_amp=use_amp, max_batches=50)
            epoch_time = round(time.time() - t_epoch, 2)

            print(f"[Epoch {epoch:02d}/{args.epochs:02d} - {epoch_time:.1f}s] "
                  f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "epoch_time_sec": epoch_time,
            })
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)

            if logger is not None:
                logger.log_scalars({
                    "epoch/epoch": epoch,
                    "epoch/train_loss": train_loss,
                    "epoch/val_loss": val_loss,
                }, step=global_step)

            # Lưu lưới ảnh mẫu định kỳ & ở epoch cuối
            should_sample = (args.sample_every > 0 and epoch % args.sample_every == 0) or (epoch == args.epochs)
            if should_sample:
                samples = eval_model.sample(64, device=device, sampler="ddpm")
                sample_path = os.path.join(args.sample_dir, f"{prefix}_epoch{epoch:03d}.png")
                save_image(denormalize(samples, clamp=True), sample_path, nrow=8)
                print(f"[*] Đã lưu ảnh mẫu: {sample_path}")
                if logger is not None:
                    logger.log_image_grid(samples, step=global_step, tag="samples", value_range=(-1, 1), save_local=False)

            if epoch == args.epochs:
                traj = eval_model.sample_trajectory(num_samples=8, device=device, num_frames=8)
                # Đổi (frames, samples, C, H, W) -> (samples * frames, C, H, W) để mỗi hàng là 1 ảnh dần rõ từ x_T -> x_0
                traj_grid = traj.permute(1, 0, 2, 3, 4).reshape(-1, 3, 64, 64)
                traj_path = os.path.join(args.sample_dir, f"{prefix}_trajectory.png")
                save_image(denormalize(traj_grid, clamp=True), traj_path, nrow=8)
                print(f"[*] Đã lưu ảnh trajectory: {traj_path}")

            # Lưu checkpoint last / best / snapshot
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss

            models_dict = {"ddpm": model}
            if ema_model is not None:
                models_dict["ema"] = ema_model

            checkpoint_args = dict(
                models=models_dict,
                optimizers={"ddpm": optimizer},
                epoch=epoch,
                step=global_step,
                config=ckpt_config,
                extra={"best_val_loss": best_val_loss, "train_loss": train_loss, "val_loss": val_loss},
            )
            save_checkpoint(path=last_ckpt_path, **checkpoint_args)
            if improved:
                save_checkpoint(path=best_ckpt_path, **checkpoint_args)
                print(f"[*] Đã cập nhật Checkpoint tốt nhất: {best_ckpt_path} (Val Loss: {best_val_loss:.4f})")
            if args.save_every > 0 and epoch % args.save_every == 0:
                snap_path = os.path.join(args.ckpt_dir, f"{prefix}_epoch{epoch:03d}.pt")
                save_checkpoint(path=snap_path, **checkpoint_args)
                print(f"[*] Đã lưu snapshot: {snap_path}")

    except KeyboardInterrupt:
        print(f"\n[!] Đã dừng huấn luyện theo yêu cầu. Checkpoint an toàn tại '{last_ckpt_path}'.")

    finally:
        if logger is not None:
            logger.finish()
        print(f"[+] Lịch sử loss đã lưu tại: {history_path}")
        print("[+] Quá trình hoàn tất.")


if __name__ == "__main__":
    main()
