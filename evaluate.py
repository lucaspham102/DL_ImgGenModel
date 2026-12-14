"""
evaluate.py - Script chạy pipeline đánh giá cho VAE, DCGAN, DDPM.
Chạy kiểm tra nhanh với dữ liệu thật từ dataloader.py:
    python evaluate.py --dataset fashion_mnist --num-samples 128 --test-dummy
"""

import argparse
import json
import os
import torch

from data.dataloader import get_dataloaders
from utils.evaluation import evaluate_model
from utils.logger import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá mô hình sinh ảnh (FID, Speed, Diversity)")
    parser.add_argument("--model", type=str, default="ddpm", choices=["vae", "dcgan", "ddpm"])
    parser.add_argument("--dataset", type=str, default="fashion_mnist", choices=["celeba", "fashion_mnist"])
    parser.add_argument("--ckpt", type=str, default=None, help="Đường dẫn tới file checkpoint (.pt/.pth)")
    parser.add_argument("--num-samples", type=int, default=256, help="Số lượng ảnh dùng để đánh giá")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định cho bước sinh ảnh và đo diversity")
    parser.add_argument("--no-fid", action="store_true", help="Bỏ qua tính FID khi chỉ muốn test nhanh tốc độ")
    parser.add_argument("--no-lpips", action="store_true", help="Bỏ qua tính LPIPS")
    parser.add_argument("--sampler", type=str, default="ddpm", choices=["ddpm", "ddim"],
                        help="Bộ lấy mẫu cho DDPM (ddpm hoặc ddim)")
    parser.add_argument("--sample-steps", type=int, default=None,
                        help="Số bước khử nhiễu khi dùng --sampler ddim (mặc định min(50, T))")
    parser.add_argument("--eta", type=float, default=0.0,
                        help="Tham số ngẫu nhiên eta cho DDIM (0.0 = xác định, 1.0 = ngẫu nhiên)")
    parser.add_argument("--no-ema", action="store_true",
                        help="Không dùng trọng số EMA của DDPM ngay cả khi checkpoint có lưu EMA")
    parser.add_argument("--test-dummy", action="store_true", help="Chạy thử pipeline bằng bộ sinh nhiễu giả lập")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Thiết bị đánh giá: {device} | Seed: {args.seed}")

    if not args.test_dummy and not args.ckpt:
        print("[!] Cảnh báo: Chưa truyền --ckpt, mô hình sẽ chạy đánh giá với trọng số khởi tạo ngẫu nhiên.")

    # Tải test_loader từ data/dataloader.py
    _, _, test_loader = get_dataloaders(
        name=args.dataset,
        root="./data",
        batch_size=args.batch_size,
    )

    if args.test_dummy:
        # Bộ sinh giả lập trả về tensor (B, 3, 64, 64) trong miền [-1, 1] giống hệt mô hình thật
        sample_fn = lambda n, dev: torch.rand(n, 3, 64, 64, device=dev) * 2.0 - 1.0
        model_label = f"dummy_{args.model}"
    elif args.model == "vae":
        from models.vae import VAE
        from utils.logger import load_checkpoint
        cfg = {}
        if args.ckpt:
            cfg = torch.load(args.ckpt, map_location="cpu", weights_only=False).get("config") or {}
        model = VAE(
            in_channels=cfg.get("in_channels", 3),
            latent_dim=cfg.get("latent_dim", 128),
        ).to(device)
        if args.ckpt:
            load_checkpoint(args.ckpt, models={"vae": model}, map_location=device, restore_rng=False)
            print(f"[+] Đã nạp checkpoint VAE từ: {args.ckpt}")
        model.eval()
        sample_fn = model.sample
        model_label = "vae"
    elif args.model == "dcgan":
        from models.dcgan import DCGAN
        from utils.logger import load_checkpoint
        cfg = {}
        if args.ckpt:
            # Đọc nz/ngf/ndf từ config đã lưu để dựng đúng kiến trúc trước khi nạp trọng số.
            cfg = torch.load(args.ckpt, map_location="cpu", weights_only=False).get("config") or {}
        model = DCGAN(nz=cfg.get("nz", 100), ngf=cfg.get("ngf", 64), ndf=cfg.get("ndf", 64)).to(device)
        if args.ckpt:
            load_checkpoint(args.ckpt, models={"G": model.generator}, map_location=device, restore_rng=False)
            print(f"[+] Đã nạp checkpoint DCGAN (Generator) từ: {args.ckpt}")
        model.eval()
        sample_fn = model.sample
        model_label = "dcgan"
    elif args.model == "ddpm":
        from models.ddpm import SmallDDPM
        from utils.logger import load_checkpoint
        ckpt_state = {}
        cfg = {}
        if args.ckpt:
            ckpt_state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            cfg = ckpt_state.get("config") or {}
        model = SmallDDPM(
            in_channels=cfg.get("in_channels", 3),
            image_size=cfg.get("image_size", 64),
            base_channels=cfg.get("base_channels", 64),
            timesteps=cfg.get("timesteps", 500),
            schedule=cfg.get("schedule", "linear"),
        ).to(device)
        if args.ckpt:
            saved_models = ckpt_state.get("models") or {}
            if "ema" in saved_models and not args.no_ema:
                load_checkpoint(args.ckpt, models={"ema": model}, map_location=device, restore_rng=False)
                print(f"[+] Đã nạp trọng số EMA cho DDPM từ: {args.ckpt}")
            else:
                load_checkpoint(args.ckpt, models={"ddpm": model}, map_location=device, restore_rng=False)
                print(f"[+] Đã nạp trọng số raw DDPM từ: {args.ckpt}")
        model.eval()
        sample_fn = lambda n, dev: model.sample(
            n, device=dev, sampler=args.sampler, sample_steps=args.sample_steps, eta=args.eta
        )
        if args.sampler == "ddim":
            steps_tag = args.sample_steps if args.sample_steps is not None else min(50, model.timesteps)
            model_label = f"ddpm_ddim{steps_tag}"
            if args.eta > 0.0:
                eta_tag = f"{args.eta:g}".replace(".", "p")
                model_label = f"{model_label}_eta{eta_tag}"
        else:
            model_label = "ddpm"
        if args.no_ema:
            model_label = f"{model_label}_noema"
    else:
        raise ValueError(f"Mô hình không được hỗ trợ: {args.model}")

    results = evaluate_model(
        model_name=model_label.strip(),
        sample_fn=sample_fn,
        real_dataloader=test_loader,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        device=device,
        compute_fid=not args.no_fid,
        use_lpips=not args.no_lpips,
    )

    print("\n[+] KẾT QUẢ ĐÁNH GIÁ:")
    print(json.dumps(results, indent=2, ensure_ascii=False))

    os.makedirs("outputs", exist_ok=True)
    out_file = os.path.join("outputs", f"eval_{model_label.strip()}_{args.dataset}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[+] Đã lưu kết quả tại: {out_file}")


if __name__ == "__main__":
    main()