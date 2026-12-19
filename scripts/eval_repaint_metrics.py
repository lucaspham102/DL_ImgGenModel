"""
scripts/eval_repaint_metrics.py - Đánh giá định lượng RePaint Inpainting:
So sánh U=1 (No Jump) vs U=3 (Jump-back) với DDIM-100, eta=1.0, EMA
trên 50 ảnh đầu của tập CelebA Test (seed=42) qua 4 mask:
Eyes, Mouth, Center Block, Right Half.

Chạy:
    py -3.14 scripts/eval_repaint_metrics.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import lpips
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataloader import denormalize, get_dataloaders
from demo.model_loader import get_model_loader
from demo.tab_ddpm import MASK_PRESETS, build_rect_mask
from utils.logger import set_seed

MASK_SPECS: List[Tuple[str, Tuple[float, float, float, float]]] = [
    ("Eyes", MASK_PRESETS["Mắt"]),
    ("Mouth", MASK_PRESETS["Miệng"]),
    ("Center Block", MASK_PRESETS["Giữa"]),
    ("Right Half", MASK_PRESETS["Nửa mặt"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá định lượng RePaint Inpainting (U=1 vs U=3) trên CelebA Test"
    )
    parser.add_argument("--sample-steps", type=int, default=100, help="Số bước DDIM (mặc định 100)")
    parser.add_argument("--eta", type=float, default=1.0, help="Tham số ngẫu nhiên DDIM eta (mặc định 1.0)")
    parser.add_argument("--num-images", type=int, default=50, help="Số ảnh CelebA Test đánh giá (mặc định 50)")
    parser.add_argument("--batch-size", type=int, default=25, help="Kích thước lô đánh giá (mặc định 25)")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định (mặc định 42)")
    return parser.parse_args()


def _compute_boundary_seam_error(pred_01: torch.Tensor, gt_01: torch.Tensor, mask: torch.Tensor) -> float:
    """
    Đo độ chênh lệch bước nhảy cường độ tại biên 1-pixel giữa vùng giữ lại (mask=1)
    và vùng vẽ bù (mask=0) so với ảnh gốc. Giá trị càng thấp -> đường ghép càng mượt.
    """
    m = mask[0, 0] > 0.5  # (H, W)
    # Biên ngang giữa pixel (y, x) và (y, x+1)
    h_edge = m[:, :-1] ^ m[:, 1:]
    v_edge = m[:-1, :] ^ m[1:, :]

    errs: List[torch.Tensor] = []
    if h_edge.any():
        pred_jump_h = (pred_01[:, :, :, :-1] - pred_01[:, :, :, 1:]).abs()[:, :, h_edge]
        gt_jump_h = (gt_01[:, :, :, :-1] - gt_01[:, :, :, 1:]).abs()[:, :, h_edge]
        errs.append((pred_jump_h - gt_jump_h).abs().mean(dim=(1, 2)))
    if v_edge.any():
        pred_jump_v = (pred_01[:, :, :-1, :] - pred_01[:, :, 1:, :]).abs()[:, :, v_edge]
        gt_jump_v = (gt_01[:, :, :-1, :] - gt_01[:, :, 1:, :]).abs()[:, :, v_edge]
        errs.append((pred_jump_v - gt_jump_v).abs().mean(dim=(1, 2)))
    if not errs:
        return 0.0
    return float(torch.stack(errs, dim=0).mean().item())


@torch.no_grad()
def _measure_single_image_latency(
    ddpm: Any,
    x_one: torch.Tensor,
    mask_one: torch.Tensor,
    u_steps: int,
    device: torch.device,
    sample_steps: int = 100,
    eta: float = 1.0,
    repeats: int = 5,
) -> float:
    _ = ddpm.inpaint(
        x_one, mask_one, sampler="ddim", sample_steps=sample_steps, eta=eta, resample_steps=u_steps, seed=42
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for i in range(repeats):
        _ = ddpm.inpaint(
            x_one, mask_one, sampler="ddim", sample_steps=sample_steps, eta=eta, resample_steps=u_steps, seed=42 + i
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) / repeats


@torch.no_grad()
def main() -> None:
    args = parse_args()
    seed = args.seed
    num_images = args.num_images
    batch_size = args.batch_size
    sample_steps = args.sample_steps
    eta = args.eta
    set_seed(seed)

    loader = get_model_loader()
    device = loader.device
    ddpm = loader.get_ddpm(use_ema=True)
    print(f"[*] Thiết bị: {loader.device_name} ({device})")

    _, _, test_loader = get_dataloaders("celeba", root="./data", batch_size=num_images)
    real_batch, _ = next(iter(test_loader))
    real_batch = real_batch[:num_images].to(device)
    real_01 = denormalize(real_batch, clamp=True)
    print(f"[+] Đã nạp {real_batch.shape[0]} ảnh đầu CelebA Test.")

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0, reduction="none", dim=(1, 2, 3)).to(device)
    ssim_full_fn = StructuralSimilarityIndexMeasure(data_range=1.0, reduction="none").to(device)
    ssim_crop_fn = StructuralSimilarityIndexMeasure(data_range=1.0, reduction="none").to(device)
    lpips_full_fn = lpips.LPIPS(net="squeeze", verbose=False).to(device)
    lpips_spatial_fn = lpips.LPIPS(net="squeeze", spatial=True, verbose=False).to(device)

    results: Dict[str, Any] = {
        "seed": seed,
        "num_images": num_images,
        "sampler": "ddim",
        "sample_steps": sample_steps,
        "eta": eta,
        "use_ema": True,
        "device": loader.device_name,
        "masks": {},
        "overall": {},
    }

    # Đo single-image latency đại diện trên mask Eyes
    eyes_mask = build_rect_mask(*MASK_SPECS[0][1], size=64).to(device)
    single_sec_u1 = _measure_single_image_latency(
        ddpm, real_batch[:1], eyes_mask, 1, device, sample_steps=sample_steps, eta=eta
    )
    single_sec_u3 = _measure_single_image_latency(
        ddpm, real_batch[:1], eyes_mask, 3, device, sample_steps=sample_steps, eta=eta
    )
    print(f"[+] Single-image latency (Eyes): U=1 -> {single_sec_u1:.3f}s | U=3 -> {single_sec_u3:.3f}s")

    overall_acc: Dict[str, Dict[str, List[float]]] = {"U1": {}, "U3": {}}

    for mask_name, coords in MASK_SPECS:
        mask = build_rect_mask(*coords, size=64).to(device)  # (1, 1, 64, 64), 1=known, 0=hole
        hole = 1.0 - mask
        hole_area_pct = float(hole.mean().item() * 100.0)

        # Bounding box của vùng mask để tính SSIM cục bộ
        ys, xs = torch.where(hole[0, 0] > 0.5)
        y1, y2 = int(ys.min().item()), int(ys.max().item()) + 1
        x1, x2 = int(xs.min().item()), int(xs.max().item()) + 1

        mask_entry: Dict[str, Any] = {
            "coords": list(coords),
            "hole_area_pct": round(hole_area_pct, 2),
        }

        for u_steps in (1, 3):
            u_key = f"U{u_steps}"
            preds: List[torch.Tensor] = []
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for b_idx, start in enumerate(range(0, num_images, batch_size)):
                xb = real_batch[start : start + batch_size]
                mb = mask.expand(xb.shape[0], -1, -1, -1)
                out_b = ddpm.inpaint(
                    xb,
                    mb,
                    sampler="ddim",
                    sample_steps=sample_steps,
                    eta=eta,
                    resample_steps=u_steps,
                    seed=seed + b_idx,
                )
                preds.append(out_b)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_sec = time.perf_counter() - t0
            sec_per_img_batch = elapsed_sec / num_images

            pred_batch = torch.cat(preds, dim=0)
            pred_01 = denormalize(pred_batch, clamp=True)

            # Full-image metrics
            psnr_full = float(psnr_fn(pred_01, real_01).mean().item())
            ssim_full = float(ssim_full_fn(pred_01, real_01).mean().item())
            lpips_full = float(lpips_full_fn(pred_batch, real_batch).view(-1).mean().item())

            # Masked-region metrics
            hole_exp = hole.expand(num_images, 3, -1, -1) > 0.5
            sq_err = (pred_01 - real_01) ** 2
            mse_masked_per_img = (sq_err * hole_exp).sum(dim=(1, 2, 3)) / hole_exp.sum(dim=(1, 2, 3)).clamp_min(1)
            psnr_masked = float((10.0 * torch.log10(1.0 / mse_masked_per_img.clamp_min(1e-10))).mean().item())

            ssim_masked = float(
                ssim_crop_fn(
                    pred_01[:, :, y1:y2, x1:x2],
                    real_01[:, :, y1:y2, x1:x2],
                ).mean().item()
            )
            lpips_map = lpips_spatial_fn(pred_batch, real_batch)  # (B, 1, 64, 64)
            hole_1ch = hole.expand(num_images, 1, -1, -1)
            lpips_masked = float(
                ((lpips_map * hole_1ch).sum(dim=(1, 2, 3)) / hole_1ch.sum(dim=(1, 2, 3)).clamp_min(1.0))
                .mean()
                .item()
            )

            # Outside-mask preservation (L1) & boundary seam discontinuity
            known_exp = mask.expand(num_images, 3, -1, -1)
            l1_outside = float(
                ((pred_01 - real_01).abs() * known_exp).sum() / known_exp.sum().clamp_min(1.0)
            )
            boundary_seam = _compute_boundary_seam_error(pred_01, real_01, mask)

            metrics_dict = {
                "psnr_full": round(psnr_full, 3),
                "ssim_full": round(ssim_full, 4),
                "lpips_full": round(lpips_full, 4),
                "psnr_masked": round(psnr_masked, 3),
                "ssim_masked": round(ssim_masked, 4),
                "lpips_masked": round(lpips_masked, 4),
                "l1_outside_mask": round(l1_outside, 6),
                "boundary_seam_l1": round(boundary_seam, 5),
                "sec_per_img_batch": round(sec_per_img_batch, 4),
                "sec_per_img_single": round(single_sec_u1 if u_steps == 1 else single_sec_u3, 4),
            }
            mask_entry[u_key] = metrics_dict
            for mk, mv in metrics_dict.items():
                overall_acc[u_key].setdefault(mk, []).append(mv)

            print(
                f"[{mask_name:12s} | {u_key}] Full: PSNR={psnr_full:.2f}, SSIM={ssim_full:.4f}, LPIPS={lpips_full:.4f} | "
                f"Mask: PSNR={psnr_masked:.2f}, SSIM={ssim_masked:.4f}, LPIPS={lpips_masked:.4f} | "
                f"OutL1={l1_outside:.6f} | Seam={boundary_seam:.5f} | {sec_per_img_batch:.3f}s/img"
            )

        mask_entry["delta_u3_minus_u1"] = {
            k: round(mask_entry["U3"][k] - mask_entry["U1"][k], 6)
            for k in mask_entry["U1"]
        }
        results["masks"][mask_name] = mask_entry

    for u_key in ("U1", "U3"):
        results["overall"][u_key] = {
            mk: round(float(np.mean(vals)), 6 if "l1" in mk or "seam" in mk else 4)
            for mk, vals in overall_acc[u_key].items()
        }
    results["overall"]["delta_u3_minus_u1"] = {
        k: round(results["overall"]["U3"][k] - results["overall"]["U1"][k], 6)
        for k in results["overall"]["U1"]
    }

    out_path = PROJECT_ROOT / "outputs/eval_repaint_ablation.json"
    os.makedirs(out_path.parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[+] Đã lưu kết quả RePaint ablation: {out_path}")


if __name__ == "__main__":
    main()
