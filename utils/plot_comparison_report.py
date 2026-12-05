"""
utils/plot_comparison_report.py - Xuất 2 hình báo cáo so sánh 3 mô hình (VAE vs. DCGAN vs. DDPM) trên CelebA (300 DPI).
"""

import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.dataloader import denormalize, get_dataloaders
from models.dcgan import DCGAN
from models.vae import VAE
from utils.logger import load_checkpoint

OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _load_eval_records() -> Dict[str, dict]:
    files = {
        "vae": "eval_vae_celeba.json",
        "dcgan": "eval_dcgan_celeba.json",
        "ddpm": "eval_ddpm_celeba.json",
        "ddim100_eta1": "eval_ddpm_ddim100_eta1_celeba.json",
        "ddim50_eta1": "eval_ddpm_ddim50_eta1_celeba.json",
    }
    return {k: _load_json(os.path.join(OUTPUT_DIR, fname)) for k, fname in files.items()}


def plot_trilemma() -> str:
    """Vẽ compare_models_trilemma.png (2 panel đặt ngang: Quality vs. Speed và FID & Diversity)."""
    rec = _load_eval_records()

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(13.8, 5.4),
        dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )

    # --- Panel trái: Quality vs. Speed Trade-off ---
    points = [
        ("vae", "VAE", "^", 150, (12, -6)),
        ("dcgan", "DCGAN", "s", 140, (12, 18)),
        ("ddim50_eta1", "DDIM-50 (η=1)", "o", 140, (-86, 22)),
        ("ddim100_eta1", "DDIM-100 (η=1)", "D", 130, (-44, -40)),
        ("ddpm", "DDPM (T=500)", "*", 260, (-68, 28)),
    ]

    # Đường nối quỹ đạo diffusion (DDIM-50 -> DDIM-100 -> DDPM-500)
    diff_keys = ["ddim50_eta1", "ddim100_eta1", "ddpm"]
    ax1.plot(
        [rec[k]["speed"]["ms_per_image"] for k in diff_keys],
        [rec[k]["FID"] for k in diff_keys],
        linestyle="--",
        color="#888888",
        linewidth=1.5,
        alpha=0.6,
        zorder=2,
    )

    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(vmin=0.23, vmax=0.32)

    for key, label, marker, size, offset in points:
        ms = rec[key]["speed"]["ms_per_image"]
        fid = rec[key]["FID"]
        lpips = rec[key]["diversity"]["pairwise_lpips"]

        ax1.scatter(
            [ms],
            [fid],
            c=[lpips],
            cmap=cmap,
            norm=norm,
            marker=marker,
            s=size,
            edgecolors="#1A202C",
            linewidths=0.9,
            zorder=4,
        )

        if key in ("vae", "dcgan"):
            text = f"{label}\nFID {fid:.2f} | {ms:.2f} ms\nLPIPS {lpips:.3f}"
        else:
            text = f"{label}\nFID {fid:.2f} | {ms:.1f} ms"

        arrow_kw = (
            dict(arrowstyle="->", color="#4A5568", lw=0.95, shrinkA=0, shrinkB=4)
            if key in ("ddim50_eta1", "ddim100_eta1", "ddpm")
            else dict(arrowstyle="-", color="#A0AEC0", lw=0.75, shrinkA=0, shrinkB=4)
        )

        ax1.annotate(
            text,
            xy=(ms, fid),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color="#1A202C",
            ha="left" if offset[0] >= 0 else "center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E0", alpha=0.92, lw=0.7),
            arrowprops=arrow_kw,
            zorder=5,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, pad=0.025, fraction=0.045)
    cbar.set_label("Pairwise LPIPS (higher = more diverse)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.5)

    ax1.set_xscale("log")
    ax1.set_xlim(0.05, 750)
    ax1.set_ylim(19, 74)
    ax1.set_xticks([0.1, 1, 10, 100, 500])
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_title("Quality vs. Speed Trade-off (CelebA, 2,000 Samples)")
    ax1.set_xlabel("Inference Latency (ms/image, log scale)")
    ax1.set_ylabel("FID (lower is better)")
    ax1.grid(True, which="major", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(
        0.02, 0.03,
        "↙ Faster & Better Quality",
        transform=ax1.transAxes,
        fontsize=8.8,
        fontweight="bold",
        color="#2F855A",
        ha="left",
        va="bottom",
    )

    # --- Panel phải: FID & Diversity Comparison ---
    bar_items: List[Tuple[str, str]] = [
        ("vae", "VAE"),
        ("dcgan", "DCGAN"),
        ("ddpm", "DDPM\n(T=500)"),
        ("ddim100_eta1", "DDIM-100\n(η=1)"),
    ]
    x_pos = np.arange(len(bar_items))
    bar_labels = [lbl for _, lbl in bar_items]
    fids = [rec[k]["FID"] for k, _ in bar_items]
    lpips_vals = [rec[k]["diversity"]["pairwise_lpips"] for k, _ in bar_items]

    width = 0.36
    bars_fid = ax2.bar(
        x_pos - width / 2 - 0.01,
        fids,
        width=width,
        color="#2B6CB0",
        edgecolor="#1A202C",
        linewidth=0.6,
        label="FID (↓ better)",
        zorder=3,
    )
    ax2.set_ylim(0, 78)
    ax2.set_ylabel("FID (lower is better)", color="#2B6CB0", fontweight="bold")
    ax2.tick_params(axis="y", colors="#2B6CB0")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bar_labels, fontsize=9.2, fontweight="bold")
    ax2.set_title("FID & Diversity Comparison")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    bars_lpips = ax2_r.bar(
        x_pos + width / 2 + 0.01,
        lpips_vals,
        width=width,
        color="#DD6B20",
        edgecolor="#1A202C",
        linewidth=0.6,
        label="Pairwise LPIPS (↑ diverse)",
        zorder=3,
    )
    ax2_r.set_ylim(0, 0.39)
    ax2_r.set_ylabel("Pairwise LPIPS (higher is better)", color="#C05621", fontweight="bold")
    ax2_r.tick_params(axis="y", colors="#C05621")
    ax2_r.spines["top"].set_visible(False)

    for b, val in zip(bars_fid, fids):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 1.1,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1A365D",
        )
    for b, val in zip(bars_lpips, lpips_vals):
        ax2_r.text(
            b.get_x() + b.get_width() / 2,
            val + 0.006,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#9C4221",
        )

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    out_path = os.path.join(FIGURES_DIR, "compare_models_trilemma.png")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_ddpm_tiles(grid_path: str, num_tiles: int = 8) -> torch.Tensor:
    """Cắt num_tiles ảnh 64x64 đầu tiên từ lưới 4x4 (padding=2) của DDPM."""
    img = Image.open(grid_path).convert("RGB")
    tiles = []
    for idx in range(num_tiles):
        r, c = divmod(idx, 4)
        left = 2 + c * 66
        top = 2 + r * 66
        tile = img.crop((left, top, left + 64, top + 64))
        arr = np.asarray(tile, dtype=np.float32) / 255.0
        tiles.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tiles, dim=0)


def plot_visual_comparison() -> str:
    """Vẽ compare_models_visual.png (4 hàng × 8 cột: Real, VAE, DCGAN, DDPM)."""
    rec = _load_eval_records()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Hàng 1: Real (CelebA Test, seed=42)
    _, _, test_loader = get_dataloaders(
        name="celeba",
        root=os.path.join(ROOT_DIR, "data"),
        batch_size=64,
    )
    test_ds = test_loader.dataset
    rng = np.random.default_rng(42)
    indices = rng.choice(len(test_ds), size=8, replace=False)
    real_imgs = torch.stack([denormalize(test_ds[int(i)][0], clamp=True) for i in indices], dim=0)

    # 2. Hàng 2: VAE (seed=42)
    vae_ckpt = os.path.join(CHECKPOINTS_DIR, "vae_celeba_best.pt")
    vae_cfg = torch.load(vae_ckpt, map_location="cpu", weights_only=False).get("config") or {}
    vae = VAE(
        in_channels=vae_cfg.get("in_channels", 3),
        latent_dim=vae_cfg.get("latent_dim", 128),
    ).to(device)
    load_checkpoint(vae_ckpt, models={"vae": vae}, map_location=device, restore_rng=False)
    vae.eval()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    vae_imgs = denormalize(vae.sample(8, device=device).cpu(), clamp=True)

    # 3. Hàng 3: DCGAN (seed=42)
    dcgan_ckpt = os.path.join(CHECKPOINTS_DIR, "dcgan_celeba_last.pt")
    dcgan_cfg = torch.load(dcgan_ckpt, map_location="cpu", weights_only=False).get("config") or {}
    dcgan = DCGAN(
        nz=dcgan_cfg.get("nz", 100),
        ngf=dcgan_cfg.get("ngf", 64),
        ndf=dcgan_cfg.get("ndf", 64),
    ).to(device)
    load_checkpoint(dcgan_ckpt, models={"G": dcgan.generator}, map_location=device, restore_rng=False)
    dcgan.eval()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    dcgan_imgs = denormalize(dcgan.sample(8, device=device).cpu(), clamp=True)

    # 4. Hàng 4: DDPM (T=500, EMA) lấy 8 ảnh đầu từ ablation_ddpm500_ema.png
    ddpm_grid_path = os.path.join(OUTPUT_DIR, "samples", "ddpm", "ablation_ddpm500_ema.png")
    ddpm_imgs = _extract_ddpm_tiles(ddpm_grid_path, num_tiles=8)

    rows = [
        (real_imgs, "Real (CelebA Test)\nGround Truth (64×64)"),
        (
            vae_imgs,
            f"VAE (z=128)\nFID: {rec['vae']['FID']:.2f} | {rec['vae']['speed']['ms_per_image']:.2f} ms/img",
        ),
        (
            dcgan_imgs,
            f"DCGAN (Epoch 25)\nFID: {rec['dcgan']['FID']:.2f} | {rec['dcgan']['speed']['ms_per_image']:.2f} ms/img",
        ),
        (
            ddpm_imgs,
            f"DDPM (T=500, EMA)\nFID: {rec['ddpm']['FID']:.2f} | {rec['ddpm']['speed']['ms_per_image']:.1f} ms/img",
        ),
    ]

    fig, axes = plt.subplots(len(rows), 1, figsize=(12.2, 6.2), dpi=300)
    for ax, (imgs, lbl) in zip(axes, rows):
        strip = make_grid(imgs, nrow=8, padding=2, pad_value=1.0).permute(1, 2, 0).numpy()
        ax.imshow(strip)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylabel(
            lbl,
            rotation=0,
            ha="right",
            va="center",
            labelpad=12,
            fontsize=9.5,
            fontweight="bold",
            color="#1A202C",
        )

    fig.suptitle(
        "Visual Comparison Across Generative Models (CelebA 64×64, seed=42)",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.22, right=0.985, top=0.90, bottom=0.02, hspace=0.14)

    out_path = os.path.join(FIGURES_DIR, "compare_models_visual.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    _configure_style()
    p1 = plot_trilemma()
    p2 = plot_visual_comparison()
    print("Generated figures:")
    for p in (p1, p2):
        print(f" - {p}")


if __name__ == "__main__":
    main()
