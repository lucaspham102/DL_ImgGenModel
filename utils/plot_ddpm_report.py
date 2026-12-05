"""
utils/plot_ddpm_report.py - Xuất 3 hình báo cáo chất lượng cao (300 DPI) cho DDPM/DDIM trên CelebA.
"""

import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
SAMPLES_DIR = os.path.join(OUTPUT_DIR, "samples", "ddpm")


def _load_json(path: str):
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
        "legend.fontsize": 9.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_loss_curve() -> str:
    history = _load_json(os.path.join(OUTPUT_DIR, "logs", "ddpm_celeba_linear_history.json"))
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]

    best_idx = int(np.argmin(val_loss))
    best_epoch = epochs[best_idx]
    best_val = val_loss[best_idx]

    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300)
    ax.plot(
        epochs,
        train_loss,
        color="#1F77B4",
        marker="o",
        markersize=4.2,
        linewidth=2.0,
        label="Train Loss",
    )
    ax.plot(
        epochs,
        val_loss,
        color="#D62728",
        marker="s",
        markersize=4.2,
        linewidth=2.0,
        label="Validation Loss",
    )

    ax.axvline(best_epoch, color="#2CA02C", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.scatter(
        [best_epoch],
        [best_val],
        color="#2CA02C",
        marker="*",
        s=170,
        zorder=5,
        edgecolors="black",
        linewidths=0.6,
        label=f"Best Val Loss (Epoch {best_epoch}: {best_val:.5f})",
    )
    ax.annotate(
        f"Best Val: {best_val:.5f}\n(Epoch {best_epoch})",
        xy=(best_epoch, best_val),
        xytext=(best_epoch - 6.5, best_val + 0.0085),
        fontsize=9.2,
        fontweight="bold",
        color="#1E6B1E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FAF0", edgecolor="#2CA02C", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2CA02C", lw=1.2, connectionstyle="arc3,rad=0.15"),
    )

    ax.set_title("SmallDDPM Training & Validation Loss (CelebA 64x64, Linear T=500)", pad=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Noise Prediction Loss")
    ax.set_xticks(range(1, max(epochs) + 1, 2))
    ax.set_xlim(0.5, max(epochs) + 0.5)
    ax.set_ylim(0.020, max(max(train_loss), max(val_loss)) + 0.004)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    out_path = os.path.join(FIGURES_DIR, "ddpm_loss_curve.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _load_eval_records() -> Dict[str, dict]:
    files = {
        "ddpm_500": "eval_ddpm_celeba.json",
        "ddim_20_eta0": "eval_ddpm_ddim20_celeba.json",
        "ddim_50_eta0": "eval_ddpm_ddim50_celeba.json",
        "ddim_100_eta0": "eval_ddpm_ddim100_celeba.json",
        "ddim_20_eta1": "eval_ddpm_ddim20_eta1_celeba.json",
        "ddim_50_eta1": "eval_ddpm_ddim50_eta1_celeba.json",
        "ddim_100_eta1": "eval_ddpm_ddim100_eta1_celeba.json",
        "ddim_50_noema": "eval_ddpm_ddim50_noema_celeba.json",
    }
    return {k: _load_json(os.path.join(OUTPUT_DIR, fname)) for k, fname in files.items()}


def plot_ablation_tradeoff() -> str:
    rec = _load_eval_records()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel 1: FID vs Latency (ms/img, log scale) ---
    eta1_keys = ["ddim_20_eta1", "ddim_50_eta1", "ddim_100_eta1"]
    eta0_keys = ["ddim_20_eta0", "ddim_50_eta0", "ddim_100_eta0"]
    steps_list = [20, 50, 100]

    x_eta1 = [rec[k]["speed"]["ms_per_image"] for k in eta1_keys]
    y_eta1 = [rec[k]["FID"] for k in eta1_keys]
    x_eta0 = [rec[k]["speed"]["ms_per_image"] for k in eta0_keys]
    y_eta0 = [rec[k]["FID"] for k in eta0_keys]

    ax1.plot(
        x_eta1, y_eta1,
        color="#2CA02C", marker="o", markersize=7.5, linewidth=2.2,
        label="DDIM (eta=1.0, EMA)", zorder=4,
    )
    ax1.plot(
        x_eta0, y_eta0,
        color="#FF7F0E", marker="s", markersize=7.0, linewidth=2.0, linestyle="--",
        label="DDIM (eta=0.0, EMA)", zorder=3,
    )

    ddpm_x = rec["ddpm_500"]["speed"]["ms_per_image"]
    ddpm_y = rec["ddpm_500"]["FID"]
    ax1.axhline(ddpm_y, color="#1F77B4", linestyle=":", linewidth=1.3, alpha=0.85)
    ax1.scatter(
        [ddpm_x], [ddpm_y],
        color="#1F77B4", marker="*", s=220, edgecolors="black", linewidths=0.6,
        label="DDPM 500 (EMA)", zorder=5,
    )

    noema_x = rec["ddim_50_noema"]["speed"]["ms_per_image"]
    noema_y = rec["ddim_50_noema"]["FID"]
    ax1.scatter(
        [noema_x], [noema_y],
        color="#D62728", marker="X", s=110, edgecolors="black", linewidths=0.5,
        label="DDIM 50 (eta=0.0, no-EMA)", zorder=5,
    )

    # Step annotations with careful offsets to avoid overlap
    eta1_offsets = {20: (8, -4), 50: (8, -10), 100: (8, -10)}
    eta0_offsets = {20: (8, 5), 50: (-12, 8), 100: (8, 5)}
    for s, x, y in zip(steps_list, x_eta1, y_eta1):
        dx, dy = eta1_offsets[s]
        ax1.annotate(f"{s} steps", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color="#1E6B1E", fontweight="bold")
    for s, x, y in zip(steps_list, x_eta0, y_eta0):
        dx, dy = eta0_offsets[s]
        ax1.annotate(f"{s} steps", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color="#B85300")

    ax1.annotate(
        f"500 steps\nFID {ddpm_y:.2f}",
        (ddpm_x, ddpm_y),
        xytext=(-58, 12),
        textcoords="offset points",
        fontsize=8.5,
        color="#145280",
        fontweight="bold",
    )
    ax1.annotate(
        f"no-EMA\nFID {noema_y:.2f}",
        (noema_x, noema_y),
        xytext=(10, -4),
        textcoords="offset points",
        fontsize=8.5,
        color="#A01A1A",
        fontweight="bold",
    )

    ax1.set_xscale("log")
    ax1.set_xticks([10, 20, 50, 100, 200, 400])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(9, 480)
    ax1.set_ylim(25, 56)
    ax1.set_title("Quality vs. Speed Trade-off (2,000 CelebA Samples)")
    ax1.set_xlabel("Inference Latency (ms/image, log scale)")
    ax1.set_ylabel("FID (lower is better)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel 2: Horizontal Bar Chart of FID + Speedup vs DDPM 500 ---
    ordered: List[Tuple[str, str, str]] = [
        ("ddim_100_eta1", "DDIM 100 (eta=1.0, EMA)", "#2CA02C"),
        ("ddpm_500", "DDPM 500 (EMA)", "#1F77B4"),
        ("ddim_50_eta1", "DDIM 50 (eta=1.0, EMA)", "#4DB84D"),
        ("ddim_20_eta1", "DDIM 20 (eta=1.0, EMA)", "#7CD17C"),
        ("ddim_20_eta0", "DDIM 20 (eta=0.0, EMA)", "#FFAD60"),
        ("ddim_50_eta0", "DDIM 50 (eta=0.0, EMA)", "#FF7F0E"),
        ("ddim_100_eta0", "DDIM 100 (eta=0.0, EMA)", "#CC5800"),
        ("ddim_50_noema", "DDIM 50 (eta=0.0, no-EMA)", "#D62728"),
    ]
    labels = [item[1] for item in ordered]
    fids = [rec[item[0]]["FID"] for item in ordered]
    colors = [item[2] for item in ordered]
    speedups = [ddpm_x / rec[item[0]]["speed"]["ms_per_image"] for item in ordered]

    y_pos = np.arange(len(ordered))
    bars = ax2.barh(y_pos, fids, color=colors, height=0.64, edgecolor="#333333", linewidth=0.5)
    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.0)
    ax2.set_xlim(0, max(fids) + 14.5)
    ax2.set_xlabel("FID (lower is better)")
    ax2.set_title("FID & Speedup vs. DDPM 500")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, fid_val, spd in zip(bars, fids, speedups):
        spd_str = "1.0x" if abs(spd - 1.0) < 0.05 else f"{spd:.1f}x"
        ax2.text(
            fid_val + 0.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{fid_val:.2f} ({spd_str})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#222222",
        )

    out_path = os.path.join(FIGURES_DIR, "ddpm_ablation_tradeoff.png")
    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_visual_strip() -> str:
    rec = _load_eval_records()
    rows = [
        ("ablation_ddpm500_ema.png", "ddpm_500", "DDPM 500 (EMA)"),
        ("ablation_ddim100_eta1_ema.png", "ddim_100_eta1", "DDIM 100 (eta=1.0, EMA)"),
        ("ablation_ddim50_eta1_ema.png", "ddim_50_eta1", "DDIM 50 (eta=1.0, EMA)"),
        ("ablation_ddim50_ema.png", "ddim_50_eta0", "DDIM 50 (eta=0.0, EMA)"),
        ("ablation_ddim50_noema.png", "ddim_50_noema", "DDIM 50 (eta=0.0, no-EMA)"),
    ]

    strips = []
    row_labels = []
    for fname, key, title in rows:
        img = Image.open(os.path.join(SAMPLES_DIR, fname)).convert("RGB")
        # Grid is 4x4 of 64x64 tiles with 2px padding around each tile -> row 1 spans y=[0, 68)
        row_h = (img.height - 2) // 4 + 2
        strip = np.asarray(img.crop((0, 0, img.width, row_h)))
        strips.append(strip)
        fid_val = rec[key]["FID"]
        ms_val = rec[key]["speed"]["ms_per_image"]
        row_labels.append(f"{title}\nFID: {fid_val:.2f} | {ms_val:.1f} ms/img")

    fig, axes = plt.subplots(len(strips), 1, figsize=(8.2, 7.6), dpi=300)
    for ax, strip, lbl in zip(axes, strips, row_labels):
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
            fontsize=9.3,
            fontweight="bold",
            color="#222222",
        )

    fig.suptitle(
        "Visual Comparison Across Samplers (CelebA 64x64, seed=42)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.33, right=0.98, top=0.93, bottom=0.02, hspace=0.14)

    out_path = os.path.join(FIGURES_DIR, "ddpm_ablation_visual_strip.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    _configure_style()
    p1 = plot_loss_curve()
    p2 = plot_ablation_tradeoff()
    p3 = plot_ablation_visual_strip()
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(f" - {p}")


if __name__ == "__main__":
    main()
