"""
scripts/plot_dcgan_convergence.py - Vẽ biểu đồ hội tụ DCGAN (300 DPI):
  - Panel trái: FID (↓) và Pairwise LPIPS (↑) tại Epoch 10, 15, 20, 25.
  - Panel phải: Diễn biến D(x) và D(G(z)) từ Epoch 1 -> 25 (đánh dấu vùng Ep 20-25).

Xuất file:
    outputs/figures/fig_dcgan_convergence.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    csv_path = PROJECT_ROOT / "outputs/logs/dcgan_celeba_history.csv"
    df = pd.read_csv(csv_path)
    ep_df = df[df["epoch/epoch"].notna()].copy()
    ep_df["epoch"] = ep_df["epoch/epoch"].astype(int)
    ep_df = ep_df.sort_values("epoch")

    eval_epochs = [10, 15, 20, 25]
    fids = []
    lpips_vals = []
    for ep in eval_epochs:
        p = PROJECT_ROOT / f"outputs/eval_dcgan_epoch{ep:03d}_celeba.json"
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        fids.append(float(d["FID"]))
        lpips_vals.append(float(d["diversity"]["pairwise_lpips"]))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=300)

    # ------------------------------------------------------------------
    # Panel trái: FID (↓) & Pairwise LPIPS (↑) qua các mốc Epoch 10, 15, 20, 25
    # ------------------------------------------------------------------
    c_fid = "#1D4ED8"
    c_lp = "#059669"

    l1 = ax1.plot(eval_epochs, fids, marker="o", markersize=7.5, linewidth=2.2, color=c_fid, label="FID (↓ tốt hơn)")
    ax1.set_title("(a) Chất lượng (FID) & Độ đa dạng (LPIPS) theo Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("FID (↓)", color=c_fid, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=c_fid)
    ax1.set_xticks(eval_epochs)
    ax1.set_ylim(29.5, 43.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    for ep, fid_v in zip(eval_epochs, fids):
        below = ep in (15, 25)
        va = "top" if below else "bottom"
        txt = f"{fid_v:.2f}" + (" (Best)" if ep == 25 else "")
        ax1.annotate(
            txt,
            xy=(ep, fid_v),
            xytext=(0, -11 if below else 8),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold" if ep == 25 else "normal",
            color=c_fid,
        )
    ax1.scatter([25], [fids[-1]], s=110, facecolors="none", edgecolors="#DC2626", linewidths=1.8, zorder=5)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(
        eval_epochs, lpips_vals, marker="s", markersize=7.0, linewidth=2.2,
        linestyle="--", color=c_lp, label="Pairwise LPIPS (↑ đa dạng hơn)",
    )
    ax1_r.set_ylabel("Pairwise LPIPS (↑)", color=c_lp, fontweight="bold")
    ax1_r.tick_params(axis="y", labelcolor=c_lp)
    ax1_r.set_ylim(0.280, 0.324)

    for ep, lp_v in zip(eval_epochs, lpips_vals):
        txt = f"{lp_v:.4f}" + (" (Peak)" if ep == 20 else "")
        offset_y = 9 if ep in (15, 20) else -13
        ax1_r.annotate(
            txt,
            xy=(ep, lp_v),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center",
            fontsize=8.6,
            fontweight="bold" if ep == 20 else "normal",
            color=c_lp,
        )
    ax1_r.scatter([20], [lpips_vals[2]], s=115, facecolors="none", edgecolors="#D97706", linewidths=1.8, zorder=5)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    # ------------------------------------------------------------------
    # Panel phải: D(x) và D(G(z)) theo Epoch 1 -> 25
    # ------------------------------------------------------------------
    epochs_all = ep_df["epoch"].to_numpy()
    d_real = ep_df["epoch/D_x"].to_numpy()
    d_fake = ep_df["epoch/D_G_z"].to_numpy()

    ax2.axvspan(20, 25, color="#FEF3C7", alpha=0.65, label="Vùng Ep 20–25: D bắt đầu áp đảo nhẹ")
    ax2.axhline(0.5, color="#64748B", linestyle=":", linewidth=1.3, label="Điểm cân bằng Nash (0.5)")
    ax2.plot(epochs_all, d_real, marker="o", markersize=4.5, linewidth=2.1, color="#0F766E", label="D(x) — Real")
    ax2.plot(epochs_all, d_fake, marker="^", markersize=4.5, linewidth=2.1, color="#DC2626", label="D(G(z)) — Fake")

    ax2.set_title("(b) Cân bằng Discriminator D(x) vs D(G(z)) (Epoch 1–25)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Xác suất trung bình đầu ra D")
    ax2.set_xlim(0.5, 25.8)
    ax2.set_ylim(0.0, 0.96)
    ax2.set_xticks([1, 5, 10, 15, 20, 25])
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2.annotate(
        f"Ep 25: D(x) = {d_real[-1]:.3f}",
        xy=(25, d_real[-1]),
        xytext=(16.5, 0.88),
        fontsize=8.8,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#99F6E4", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.0),
    )
    ax2.annotate(
        f"Ep 25: D(G(z)) = {d_fake[-1]:.3f}",
        xy=(25, d_fake[-1]),
        xytext=(15.5, 0.24),
        fontsize=8.8,
        fontweight="bold",
        color="#DC2626",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#FECACA", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0),
    )
    ax2.legend(loc="center left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)

    fig.suptitle(
        "Tiến trình hội tụ DCGAN trên CelebA 64×64 (nz=100, lr=2e-4, real_label=0.9)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = PROJECT_ROOT / "outputs/figures/fig_dcgan_convergence.png"
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[+] Đã xuất hình hội tụ DCGAN: {out_path}")


if __name__ == "__main__":
    main()
