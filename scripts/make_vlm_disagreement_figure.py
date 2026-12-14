"""
scripts/make_vlm_disagreement_figure.py - Tạo hình 300 DPI ghép ngang 3 trường hợp
lệch pha tiêu biểu giữa Metric máy (CLIP-IQA) và cảm quan mắt người (VLM MOS):
  - item_03.png (VAE): CLIP-IQA 0.98 | VLM MOS 2/5 (Giả)
  - item_21.png (DCGAN): CLIP-IQA 0.73 | VLM MOS 1/5 (Giả)
  - item_35.png (Real): CLIP-IQA 0.45 | VLM MOS 5/5 (Thật)

Xuất file:
    outputs/figures/fig_vlm_disagreement_3cases.png
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    cases = [
        {
            "path": PROJECT_ROOT / "outputs/human_eval_pack/item_03.png",
            "title": "item_03 · VAE (Ep 40)",
            "badge": "CLIP-IQA: 0.98  |  VLM MOS: 2/5 (Giả)",
            "caption": "Mờ bệt, mất tóc & răng",
            "accent": "#D97706",
            "badge_bg": "#FEF3C7",
        },
        {
            "path": PROJECT_ROOT / "outputs/human_eval_pack/item_21.png",
            "title": "item_21 · DCGAN (Ep 25)",
            "badge": "CLIP-IQA: 0.73  |  VLM MOS: 1/5 (Giả)",
            "caption": "Sụp mũi, lệch mắt trái",
            "accent": "#DC2626",
            "badge_bg": "#FEE2E2",
        },
        {
            "path": PROJECT_ROOT / "outputs/human_eval_pack/item_35.png",
            "title": "item_35 · Real (CelebA)",
            "badge": "CLIP-IQA: 0.45  |  VLM MOS: 5/5 (Thật)",
            "caption": "Ảnh thật bị CLIP-IQA phạt sáng",
            "accent": "#059669",
            "badge_bg": "#D1FAE5",
        },
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.9), dpi=300)
    for ax, c in zip(axes, cases):
        with Image.open(c["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(c["accent"])
            spine.set_linewidth(2.4)

        ax.set_title(c["title"], fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax.text(
            0.5, -0.075, c["badge"],
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=9.3, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=c["badge_bg"], edgecolor=c["accent"], lw=1.1),
        )
        ax.text(
            0.5, -0.20, c["caption"],
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=9.8, fontweight="bold", style="italic", color=c["accent"],
        )

    fig.suptitle(
        "3 Ca Lệch Pha Tiêu Biểu: CLIP-IQA vs. Đánh Giá Mù Bằng Thị Giác (VLM-as-a-Judge)",
        fontsize=12.8, fontweight="bold", color="#0F172A", y=0.98,
    )
    plt.subplots_adjust(left=0.03, right=0.97, top=0.83, bottom=0.22, wspace=0.14)

    out_path = PROJECT_ROOT / "outputs/figures/fig_vlm_disagreement_3cases.png"
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[+] Đã lưu: {out_path}")


if __name__ == "__main__":
    main()
