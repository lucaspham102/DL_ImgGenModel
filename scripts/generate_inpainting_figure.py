"""
scripts/generate_inpainting_figure.py - Tạo hình báo cáo 300 DPI cho mục Bonus RePaint Inpainting.

Xuất file:
    outputs/figures/bonus_ddpm_inpainting.png
    - 4 hàng CelebA Test với 4 kiểu che khác nhau: Mắt, Miệng & cằm, Khối giữa, Nửa mặt phải.
    - 4 cột: Original | Masked Input | Inpaint (U=1) | RePaint (U=3).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataloader import denormalize
from demo.model_loader import get_model_loader
from demo.tab_ddpm import MASK_PRESETS, build_rect_mask, make_masked_preview_pil


def _to_rgb_array(t: torch.Tensor):
    img_01 = denormalize(t.detach().float().cpu(), clamp=True)
    return img_01.permute(1, 2, 0).numpy()


def main() -> None:
    loader = get_model_loader()
    ddpm = loader.get_ddpm(use_ema=True)
    samples = loader.get_celeba_test_samples()
    by_id = {s["id"]: s for s in samples}

    cases = [
        {
            "sample": by_id.get("182644.jpg", samples[1]),
            "row_label": "Eyes Mask\n(Che vùng mắt)",
            "coords": MASK_PRESETS["Che vùng mắt (Eyes)"],
            "seed": 42,
        },
        {
            "sample": by_id.get("182659.jpg", samples[5]),
            "row_label": "Mouth & Chin\n(Che miệng & cằm)",
            "coords": MASK_PRESETS["Che miệng & cằm (Mouth)"],
            "seed": 42,
        },
        {
            "sample": by_id.get("182641.jpg", samples[0]),
            "row_label": "Center Block\n(Khối vuông giữa mặt)",
            "coords": MASK_PRESETS["Khối vuông giữa mặt (Center Block)"],
            "seed": 42,
        },
        {
            "sample": by_id.get("182661.jpg", samples[7]),
            "row_label": "Right Half\n(Che nửa mặt phải)",
            "coords": MASK_PRESETS["Nửa mặt phải (Right Half)"],
            "seed": 101,
        },
    ]

    col_titles = [
        "Original (CelebA Test)",
        "Masked Input",
        "Inpaint (U = 1, No Jump)",
        "RePaint (U = 3, Jump-back)",
    ]

    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.8))
    fig.patch.set_facecolor("white")

    for r_idx, case in enumerate(cases):
        x_known = case["sample"]["tensor"].unsqueeze(0).to(loader.device)
        x1, y1, x2, y2 = case["coords"]
        mask = build_rect_mask(x1, y1, x2, y2, size=64).to(loader.device)

        masked_pil = make_masked_preview_pil(x_known, mask, upscale=64)
        out_u1 = ddpm.inpaint(
            x_known,
            mask,
            sampler="ddim",
            sample_steps=100,
            eta=1.0,
            resample_steps=1,
            seed=case["seed"],
        )
        out_u3 = ddpm.inpaint(
            x_known,
            mask,
            sampler="ddim",
            sample_steps=100,
            eta=1.0,
            resample_steps=3,
            seed=case["seed"],
        )

        panels = [
            _to_rgb_array(x_known[0]),
            masked_pil,
            _to_rgb_array(out_u1[0]),
            _to_rgb_array(out_u3[0]),
        ]

        for c_idx, img_data in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(img_data, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.8)

            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11, fontweight="bold", pad=10)
            if c_idx == 0:
                ax.set_ylabel(
                    f"{case['row_label']}\n[{case['sample']['id']}]",
                    fontsize=9.5,
                    fontweight="bold",
                    labelpad=8,
                )

    fig.suptitle(
        "Zero-Training RePaint Inpainting on SmallDDPM (CelebA Test 64×64, DDIM-100, η=1.0, EMA)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])

    out_path = PROJECT_ROOT / "outputs" / "figures" / "bonus_ddpm_inpainting.png"
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Đã xuất hình báo cáo 300 DPI tại: {out_path}")


if __name__ == "__main__":
    main()
