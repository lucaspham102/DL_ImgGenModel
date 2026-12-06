"""
demo/tab_dcgan.py - Tab 4 (Stub sạch bàn giao cho Khoa, an toàn đa người dùng).

Khoa chỉ cần bổ sung phần Truncation Trick, Latent Walk và Epoch Progression (15 -> 20 -> 25)
vào file này mà không cần sửa app.py hay các file tab khác.
"""

from __future__ import annotations

from typing import Any, Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import ModelLoader, make_grid_pil, sanitize_seed, timed_run


@torch.inference_mode()
def run_dcgan_basic(
    num_images: int,
    seed: Any,
    loader: ModelLoader,
) -> Tuple[Image.Image, str]:
    """Sinh mẫu cơ bản từ checkpoint DCGAN (epoch 25) bằng Generator cục bộ."""
    num_images = max(1, min(int(num_images), 8))
    seed_int = sanitize_seed(seed)
    nrow = 2 if num_images <= 4 else 4
    dcgan = loader.get_dcgan()
    was_training = dcgan.generator.training
    try:
        dcgan.generator.eval()
        gen = torch.Generator(device=loader.device).manual_seed(seed_int)
        imgs, elapsed_ms = timed_run(
            lambda: dcgan.generator(torch.randn(num_images, dcgan.nz, device=loader.device, generator=gen)),
            loader.device,
        )
    finally:
        dcgan.generator.train(was_training)

    metrics = loader.get_eval_metrics().get("dcgan", {})
    fid = metrics.get("FID", "N/A")
    lpips = (metrics.get("diversity") or {}).get("pairwise_lpips", "N/A")
    fid_str = f"{fid:.2f}" if isinstance(fid, (int, float)) else str(fid)
    lp_str = f"{lpips:.3f}" if isinstance(lpips, (int, float)) else str(lpips)
    info_md = (
        f"FID {fid_str} · LPIPS {lp_str} · {elapsed_ms / 1000.0:.2f}s ({elapsed_ms:.1f} ms / {num_images} ảnh)"
    )
    return make_grid_pil(imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98), info_md


def build_dcgan_tab(loader: ModelLoader) -> None:
    """Dựng khung Tab DCGAN và đánh dấu chỗ cắm phần bonus cho Khoa."""
    with gr.Row(equal_height=False, elem_classes=["control-bar"]):
        num_images = gr.Radio(choices=[4, 8], value=4, label="Số ảnh", show_label=True, container=True, scale=2)
        seed = gr.Number(value=42, precision=0, label="Seed", show_label=True, container=True, scale=2)
        gen_btn = gr.Button("Sinh mẫu DCGAN", variant="primary", scale=2, min_width=120)

    with gr.Column(elem_classes=["mono-card"]):
        gr.HTML('<div class="card-title">DCGAN (Epoch 25)</div>')
        dcgan_grid = gr.Image(
            type="pil",
            show_label=False,
            buttons=[],
            container=False,
            interactive=False,
            elem_classes=["clean-img"],
        )
        dcgan_info = gr.Markdown()

    gen_btn.click(
        fn=lambda n, s: run_dcgan_basic(n, s, loader),
        inputs=[num_images, seed],
        outputs=[dcgan_grid, dcgan_info],
        concurrency_id="gpu_queue",
        concurrency_limit=1,
    )

    # TODO (Khoa): Cắm thêm 3 tính năng bonus ngay bên dưới đây trong build_dcgan_tab()
    # (Nhớ bọc handler mới bằng @torch.inference_mode() và dùng torch.Generator cục bộ):
    # 1. Truncation Trick:
    #    - Tạo z từ scipy.stats.truncnorm hoặc kẹp/lọc norm theo ngưỡng psi (0.3 -> 1.0),
    #      rồi đưa qua `dcgan.generator(z)` để so sánh Độ nét vs Độ đa dạng.
    # 2. Latent Walk / Interpolation:
    #    - Dùng trực tiếp `dcgan.interpolate(z1, z2, steps=8)` có sẵn trong `models/dcgan/dcgan.py`!
    # 3. Epoch Progression (15 -> 20 -> 25):
    #    - Nạp lần lượt `loader.get_dcgan("outputs/checkpoints/dcgan_celeba_epoch015.pt")`,
    #      `...epoch020.pt`, `...epoch025.pt` với cùng 1 tensor `z` cố định để chiếu tiến trình hội tụ.
