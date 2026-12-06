"""
demo/tab_dcgan.py - Tab 4 (Stub sạch bàn giao cho Khoa, an toàn đa người dùng).

Khoa chỉ cần bổ sung phần Truncation Trick, Latent Walk và Epoch Progression (15 -> 20 -> 25)
vào file này mà không cần sửa app.py hay các file tab khác.
"""

from __future__ import annotations

from typing import Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import ModelLoader, make_grid_pil, timed_run


@torch.inference_mode()
def run_dcgan_basic(
    num_images: int,
    seed: int,
    loader: ModelLoader,
) -> Tuple[Image.Image, str]:
    """Sinh mẫu cơ bản từ checkpoint DCGAN (epoch 25) bằng Generator cục bộ."""
    num_images = max(1, min(int(num_images), 8))
    nrow = 2 if num_images <= 4 else 4
    dcgan = loader.get_dcgan()
    was_training = dcgan.generator.training
    try:
        dcgan.generator.eval()
        gen = torch.Generator(device=loader.device).manual_seed(int(seed))
        imgs, elapsed_ms = timed_run(
            lambda: dcgan.generator(torch.randn(num_images, dcgan.nz, device=loader.device, generator=gen)),
            loader.device,
        )
    finally:
        dcgan.generator.train(was_training)

    metrics = loader.get_eval_metrics().get("dcgan", {})
    fid = metrics.get("FID", "N/A")
    lpips = (metrics.get("diversity") or {}).get("pairwise_lpips", "N/A")
    info_md = (
        f"- **DCGAN (`dcgan_celeba_epoch025.pt`, epoch=25, nz=100):** "
        f"`{elapsed_ms:.2f} ms` cho {num_images} ảnh (`{elapsed_ms / max(num_images, 1):.3f} ms/ảnh`)\n"
        f"- **Benchmark chuẩn:** `FID={fid}` | `Pairwise LPIPS={lpips}`"
    )
    return make_grid_pil(imgs, nrow=nrow, padding=2, scale_factor=2), info_md


def build_dcgan_tab(loader: ModelLoader) -> None:
    """Dựng khung Tab DCGAN và đánh dấu chỗ cắm phần bonus cho Khoa."""
    gr.Markdown(
        "## DCGAN Studio (Tab bàn giao cho Khoa)\n"
        "Khung sinh mẫu cơ bản đã kết nối sẵn `loader.get_dcgan()` (Epoch 25) và chạy ổn định. "
        "Khoa mở file `demo/tab_dcgan.py` để cắm thêm **Truncation Trick**, **Latent Walk** và **Epoch 15 → 20 → 25**."
    )

    with gr.Row():
        num_images = gr.Radio(choices=[4, 8], value=4, label="Số ảnh sinh (tối đa 8)")
        seed = gr.Number(value=42, precision=0, label="Seed")
        gen_btn = gr.Button("Sinh mẫu DCGAN cơ bản", variant="primary")

    dcgan_grid = gr.Image(label="Ảnh sinh từ DCGAN Generator (Epoch 25)", type="pil", height=None)
    dcgan_info = gr.Markdown()

    gen_btn.click(
        fn=lambda n, s: run_dcgan_basic(n, s, loader),
        inputs=[num_images, seed],
        outputs=[dcgan_grid, dcgan_info],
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
    gr.Markdown(
        "> **Hướng dẫn cắm code cho Khoa (`demo/tab_dcgan.py`):**\n"
        "> - Dùng `dcgan = loader.get_dcgan()` và gọi sẵn `dcgan.interpolate(z1, z2, steps=8)`.\n"
        "> - So sánh tiến hóa Epoch 15 -> 20 -> 25 bằng `loader.get_dcgan('outputs/checkpoints/dcgan_celeba_epoch015.pt')` (đã có cache).\n"
        "> - Nhớ bọc các handler mới bằng `@torch.inference_mode()` và trả về `PIL.Image` trong RAM."
    )
