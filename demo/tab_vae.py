"""
demo/tab_vae.py - Tab 3 (Stub sạch bàn giao cho Khánh, an toàn đa người dùng).

Khánh chỉ cần bổ sung phần Reconstruction & SLERP / Latent Walk vào file này
mà không cần sửa app.py hay các file tab khác.
"""

from __future__ import annotations

from typing import Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import ModelLoader, make_grid_pil, timed_run


@torch.inference_mode()
def run_vae_basic(
    num_images: int,
    seed: int,
    loader: ModelLoader,
) -> Tuple[Image.Image, str]:
    """Sinh mẫu cơ bản từ checkpoint VAE đã chốt bằng Generator cục bộ."""
    num_images = max(1, min(int(num_images), 8))
    nrow = 2 if num_images <= 4 else 4
    vae = loader.get_vae()
    was_training = vae.training
    try:
        vae.eval()
        gen = torch.Generator(device=loader.device).manual_seed(int(seed))
        imgs, elapsed_ms = timed_run(
            lambda: vae.decode(torch.randn(num_images, vae.latent_dim, device=loader.device, generator=gen)),
            loader.device,
        )
    finally:
        vae.train(was_training)

    metrics = loader.get_eval_metrics().get("vae", {})
    fid = metrics.get("FID", "N/A")
    lpips = (metrics.get("diversity") or {}).get("pairwise_lpips", "N/A")
    info_md = (
        f"- **VAE (`vae_celeba_best.pt`, epoch=40, latent_dim=128):** "
        f"`{elapsed_ms:.2f} ms` cho {num_images} ảnh (`{elapsed_ms / max(num_images, 1):.3f} ms/ảnh`)\n"
        f"- **Benchmark chuẩn:** `FID={fid}` | `Pairwise LPIPS={lpips}`"
    )
    return make_grid_pil(imgs, nrow=nrow, padding=2, scale_factor=2), info_md


def build_vae_tab(loader: ModelLoader) -> None:
    """Dựng khung Tab VAE và đánh dấu chỗ cắm phần bonus cho Khánh."""
    gr.Markdown(
        "## VAE Studio (Tab bàn giao cho Khánh)\n"
        "Khung sinh mẫu cơ bản đã kết nối sẵn `loader.get_vae()` và chạy ổn định. "
        "Khánh mở file `demo/tab_vae.py` để cắm thêm phần **Reconstruction** và **SLERP / Latent Walk**."
    )

    with gr.Row():
        num_images = gr.Radio(choices=[4, 8], value=4, label="Số ảnh sinh (tối đa 8)")
        seed = gr.Number(value=42, precision=0, label="Seed")
        gen_btn = gr.Button("Sinh mẫu VAE cơ bản", variant="primary")

    vae_grid = gr.Image(label="Ảnh sinh từ VAE (z ~ N(0, I))", type="pil", height=None)
    vae_info = gr.Markdown()

    gen_btn.click(
        fn=lambda n, s: run_vae_basic(n, s, loader),
        inputs=[num_images, seed],
        outputs=[vae_grid, vae_info],
    )

    # TODO (Khánh): Cắm thêm 2 tính năng bonus ngay bên dưới đây trong build_vae_tab()
    # (Nhớ bọc handler mới bằng @torch.inference_mode() và dùng torch.Generator cục bộ):
    # 1. Image Reconstruction:
    #    - Dùng `loader.get_celeba_test_samples()` hoặc ảnh upload (qua `preprocess_uploaded_image`).
    #    - Gọi `recon = loader.get_vae().reconstruct(x)` rồi hiển thị Ảnh gốc | Ảnh tái tạo cạnh nhau.
    # 2. Latent Walk / SLERP Interpolation:
    #    - Lấy `mu1, _ = vae.encode(x1)` và `mu2, _ = vae.encode(x2)` (hoặc 2 vector ngẫu nhiên z1, z2),
    #      nội suy tuyến tính / SLERP rồi giải mã bằng `vae.decode(z_interp)` và render bằng `make_grid_pil`.
    gr.Markdown(
        "> **Hướng dẫn cắm code cho Khánh (`demo/tab_vae.py`):**\n"
        "> - Dùng `vae = loader.get_vae()` để gọi `vae.reconstruct(x)` (nhận `(B, 3, 64, 64)` trong `[-1, 1]`).\n"
        "> - Dùng `vae.encode(x)` -> nội suy SLERP trên `mu` -> `vae.decode(z)` để dựng dải Latent Walk.\n"
        "> - Nhớ bọc các handler mới bằng `@torch.inference_mode()` và trả về `PIL.Image` trong RAM."
    )
