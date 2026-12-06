"""
demo/tab_vae.py - Tab 3 (Stub sạch bàn giao cho Khánh, an toàn đa người dùng).

Khánh chỉ cần bổ sung phần Reconstruction & SLERP / Latent Walk vào file này
mà không cần sửa app.py hay các file tab khác.
"""

from __future__ import annotations

from typing import Any, Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import ModelLoader, make_grid_pil, sanitize_seed, timed_run


@torch.inference_mode()
def run_vae_basic(
    num_images: int,
    seed: Any,
    loader: ModelLoader,
) -> Tuple[Image.Image, str]:
    """Sinh mẫu cơ bản từ checkpoint VAE đã chốt bằng Generator cục bộ."""
    num_images = max(1, min(int(num_images), 8))
    seed_int = sanitize_seed(seed)
    nrow = 2 if num_images <= 4 else 4
    vae = loader.get_vae()
    was_training = vae.training
    try:
        vae.eval()
        gen = torch.Generator(device=loader.device).manual_seed(seed_int)
        imgs, elapsed_ms = timed_run(
            lambda: vae.decode(torch.randn(num_images, vae.latent_dim, device=loader.device, generator=gen)),
            loader.device,
        )
    finally:
        vae.train(was_training)

    metrics = loader.get_eval_metrics().get("vae", {})
    fid = metrics.get("FID", "N/A")
    lpips = (metrics.get("diversity") or {}).get("pairwise_lpips", "N/A")
    fid_str = f"{fid:.2f}" if isinstance(fid, (int, float)) else str(fid)
    lp_str = f"{lpips:.3f}" if isinstance(lpips, (int, float)) else str(lpips)
    info_md = (
        f"FID {fid_str} · LPIPS {lp_str} · {elapsed_ms / 1000.0:.2f}s ({elapsed_ms:.1f} ms / {num_images} ảnh)"
    )
    return make_grid_pil(imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98), info_md


def build_vae_tab(loader: ModelLoader) -> None:
    """Dựng khung Tab VAE và đánh dấu chỗ cắm phần bonus cho Khánh."""
    with gr.Row(equal_height=False, elem_classes=["control-bar"]):
        num_images = gr.Radio(choices=[4, 8], value=4, label="Số ảnh", show_label=True, container=True, scale=2)
        seed = gr.Number(value=42, precision=0, label="Seed", show_label=True, container=True, scale=2)
        gen_btn = gr.Button("Sinh mẫu VAE", variant="primary", scale=2, min_width=120)

    with gr.Column(elem_classes=["mono-card"]):
        gr.HTML('<div class="card-title">VAE (z ~ N(0, I))</div>')
        vae_grid = gr.Image(
            type="pil",
            show_label=False,
            buttons=[],
            container=False,
            interactive=False,
            elem_classes=["clean-img"],
        )
        vae_info = gr.Markdown()

    gen_btn.click(
        fn=lambda n, s: run_vae_basic(n, s, loader),
        inputs=[num_images, seed],
        outputs=[vae_grid, vae_info],
        concurrency_id="gpu_queue",
        concurrency_limit=1,
    )

    # TODO (Khánh): Cắm thêm 2 tính năng bonus ngay bên dưới đây trong build_vae_tab()
    # (Nhớ bọc handler mới bằng @torch.inference_mode() và dùng torch.Generator cục bộ):
    # 1. Image Reconstruction:
    #    - Dùng `loader.get_celeba_test_samples()` hoặc ảnh upload (qua `preprocess_uploaded_image`).
    #    - Gọi `recon = loader.get_vae().reconstruct(x)` rồi hiển thị Ảnh gốc | Ảnh tái tạo cạnh nhau.
    # 2. Latent Walk / SLERP Interpolation:
    #    - Lấy `mu1, _ = vae.encode(x1)` và `mu2, _ = vae.encode(x2)` (hoặc 2 vector ngẫu nhiên z1, z2),
    #      nội suy tuyến tính / SLERP rồi giải mã bằng `vae.decode(z_interp)` và render bằng `make_grid_pil`.
