"""
app.py - Entry point của Interactive Web Demo (VAE vs DCGAN vs SmallDDPM + RePaint Inpainting).

Hỗ trợ chế độ Public Multi-User (hàng đợi chống tràn VRAM concurrency=1, max_size=20).
Chạy ứng dụng:
    py -3.14 app.py
"""

from __future__ import annotations

import argparse
import gradio as gr

from demo.model_loader import ModelLoader, get_model_loader
from demo.tab_compare import build_compare_tab
from demo.tab_dcgan import build_dcgan_tab
from demo.tab_ddpm import build_ddpm_tab
from demo.tab_vae import build_vae_tab

MOBILE_CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}
@media (max-width: 768px) {
    .gradio-container {
        padding: 8px !important;
    }
}
"""


def build_app(loader: ModelLoader | None = None) -> gr.Blocks:
    """Khởi tạo giao diện Gradio 4 tab theo kiến trúc module với hàng đợi bảo vệ VRAM."""
    loader = loader or get_model_loader()

    with gr.Blocks(title="CelebA 64×64 Generative Models Demo — VAE vs DCGAN vs DDPM") as demo:
        gr.Markdown(
            "# CelebA 64×64 Generative Models — Interactive Demo & Bonus\n"
            f"**Thiết bị thực thi:** `{loader.device_name}` | "
            "**Nhóm thực hiện:** Khánh (VAE) · Khoa (DCGAN) · Dương (SmallDDPM + RePaint & App chung)"
        )

        with gr.Tabs():
            with gr.Tab("1. So sánh 3 mô hình (VAE vs DCGAN vs DDPM)"):
                build_compare_tab(loader)
            with gr.Tab("2. DDPM Studio & RePaint Inpainting"):
                build_ddpm_tab(loader)
            with gr.Tab("3. VAE Studio (Khánh)"):
                build_vae_tab(loader)
            with gr.Tab("4. DCGAN Studio (Khoa)"):
                build_dcgan_tab(loader)

    demo.queue(default_concurrency_limit=1, max_size=20)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Gradio Interactive Demo cho VAE, DCGAN và SmallDDPM")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Địa chỉ bind server (mặc định 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="Cổng web demo (mặc định 7860)")
    parser.add_argument("--share", action="store_true", help="Tạo link public Gradio share")
    args = parser.parse_args()

    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(),
        css=MOBILE_CSS,
    )


if __name__ == "__main__":
    main()
