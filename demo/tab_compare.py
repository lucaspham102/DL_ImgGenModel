"""
demo/tab_compare.py - Tab 1: So sánh trực quan Ảnh thật vs VAE vs DCGAN vs SmallDDPM.
Thiết kế tối giản Monochrome (Apple/Vercel) & Mobile-First.
"""

from __future__ import annotations

import html
import random
from typing import Any, Dict, Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import ModelLoader, make_grid_pil, sanitize_seed, timed_run

DDPM_COMPARE_CONFIG: Dict[str, Any] = {
    "sampler": "ddim",
    "sample_steps": 100,
    "eta": 1.0,
    "eval_key": "ddpm_ddim100_eta1",
}


def _card_title_html(title: str) -> str:
    return f'<div class="card-title">{html.escape(title)}</div>'


def _fmt_card_sub_html(eval_data: Dict[str, Any], live_total_ms: float) -> str:
    fid = eval_data.get("FID")
    fid_str = f"{fid:.2f}" if isinstance(fid, (int, float)) else "N/A"
    live_s = live_total_ms / 1000.0
    return f'<div class="card-sub">FID {fid_str} · {live_s:.2f}s</div>'


def build_benchmark_table_html(loader: ModelLoader) -> str:
    """Tạo bảng số liệu chuẩn 3 dòng × 4 cột gọn khít màn hình điện thoại (390px)."""
    metrics = loader.get_eval_metrics()
    params = loader.get_param_counts()

    rows = [
        ("VAE", "vae", params["vae"]["total"]),
        ("DCGAN", "dcgan", params["dcgan"]["total"]),
        ("SmallDDPM", DDPM_COMPARE_CONFIG["eval_key"], params["ddpm"]["total"]),
    ]

    body_rows = []
    for label, key, p_count in rows:
        d = metrics.get(key) or {}
        fid = d.get("FID")
        lp = (d.get("diversity") or {}).get("pairwise_lpips")
        params_str = f"{p_count / 1e6:.2f}M"
        fid_str = f"{fid:.2f}" if isinstance(fid, (int, float)) else "N/A"
        lp_str = f"{lp:.3f}" if isinstance(lp, (int, float)) else "N/A"
        body_rows.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{params_str}</td>"
            f"<td>{fid_str}</td>"
            f"<td>{lp_str}</td>"
            "</tr>"
        )

    return (
        '<table class="bench-table">'
        "<thead><tr>"
        "<th>Mô hình</th><th>Params</th><th>FID</th><th>LPIPS</th>"
        "</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


@torch.inference_mode()
def run_compare(
    num_images: int,
    seed: int,
    loader: ModelLoader,
) -> Tuple[Image.Image, Image.Image, Image.Image, Image.Image, str, str, str, str, str]:
    """Sinh ảnh song song từ VAE, DCGAN, SmallDDPM (DDIM-100) kèm ảnh thật CelebA Test đối chứng."""
    num_images = 8 if (4 if num_images is None else int(float(num_images))) > 4 else 4
    seed = sanitize_seed(seed)
    nrow = 2 if num_images == 4 else 4

    metrics = loader.get_eval_metrics()

    real_imgs = loader.get_real_celeba_batch(num_images, seed)
    vae = loader.get_vae()
    dcgan = loader.get_dcgan()
    ddpm = loader.get_ddpm(use_ema=True)

    vae_was_training = vae.training
    dcgan_was_training = dcgan.generator.training
    try:
        vae.eval()
        dcgan.generator.eval()

        gen_vae = torch.Generator(device=loader.device).manual_seed(seed)
        vae_imgs, vae_ms = timed_run(
            lambda: vae.decode(torch.randn(num_images, vae.latent_dim, device=loader.device, generator=gen_vae)),
            loader.device,
        )

        gen_gan = torch.Generator(device=loader.device).manual_seed(seed)
        dcgan_imgs, dcgan_ms = timed_run(
            lambda: dcgan.generator(torch.randn(num_images, dcgan.nz, device=loader.device, generator=gen_gan)),
            loader.device,
        )

        ddpm_imgs, ddpm_ms = timed_run(
            lambda: ddpm.sample_with_trajectory(
                num_samples=num_images,
                device=loader.device,
                sampler=DDPM_COMPARE_CONFIG["sampler"],
                sample_steps=DDPM_COMPARE_CONFIG["sample_steps"],
                eta=DDPM_COMPARE_CONFIG["eta"],
                num_frames=2,
                seed=seed,
            )[0],
            loader.device,
        )
    finally:
        vae.train(vae_was_training)
        dcgan.generator.train(dcgan_was_training)

    real_grid = make_grid_pil(real_imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98)
    vae_grid = make_grid_pil(vae_imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98)
    dcgan_grid = make_grid_pil(dcgan_imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98)
    ddpm_grid = make_grid_pil(ddpm_imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98)

    real_sub = '<div class="card-sub">Đối chứng 64×64 · Tập Test</div>'
    vae_sub = _fmt_card_sub_html(metrics.get("vae", {}), vae_ms)
    dcgan_sub = _fmt_card_sub_html(metrics.get("dcgan", {}), dcgan_ms)
    ddpm_sub = _fmt_card_sub_html(metrics.get(DDPM_COMPARE_CONFIG["eval_key"], {}), ddpm_ms)
    table_html = build_benchmark_table_html(loader)

    return (
        real_grid,
        vae_grid,
        dcgan_grid,
        ddpm_grid,
        real_sub,
        vae_sub,
        dcgan_sub,
        ddpm_sub,
        table_html,
    )


def build_compare_tab(loader: ModelLoader, preload: bool = True) -> None:
    """Dựng Tab 1 trong Gradio Blocks."""
    if preload:
        (
            init_real,
            init_vae,
            init_dcgan,
            init_ddpm,
            init_real_sub,
            init_vae_sub,
            init_dcgan_sub,
            init_ddpm_sub,
            init_table,
        ) = run_compare(4, 42, loader)
    else:
        init_real = init_vae = init_dcgan = init_ddpm = None
        init_real_sub = init_vae_sub = init_dcgan_sub = init_ddpm_sub = ""
        init_table = build_benchmark_table_html(loader)

    with gr.Row(equal_height=False, elem_classes=["control-bar"]):
        num_images = gr.Radio(choices=[4, 8], value=4, label="Số ảnh", show_label=True, container=True, scale=2)
        seed = gr.Number(value=42, precision=0, label="Seed", show_label=True, container=True, scale=2)
        rand_seed_btn = gr.Button(
            "Ngẫu nhiên", variant="secondary", scale=1, min_width=108, elem_classes=["secondary-btn"]
        )
        run_btn = gr.Button("Sinh ảnh", variant="primary", scale=2, min_width=108)

    with gr.Row(elem_classes=["comparison-grid"]):
        with gr.Column(min_width=230, elem_classes=["mono-card"]):
            gr.HTML(_card_title_html("Ảnh thật"))
            real_img = gr.Image(
                value=init_real,
                type="pil",
                show_label=False,
                buttons=[],
                container=False,
                interactive=False,
                elem_classes=["clean-img"],
            )
            real_sub = gr.HTML(value=init_real_sub)

        with gr.Column(min_width=230, elem_classes=["mono-card"]):
            gr.HTML(_card_title_html("VAE"))
            vae_img = gr.Image(
                value=init_vae,
                type="pil",
                show_label=False,
                buttons=[],
                container=False,
                interactive=False,
                elem_classes=["clean-img"],
            )
            vae_sub = gr.HTML(value=init_vae_sub)

        with gr.Column(min_width=230, elem_classes=["mono-card"]):
            gr.HTML(_card_title_html("DCGAN"))
            dcgan_img = gr.Image(
                value=init_dcgan,
                type="pil",
                show_label=False,
                buttons=[],
                container=False,
                interactive=False,
                elem_classes=["clean-img"],
            )
            dcgan_sub = gr.HTML(value=init_dcgan_sub)

        with gr.Column(min_width=230, elem_classes=["mono-card"]):
            gr.HTML(_card_title_html("SmallDDPM"))
            ddpm_img = gr.Image(
                value=init_ddpm,
                type="pil",
                show_label=False,
                buttons=[],
                container=False,
                interactive=False,
                elem_classes=["clean-img"],
            )
            ddpm_sub = gr.HTML(value=init_ddpm_sub)

    with gr.Accordion("Bảng số liệu chuẩn (2,000 mẫu)", open=False):
        table_html = gr.HTML(value=init_table)

    rand_seed_btn.click(
        fn=lambda: random.randint(1, 99999),
        outputs=[seed],
        queue=False,
    )

    run_btn.click(
        fn=lambda n, s: run_compare(n, s, loader),
        inputs=[num_images, seed],
        outputs=[
            real_img,
            vae_img,
            dcgan_img,
            ddpm_img,
            real_sub,
            vae_sub,
            dcgan_sub,
            ddpm_sub,
            table_html,
        ],
        concurrency_id="gpu_queue",
        concurrency_limit=1,
    )
