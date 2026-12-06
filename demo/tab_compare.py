"""
demo/tab_compare.py - Tab 1: So sánh trực tiếp 3 mô hình VAE vs DCGAN vs DDPM.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import ModelLoader, make_grid_pil, timed_run

DDPM_COMPARE_PRESETS: Dict[str, Dict[str, Any]] = {
    "DDIM-50 (η=1.0, EMA)": {
        "sampler": "ddim",
        "sample_steps": 50,
        "eta": 1.0,
        "eval_key": "ddpm_ddim50_eta1",
    },
    "DDIM-100 (η=1.0, EMA)": {
        "sampler": "ddim",
        "sample_steps": 100,
        "eta": 1.0,
        "eval_key": "ddpm_ddim100_eta1",
    },
    "DDPM-500 (EMA)": {
        "sampler": "ddpm",
        "sample_steps": None,
        "eta": 0.0,
        "eval_key": "ddpm",
    },
}


def _fmt_column_metrics(
    title: str,
    live_total_ms: float,
    num_images: int,
    eval_data: Dict[str, Any],
    total_params: int,
    gen_params: int,
    extra_note: str = "",
) -> str:
    live_ms_per_img = live_total_ms / max(num_images, 1)
    fid = eval_data.get("FID")
    bench_ms = (eval_data.get("speed") or {}).get("ms_per_image")
    lpips = (eval_data.get("diversity") or {}).get("pairwise_lpips")

    fid_str = f"{fid:.3f}" if isinstance(fid, (int, float)) else "N/A"
    bench_str = f"{bench_ms:.3f} ms/img" if isinstance(bench_ms, (int, float)) else "N/A"
    lpips_str = f"{lpips:.4f}" if isinstance(lpips, (int, float)) else "N/A"

    lines = [
        f"### {title}",
        f"- **Live runtime ({num_images} ảnh):** `{live_total_ms:.1f} ms` (`{live_ms_per_img:.2f} ms/img`)",
        f"- **FID chuẩn (2,000 mẫu):** `{fid_str}`",
        f"- **Pairwise LPIPS:** `{lpips_str}`",
        f"- **Tốc độ chuẩn (batch=128):** `{bench_str}`",
        f"- **Tham số:** `{total_params:,}` (Decoder/Gen/UNet: `{gen_params:,}`)",
    ]
    if extra_note:
        lines.append(f"- {extra_note}")
    return "\n".join(lines)


def build_benchmark_table_md(loader: ModelLoader) -> str:
    """Tạo bảng tổng hợp số liệu chuẩn đọc trực tiếp từ outputs/eval_*_celeba.json."""
    metrics = loader.get_eval_metrics()
    params = loader.get_param_counts()

    rows = [
        ("VAE (Epoch 40, z=128)", "vae", params["vae"]["total"]),
        ("DCGAN (Epoch 25, nz=100)", "dcgan", params["dcgan"]["total"]),
        ("DDPM-500 (EMA)", "ddpm", params["ddpm"]["total"]),
        ("DDIM-100 (η=1.0, EMA)", "ddpm_ddim100_eta1", params["ddpm"]["total"]),
        ("DDIM-50 (η=1.0, EMA)", "ddpm_ddim50_eta1", params["ddpm"]["total"]),
        ("DDIM-50 (η=0.0, EMA)", "ddpm_ddim50", params["ddpm"]["total"]),
        ("DDIM-50 (η=0.0, No-EMA)", "ddpm_ddim50_noema", params["ddpm"]["total"]),
    ]

    lines = [
        "#### Bảng số liệu chuẩn toàn dự án (2,000 mẫu CelebA Test, `batch_size=128`, RTX 5060 Ti)",
        "",
        "| Mô hình / Cấu hình | FID ↓ | Tốc độ chuẩn (ms/img) ↓ | Pairwise LPIPS ↑ | Params |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for label, key, p_count in rows:
        d = metrics.get(key)
        if not d:
            continue
        fid = d.get("FID", float("nan"))
        spd = (d.get("speed") or {}).get("ms_per_image", float("nan"))
        lp = (d.get("diversity") or {}).get("pairwise_lpips", float("nan"))
        lines.append(f"| {label} | `{fid:.3f}` | `{spd:.3f}` | `{lp:.4f}` | `{p_count:,}` |")
    return "\n".join(lines)


@torch.inference_mode()
def run_compare(
    num_images: int,
    seed: int,
    ddpm_preset: str,
    loader: ModelLoader,
) -> Tuple[Image.Image, Image.Image, Image.Image, str, str, str, str]:
    """Sinh ảnh song song trên cùng GPU từ VAE, DCGAN và DDPM (dùng Generator cục bộ, an toàn đa người dùng)."""
    num_images = 8 if int(num_images) > 4 else 4
    seed = int(seed)

    preset = DDPM_COMPARE_PRESETS.get(ddpm_preset, DDPM_COMPARE_PRESETS["DDIM-50 (η=1.0, EMA)"])
    ddpm_num = min(num_images, 4) if preset["sampler"] == "ddpm" else num_images

    metrics = loader.get_eval_metrics()
    params = loader.get_param_counts()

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
                num_samples=ddpm_num,
                device=loader.device,
                sampler=preset["sampler"],
                sample_steps=preset["sample_steps"],
                eta=preset["eta"],
                num_frames=2,
                seed=seed,
            )[0],
            loader.device,
        )
    finally:
        vae.train(vae_was_training)
        dcgan.generator.train(dcgan_was_training)

    nrow_fast = 2 if num_images == 4 else 4
    nrow_ddpm = 2 if ddpm_num == 4 else 4

    vae_grid = make_grid_pil(vae_imgs, nrow=nrow_fast, padding=2, scale_factor=2)
    dcgan_grid = make_grid_pil(dcgan_imgs, nrow=nrow_fast, padding=2, scale_factor=2)
    ddpm_grid = make_grid_pil(ddpm_imgs, nrow=nrow_ddpm, padding=2, scale_factor=2)

    vae_md = _fmt_column_metrics(
        "VAE (Khánh)",
        vae_ms,
        num_images,
        metrics.get("vae", {}),
        params["vae"]["total"],
        params["vae"]["generator"],
        extra_note="Điểm mạnh: rất nhanh, tái tạo mượt; hạn chế: ảnh hơi mờ.",
    )
    dcgan_md = _fmt_column_metrics(
        "DCGAN (Khoa)",
        dcgan_ms,
        num_images,
        metrics.get("dcgan", {}),
        params["dcgan"]["total"],
        params["dcgan"]["generator"],
        extra_note="Điểm mạnh: sinh 1-pass siêu nhanh, chi tiết sắc nét.",
    )
    ddpm_note = "Điểm mạnh: FID & đa dạng tốt nhất; đánh đổi bằng tốc độ lặp."
    if preset["sampler"] == "ddpm" and num_images > 4:
        ddpm_note += " *(DDPM-500 tự giới hạn tối đa 4 ảnh để giữ mượt cho lớp).* "
    ddpm_md = _fmt_column_metrics(
        f"SmallDDPM ({ddpm_preset})",
        ddpm_ms,
        ddpm_num,
        metrics.get(preset["eval_key"], {}),
        params["ddpm"]["total"],
        params["ddpm"]["generator"],
        extra_note=ddpm_note,
    )
    table_md = build_benchmark_table_md(loader)

    return vae_grid, dcgan_grid, ddpm_grid, vae_md, dcgan_md, ddpm_md, table_md


def build_compare_tab(loader: ModelLoader) -> None:
    """Dựng Tab 1 trong Gradio Blocks."""
    gr.Markdown(
        "## So sánh trực tiếp 3 họ mô hình sinh ảnh trên CelebA (64×64)\n"
        "Thể hiện rõ **Generative Learning Trilemma** (Chất lượng FID — Tốc độ — Độ đa dạng LPIPS) "
        f"trên thiết bị `{loader.device_name}`."
    )

    with gr.Row():
        num_images = gr.Radio(
            choices=[4, 8],
            value=4,
            label="Số ảnh sinh mỗi mô hình (tối đa 8; DDPM-500 tự giới hạn 4)",
        )
        seed = gr.Number(value=42, precision=0, label="Seed cố định")
        ddpm_preset = gr.Dropdown(
            choices=list(DDPM_COMPARE_PRESETS.keys()),
            value="DDIM-50 (η=1.0, EMA)",
            label="Cấu hình DDPM",
        )
        run_btn = gr.Button("Sinh & So sánh 3 mô hình", variant="primary")

    with gr.Row():
        with gr.Column(min_width=240):
            vae_img = gr.Image(label="VAE (Khánh)", type="pil", height=None)
            vae_md = gr.Markdown()
        with gr.Column(min_width=240):
            dcgan_img = gr.Image(label="DCGAN (Khoa)", type="pil", height=None)
            dcgan_md = gr.Markdown()
        with gr.Column(min_width=240):
            ddpm_img = gr.Image(label="SmallDDPM (Dương)", type="pil", height=None)
            ddpm_md = gr.Markdown()

    table_md = gr.Markdown(value=build_benchmark_table_md(loader))

    run_btn.click(
        fn=lambda n, s, p: run_compare(n, s, p, loader),
        inputs=[num_images, seed, ddpm_preset],
        outputs=[vae_img, dcgan_img, ddpm_img, vae_md, dcgan_md, ddpm_md, table_md],
    )
