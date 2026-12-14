"""
demo/tab_vae.py - Tab 3: Sinh ảnh, tái tạo ảnh mẫu và nội suy không gian tiềm ẩn cho VAE.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import ModelLoader, make_grid_pil, sanitize_seed, tensor_to_pil, timed_run
from models.vae.attribute_editor import WEIGHTS, edit, load_directions


def _is_blank_or_invalid_seed(seed: Any) -> bool:
    """Kiểm tra seed có bị bỏ trống hoặc không thể chuyển sang số nguyên."""
    if seed is None:
        return True
    if isinstance(seed, str) and not seed.strip():
        return True
    try:
        float(seed)
        return False
    except (TypeError, ValueError, OverflowError):
        return True


@torch.inference_mode()
def run_vae_basic(
    num_images: int,
    seed: Any,
    loader: ModelLoader,
) -> Tuple[Image.Image, str]:
    """Sinh mẫu cơ bản từ checkpoint VAE đã chốt bằng Generator cục bộ."""
    num_images = max(1, min(4 if num_images is None else int(float(num_images)), 8))
    if _is_blank_or_invalid_seed(seed):
        gr.Warning("Ô Seed đang trống hoặc không hợp lệ — đang dùng seed mặc định 42.")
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


@torch.inference_mode()
def run_vae_reconstruct(
    sample_index: int,
    loader: ModelLoader,
) -> List[Tuple[Image.Image, str]]:
    """Tái tạo một ảnh mẫu CelebA Test qua Encoder -> Decoder và ghép cạnh ảnh gốc."""
    samples = loader.get_celeba_test_samples()
    if not samples:
        raise gr.Error("Không có ảnh mẫu CelebA Test để tái tạo.")
    idx = max(0, min(int(sample_index), len(samples) - 1))
    sample = samples[idx]
    x = sample["tensor"].unsqueeze(0).to(loader.device)
    recon = loader.get_vae().reconstruct(x)
    return [(sample["pil_320"], "Ảnh gốc"), (tensor_to_pil(recon, upscale=320), "Ảnh tái tạo")]


def slerp_latent(z1: torch.Tensor, z2: torch.Tensor, steps: int = 7) -> torch.Tensor:
    """Nội suy cầu SLERP giữa hai vector tiềm ẩn 1D trên vỏ cầu N(0, I)."""
    ts = torch.linspace(0.0, 1.0, steps=steps, device=z1.device).unsqueeze(1)
    n1 = z1.norm().clamp_min(1e-8)
    n2 = z2.norm().clamp_min(1e-8)
    cos_omega = torch.dot(z1 / n1, z2 / n2).clamp(-1.0, 1.0)
    omega = torch.acos(cos_omega)
    sin_omega = torch.sin(omega)
    if sin_omega.abs() < 1e-6:
        return (1.0 - ts) * z1 + ts * z2
    return (torch.sin((1.0 - ts) * omega) * z1 + torch.sin(ts * omega) * z2) / sin_omega


@torch.inference_mode()
def run_latent_walk(seed_a: Any, seed_b: Any, loader: ModelLoader) -> Image.Image:
    """Nội suy cầu (SLERP) 7 bước giữa hai vector tiềm ẩn tạo từ Seed A và Seed B."""
    if _is_blank_or_invalid_seed(seed_a) or _is_blank_or_invalid_seed(seed_b):
        gr.Warning("Seed A hoặc Seed B đang trống/không hợp lệ — đang dùng mặc định (42 / 123).")
    seed_a_int = sanitize_seed(seed_a, 42)
    seed_b_int = sanitize_seed(seed_b, 123)
    if seed_a_int == seed_b_int:
        gr.Warning("Seed A và Seed B đang giống nhau nên dải 7 ảnh sẽ giống nhau.")

    vae = loader.get_vae()
    was_training = vae.training
    try:
        vae.eval()
        endpoints = []
        for s_int in (seed_a_int, seed_b_int):
            gen = torch.Generator(device=loader.device).manual_seed(s_int)
            endpoints.append(torch.randn(1, vae.latent_dim, generator=gen, device=loader.device))
        latents = slerp_latent(endpoints[0].squeeze(0), endpoints[1].squeeze(0), steps=7)
        imgs = vae.decode(latents)
    finally:
        vae.train(was_training)
    return make_grid_pil(imgs, nrow=7, padding=3, scale_factor=3, pad_value=0.98)


def build_vae_tab(loader: ModelLoader) -> None:
    """Dựng Tab VAE gồm sinh mẫu cơ bản, tái tạo ảnh và nội suy 7 ảnh."""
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

    samples = loader.get_celeba_test_samples()
    directions = load_directions() if WEIGHTS.exists() and samples else None

    def compare(index, smile, glasses, blond):
        idx = max(0, min(0 if index is None else int(index), len(samples) - 1))
        if directions is None:
            return run_vae_reconstruct(idx, loader)
        sample = samples[idx]
        s_val = 0.0 if smile is None else float(smile)
        g_val = 0.0 if glasses is None else float(glasses)
        b_val = 0.0 if blond is None else float(blond)
        recon, edited = edit(loader.get_vae(), sample["tensor"].to(loader.device),
                             directions, [[0, 0, 0], [s_val, g_val, b_val]])
        return [(sample["pil_320"], "Ảnh gốc"), (tensor_to_pil(recon, 320), "Tái tạo"),
                (tensor_to_pil(edited, 320), "Đã chỉnh sửa")]

    try:
        init_comparison = compare(0, 0, 0, 0) if samples else None
    except FileNotFoundError:
        init_comparison = None

    with gr.Column(elem_classes=["mono-card"]):
        gr.HTML('<div class="card-title">Tái tạo và chỉnh sửa khuôn mặt</div>' if directions is not None else '<div class="card-title">Tái tạo ảnh</div>')
        gr.HTML('<div class="card-sub">Chọn một khuôn mặt mẫu bên dưới để so sánh ảnh gốc với ảnh tái tạo.</div>')
        portraits = gr.Gallery(
            value=[(s["pil_256"], s["label"]) for s in samples],
            columns=8,
            height="auto",
            allow_preview=False,
            object_fit="cover",
            show_label=False,
            buttons=[],
            container=False,
            interactive=False,
            type="pil",
            elem_classes=["sample-strip"],
        )
        selected = gr.State(0)
        sliders = []
        if directions is not None:
            with gr.Row():
                sliders = [gr.Slider(-2, 2, value=0, step=0.1, label=name)
                           for name in ("Nụ cười", "Kính mắt", "Tóc vàng")]
            reset = gr.Button("Đặt lại thuộc tính")
            gr.Markdown("Thả thanh trượt để cập nhật. Mốc 0 là ảnh tái tạo. Các thuộc tính có thể thay đổi cùng nhau.")
        elif samples:
            gr.Markdown("Chạy `python scripts/vae_attributes.py` rồi mở lại demo để bật chỉnh sửa.")
        comparison = gr.Gallery(
            value=init_comparison,
            columns=3 if directions is not None else 2,
            height="auto",
            object_fit="cover",
            allow_preview=False,
            show_label=False,
            buttons=[],
            container=False,
            interactive=False,
            type="pil",
            elem_classes=["result-gallery"],
        )
        gr.HTML(
            '<div class="card-sub">'
            "Ảnh tái tạo có thể mờ nhẹ do VAE tối ưu sai số tái tạo trung bình và nén thông tin qua nút cổ chai tiềm ẩn nên làm trơn các chi tiết nhỏ."
            "</div>"
        )

    def reconstruct_selected(evt: gr.SelectData, *values):
        if evt is None or not isinstance(evt.index, int) or not (0 <= evt.index < len(samples)):
            gr.Warning("Hãy chọn một khuôn mặt trong dải ảnh mẫu.")
            return gr.skip(), gr.skip()
        return evt.index, compare(evt.index, *(values or (0, 0, 0)))

    portraits.select(
        fn=reconstruct_selected,
        inputs=sliders,
        outputs=[selected, comparison],
        concurrency_id="gpu_queue",
        concurrency_limit=1,
        trigger_mode="always_last",
    )

    if sliders:
        for slider in sliders:
            slider.release(compare, [selected, *sliders], comparison,
                           concurrency_id="gpu_queue", concurrency_limit=1, trigger_mode="always_last")
        reset.click(lambda i: (0, 0, 0, compare(i, 0, 0, 0)), selected, [*sliders, comparison],
                    concurrency_id="gpu_queue", concurrency_limit=1)

    with gr.Column(elem_classes=["mono-card"]):
        gr.HTML('<div class="card-title">Nội suy giữa hai khuôn mặt</div>')
        with gr.Row(equal_height=False, elem_classes=["control-bar"]):
            seed_a = gr.Number(value=42, precision=0, label="Seed A", show_label=True, container=True, scale=2)
            seed_b = gr.Number(value=123, precision=0, label="Seed B", show_label=True, container=True, scale=2)
            walk_btn = gr.Button("Tạo dải 7 ảnh", variant="primary", scale=2, min_width=120)
        walk_grid = gr.Image(
            type="pil",
            show_label=False,
            buttons=[],
            container=False,
            interactive=False,
            elem_classes=["clean-img"],
        )
        gr.HTML('<div class="card-sub">Nội suy cầu SLERP từ trái sang phải (α = 0 → 1), giữ ổn định chuẩn vector ‖z‖ khi chuyển từ Seed A sang Seed B.</div>')

    walk_btn.click(
        fn=lambda a, b: run_latent_walk(a, b, loader),
        inputs=[seed_a, seed_b],
        outputs=walk_grid,
        concurrency_id="gpu_queue",
        concurrency_limit=1,
    )
