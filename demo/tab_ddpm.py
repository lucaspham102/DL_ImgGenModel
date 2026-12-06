"""
demo/tab_ddpm.py - Tab 2 (Hoàn thiện 100%, an toàn đa người dùng & thân thiện điện thoại):
  - Sub-tab 2A: Live Denoising Studio (DDPM-500 / DDIM, eta, EMA vs No-EMA, Trajectory Strip 8 bước)
  - Sub-tab 2B: RePaint Face Inpainting (Zero-Training Bonus trên ảnh CelebA Test 1-chạm hoặc ảnh upload)
"""

from __future__ import annotations

from typing import Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
import torch

from demo.model_loader import (
    ModelLoader,
    make_grid_pil,
    preprocess_uploaded_image,
    tensor_to_pil,
    timed_run,
)

# Tọa độ tỷ lệ (x1, y1, x2, y2) khớp vùng mặt CelebA CenterCrop(148)->64x64
MASK_PRESETS = {
    "Che vùng mắt (Eyes)": (0.18, 0.34, 0.82, 0.54),
    "Che miệng & cằm (Mouth)": (0.24, 0.64, 0.76, 0.88),
    "Khối vuông giữa mặt (Center Block)": (0.25, 0.25, 0.75, 0.75),
    "Nửa mặt phải (Right Half)": (0.50, 0.00, 1.00, 1.00),
    "Nửa mặt dưới (Lower Half)": (0.00, 0.50, 1.00, 1.00),
}


def build_rect_mask(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    size: int = 64,
) -> torch.Tensor:
    """
    Tạo mask nhị phân (1, 1, size, size) theo quy ước:
        1.0 = vùng GIỮ LẠI (known)
        0.0 = vùng BỊ CHE cần vẽ bù (hole)
    """
    xa, xb = sorted((max(0.0, min(1.0, float(x1))), max(0.0, min(1.0, float(x2)))))
    ya, yb = sorted((max(0.0, min(1.0, float(y1))), max(0.0, min(1.0, float(y2)))))

    px1 = int(round(xa * size))
    px2 = int(round(xb * size))
    py1 = int(round(ya * size))
    py2 = int(round(yb * size))

    if px2 <= px1:
        px2 = min(size, px1 + 2)
    if py2 <= py1:
        py2 = min(size, py1 + 2)

    mask = torch.ones((1, 1, size, size), dtype=torch.float32)
    mask[:, :, py1:py2, px1:px2] = 0.0
    return mask


def make_masked_preview_pil(
    x_known: torch.Tensor,
    mask: torch.Tensor,
    upscale: int = 256,
) -> Image.Image:
    """Tạo ảnh xem trước vùng bị che (ô caro xám nhạt ở vùng mask==0) hoàn toàn trong RAM."""
    x = x_known[0] if x_known.dim() == 4 else x_known
    m = mask[0, 0] if mask.dim() == 4 else mask[0]

    base = tensor_to_pil(x, upscale=None)
    arr = np.asarray(base, dtype=np.uint8).copy()

    h, w = arr.shape[:2]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    checker = (((yy // 4) + (xx // 4)) % 2) == 0
    hole = (m.detach().cpu().numpy() < 0.5)

    fill = np.where(checker[:, :, None], 185, 130).astype(np.uint8)
    arr[hole] = fill[hole]

    pil = Image.fromarray(arr, mode="RGB")
    if upscale > 0:
        pil = pil.resize((upscale, upscale), Image.Resampling.NEAREST)
        ys, xs = np.where(hole)
        if len(xs) > 0:
            scale = upscale / w
            draw = ImageDraw.Draw(pil)
            draw.rectangle(
                [
                    int(xs.min() * scale),
                    int(ys.min() * scale),
                    int((xs.max() + 1) * scale) - 1,
                    int((ys.max() + 1) * scale) - 1,
                ],
                outline=(255, 120, 40),
                width=2,
            )
    return pil


def _resolve_source_tensor(
    source_mode: str,
    sample_label: str,
    uploaded_img: Optional[Image.Image],
    loader: ModelLoader,
) -> Tuple[torch.Tensor, str]:
    if source_mode == "Upload ảnh của bạn":
        if uploaded_img is None:
            raise gr.Error("Vui lòng tải ảnh chân dung lên hoặc chuyển sang 'Ảnh mẫu CelebA Test'.")
        return preprocess_uploaded_image(uploaded_img, image_size=64), "Ảnh Upload (Center-Square-Crop 64×64)"

    samples = loader.get_celeba_test_samples()
    for s in samples:
        if s["label"] == sample_label:
            return s["tensor"].unsqueeze(0), s["label"]
    first = samples[0]
    return first["tensor"].unsqueeze(0), first["label"]


@torch.inference_mode()
def run_ddpm_studio(
    sampler: str,
    sample_steps: int,
    eta: float,
    use_ema: bool,
    seed: int,
    num_images: int,
    loader: ModelLoader,
) -> Tuple[Image.Image, Image.Image, str]:
    """Chạy Live Denoising Studio (tối đa 4 ảnh) và trả về lưới ảnh + dải quá trình khử nhiễu 8 bước."""
    sampler_key = "ddpm" if sampler.upper().startswith("DDPM") else "ddim"
    num_images = max(1, min(int(num_images), 4))
    nrow = 1 if num_images == 1 else 2
    steps_clamped = max(10, min(int(sample_steps), 100))
    eta_clamped = max(0.0, min(float(eta), 1.0))

    steps_arg = None if sampler_key == "ddpm" else steps_clamped
    eta_arg = 0.0 if sampler_key == "ddpm" else eta_clamped

    model = loader.get_ddpm(use_ema=bool(use_ema))

    (imgs, frames), elapsed_ms = timed_run(
        lambda: model.sample_with_trajectory(
            num_samples=num_images,
            device=loader.device,
            sampler=sampler_key,
            sample_steps=steps_arg,
            eta=eta_arg,
            num_frames=8,
            seed=int(seed),
        ),
        loader.device,
    )

    grid_pil = make_grid_pil(imgs, nrow=nrow, padding=2, scale_factor=2)
    traj_pil = make_grid_pil(frames[:, 0], nrow=8, padding=2, scale_factor=2)

    ema_note = (
        "**EMA = BẬT** (`ema_decay=0.999` — màu da chuẩn, FID DDIM-50 η=0: `40.959`)"
        if use_ema
        else "**EMA = TẮT (Raw weights)** — minh họa hiện tượng lệch màu/nhiễu (FID DDIM-50 η=0: `50.975`, kém hơn +10.02)"
    )
    cfg_desc = (
        "`DDPM-500` (500 bước đầy đủ)"
        if sampler_key == "ddpm"
        else f"`DDIM-{steps_arg}` (`η={eta_arg:.2f}`)"
    )
    status_md = (
        f"- **Cấu hình:** {cfg_desc} | {ema_note}\n"
        f"- **Thời gian chạy thực tế ({loader.device_name}):** `{elapsed_ms:.1f} ms` "
        f"(`{elapsed_ms / num_images:.2f} ms/ảnh` cho {num_images} ảnh, seed=`{int(seed)}`)"
    )
    return grid_pil, traj_pil, status_md


def apply_mask_preset(preset_name: str) -> Tuple[float, float, float, float]:
    """Cập nhật 4 thanh trượt tọa độ mask theo preset chọn nhanh."""
    return MASK_PRESETS.get(preset_name, MASK_PRESETS["Che vùng mắt (Eyes)"])


@torch.inference_mode()
def update_source_and_mask_preview(
    source_mode: str,
    sample_label: str,
    uploaded_img: Optional[Image.Image],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    loader: ModelLoader,
) -> Tuple[Image.Image, Image.Image]:
    """Cập nhật ảnh gốc 64x64 (phóng to crisp 256x256) và ảnh bị che khi người dùng thao tác."""
    if source_mode == "Upload ảnh của bạn" and uploaded_img is None:
        samples = loader.get_celeba_test_samples()
        x_known = samples[0]["tensor"].unsqueeze(0)
    else:
        x_known, _ = _resolve_source_tensor(source_mode, sample_label, uploaded_img, loader)
    mask = build_rect_mask(x1, y1, x2, y2, size=64)
    return tensor_to_pil(x_known[0], upscale=256), make_masked_preview_pil(x_known, mask, upscale=256)


def _select_gallery_sample(
    evt: gr.SelectData,
    loader: ModelLoader,
) -> Tuple[str, str]:
    """Chọn nhanh 1 trong 8 ảnh mẫu CelebA Test bằng 1 chạm trên Gallery."""
    samples = loader.get_celeba_test_samples()
    idx = int(evt.index) if evt is not None and evt.index is not None else 0
    idx = max(0, min(idx, len(samples) - 1))
    return "Ảnh mẫu CelebA Test", samples[idx]["label"]


@torch.inference_mode()
def run_ddpm_inpaint(
    source_mode: str,
    sample_label: str,
    uploaded_img: Optional[Image.Image],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    sample_steps: int,
    eta: float,
    resample_steps: int,
    seed: int,
    num_variants: int,
    loader: ModelLoader,
) -> Tuple[Image.Image, Image.Image, Image.Image, str]:
    """Chạy RePaint Inpainting (an toàn đa người dùng: U trong 1..3, tối đa 4 phương án)."""
    x_known, src_desc = _resolve_source_tensor(source_mode, sample_label, uploaded_img, loader)
    mask = build_rect_mask(x1, y1, x2, y2, size=64)

    steps_clamped = max(20, min(int(sample_steps), 100))
    eta_clamped = max(0.0, min(float(eta), 1.0))
    resample_clamped = max(1, min(int(resample_steps), 3))
    variants_clamped = 4 if int(num_variants) >= 4 else 1

    x_batch = x_known.repeat(variants_clamped, 1, 1, 1)
    mask_batch = mask.repeat(variants_clamped, 1, 1, 1)

    model = loader.get_ddpm(use_ema=True)
    out, elapsed_ms = timed_run(
        lambda: model.inpaint(
            x_batch,
            mask_batch,
            sampler="ddim",
            sample_steps=steps_clamped,
            eta=eta_clamped,
            resample_steps=resample_clamped,
            seed=int(seed),
        ),
        loader.device,
    )

    orig_pil = tensor_to_pil(x_known[0], upscale=256)
    masked_pil = make_masked_preview_pil(x_known, mask, upscale=256)
    if variants_clamped == 1:
        inpaint_pil = tensor_to_pil(out[0], upscale=256)
    else:
        inpaint_pil = make_grid_pil(out, nrow=2, padding=2, scale_factor=2)

    hole_pct = (1.0 - mask.mean().item()) * 100.0
    info_md = (
        f"- **Nguồn ảnh:** {src_desc}\n"
        f"- **Vùng che:** `{hole_pct:.1f}%` diện tích | **Cấu hình:** `DDIM-{steps_clamped}`, `η={eta_clamped:.2f}`, "
        f"`RePaint U={resample_clamped}`, `variants={variants_clamped}`, `seed={int(seed)}`\n"
        f"- **Thời gian chạy ({loader.device_name}):** `{elapsed_ms:.1f} ms` (`{elapsed_ms / 1000.0:.2f} s`)"
    )
    return orig_pil, masked_pil, inpaint_pil, info_md


def build_ddpm_tab(loader: ModelLoader) -> None:
    """Dựng Tab 2 (DDPM Studio & Bonus RePaint Inpainting) trong Gradio Blocks."""
    gr.Markdown(
        "## SmallDDPM Studio & Bonus RePaint Inpainting (Dương)\n"
        "Khám phá quá trình khử nhiễu từng bước của DDPM/DDIM và khả năng **vẽ bù khuôn mặt không cần huấn luyện lại (Zero-Training RePaint)**."
    )

    with gr.Tabs():
        # ------------------------------------------------------------------
        # Sub-tab 2A: Live Denoising Studio
        # ------------------------------------------------------------------
        with gr.Tab("Live Denoising Studio"):
            with gr.Row():
                sampler = gr.Radio(
                    choices=["DDIM", "DDPM-500"],
                    value="DDIM",
                    label="Sampler",
                )
                sample_steps = gr.Slider(
                    minimum=10,
                    maximum=100,
                    step=5,
                    value=50,
                    label="Số bước DDIM (sample_steps)",
                )
                eta = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.1,
                    value=1.0,
                    label="Tham số ngẫu nhiên η (DDIM)",
                )
                use_ema = gr.Checkbox(
                    value=True,
                    label="Dùng trọng số EMA (tắt để thấy lỗi ngả màu)",
                )

            with gr.Row():
                num_images = gr.Radio(choices=[1, 2, 4], value=4, label="Số ảnh sinh (tối đa 4)")
                seed = gr.Number(value=42, precision=0, label="Seed")
                studio_btn = gr.Button("Sinh ảnh & Xem Trajectory 8 bước", variant="primary")

            studio_status = gr.Markdown()
            with gr.Row():
                with gr.Column(min_width=260):
                    studio_grid = gr.Image(label="Lưới ảnh sinh (64×64, phóng to crisp)", type="pil", height=None)
                with gr.Column(min_width=260):
                    studio_traj = gr.Image(
                        label="Quá trình khử nhiễu 8 bước cho ảnh đầu tiên (x_T -> ... -> x_0)",
                        type="pil",
                        height=None,
                    )

            studio_btn.click(
                fn=lambda sp, st, et, em, sd, ni: run_ddpm_studio(sp, st, et, em, sd, ni, loader),
                inputs=[sampler, sample_steps, eta, use_ema, seed, num_images],
                outputs=[studio_grid, studio_traj, studio_status],
            )

        # ------------------------------------------------------------------
        # Sub-tab 2B: RePaint Face Inpainting (Zero-Training Bonus)
        # ------------------------------------------------------------------
        with gr.Tab("RePaint Face Inpainting (Bonus)"):
            samples = loader.get_celeba_test_samples()
            sample_choices = [s["label"] for s in samples]
            default_sample = sample_choices[0]
            default_x = samples[0]["tensor"].unsqueeze(0)
            init_x1, init_y1, init_x2, init_y2 = MASK_PRESETS["Che vùng mắt (Eyes)"]
            default_mask = build_rect_mask(init_x1, init_y1, init_x2, init_y2, size=64)

            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    source_mode = gr.Radio(
                        choices=["Ảnh mẫu CelebA Test", "Upload ảnh của bạn"],
                        value="Ảnh mẫu CelebA Test",
                        label="Nguồn ảnh đầu vào",
                    )
                    sample_gallery = gr.Gallery(
                        value=[(s["pil_256"], s["id"]) for s in samples],
                        label="Chạm để chọn nhanh 1 trong 8 ảnh CelebA Test",
                        columns=4,
                        rows=2,
                        height="auto",
                        allow_preview=False,
                        object_fit="contain",
                        interactive=False,
                        type="pil",
                    )
                    sample_dropdown = gr.Dropdown(
                        choices=sample_choices,
                        value=default_sample,
                        label="Hoặc chọn theo tên file (CelebA Test partition 2)",
                    )
                    upload_img = gr.Image(
                        label="Hoặc Upload ảnh chân dung (tự center-square-crop -> 64×64; nên dùng ảnh cận mặt chính diện)",
                        type="pil",
                        height=180,
                    )

                with gr.Column(scale=1, min_width=260):
                    preset_radio = gr.Radio(
                        choices=list(MASK_PRESETS.keys()),
                        value="Che vùng mắt (Eyes)",
                        label="Preset vùng che nhanh (1-click)",
                    )
                    with gr.Accordion("Tọa độ khối che tùy chỉnh (0.0 -> 1.0)", open=False):
                        with gr.Row():
                            x1_slider = gr.Slider(0.0, 1.0, value=init_x1, step=0.02, label="x1 (trái)")
                            y1_slider = gr.Slider(0.0, 1.0, value=init_y1, step=0.02, label="y1 (trên)")
                        with gr.Row():
                            x2_slider = gr.Slider(0.0, 1.0, value=init_x2, step=0.02, label="x2 (phải)")
                            y2_slider = gr.Slider(0.0, 1.0, value=init_y2, step=0.02, label="y2 (dưới)")

                    with gr.Row():
                        inpaint_steps = gr.Slider(20, 100, value=50, step=10, label="DDIM steps")
                        inpaint_eta = gr.Slider(0.0, 1.0, value=1.0, step=0.1, label="η (khuyến nghị 1.0)")
                        resample_steps = gr.Slider(1, 3, value=3, step=1, label="RePaint U (1..3)")
                    with gr.Row():
                        inpaint_seed = gr.Number(value=42, precision=0, label="Seed")
                        num_variants = gr.Radio(
                            choices=[1, 4],
                            value=1,
                            label="Số phương án vẽ bù (1 hoặc 4)",
                        )
                    inpaint_btn = gr.Button("Chạy RePaint Inpainting", variant="primary")

            inpaint_info = gr.Markdown()
            with gr.Row():
                with gr.Column(min_width=200):
                    orig_view = gr.Image(
                        value=tensor_to_pil(default_x[0], upscale=256),
                        label="Ảnh gốc (64×64 phóng to 256×256)",
                        type="pil",
                        height=None,
                    )
                with gr.Column(min_width=200):
                    masked_view = gr.Image(
                        value=make_masked_preview_pil(default_x, default_mask, upscale=256),
                        label="Ảnh đã che vùng Mask (caro = hole)",
                        type="pil",
                        height=None,
                    )
                with gr.Column(min_width=200):
                    inpaint_view = gr.Image(
                        label="Kết quả RePaint Inpainting",
                        type="pil",
                        height=None,
                    )

            preview_inputs = [
                source_mode,
                sample_dropdown,
                upload_img,
                x1_slider,
                y1_slider,
                x2_slider,
                y2_slider,
            ]
            preview_fn = lambda sm, sl, up, a, b, c, d: update_source_and_mask_preview(
                sm, sl, up, a, b, c, d, loader
            )

            def _on_gallery_select(evt: gr.SelectData) -> Tuple[str, str]:
                return _select_gallery_sample(evt, loader)

            sample_gallery.select(
                fn=_on_gallery_select,
                outputs=[source_mode, sample_dropdown],
            ).then(fn=preview_fn, inputs=preview_inputs, outputs=[orig_view, masked_view])

            preset_radio.change(
                fn=apply_mask_preset,
                inputs=[preset_radio],
                outputs=[x1_slider, y1_slider, x2_slider, y2_slider],
            ).then(fn=preview_fn, inputs=preview_inputs, outputs=[orig_view, masked_view])

            for comp in [source_mode, sample_dropdown, upload_img, x1_slider, y1_slider, x2_slider, y2_slider]:
                comp.change(fn=preview_fn, inputs=preview_inputs, outputs=[orig_view, masked_view])

            inpaint_btn.click(
                fn=lambda sm, sl, up, a, b, c, d, st, et, u, sd, nv: run_ddpm_inpaint(
                    sm, sl, up, a, b, c, d, st, et, u, sd, nv, loader
                ),
                inputs=[
                    source_mode,
                    sample_dropdown,
                    upload_img,
                    x1_slider,
                    y1_slider,
                    x2_slider,
                    y2_slider,
                    inpaint_steps,
                    inpaint_eta,
                    resample_steps,
                    inpaint_seed,
                    num_variants,
                ],
                outputs=[orig_view, masked_view, inpaint_view, inpaint_info],
            )
