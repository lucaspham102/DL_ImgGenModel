"""
demo/tab_ddpm.py - Tab 2 (Monochrome & Mobile-First, an toàn đa người dùng):
  - Sub-tab 2A (Mặc định): Vẽ bù (RePaint) — chọn ảnh mẫu gọn sát, tô cọ đặc #111827 hoặc
    chọn 1-chạm (kể cả Che hết 100%), đối chiếu Ảnh gốc ↔ Vẽ bù / Đã che ↔ Vẽ bù tức thì qua gr.State.
  - Sub-tab 2B: Quá trình khử nhiễu — trình diễn DDIM vs DDPM-500, η, EMA + Trajectory 8 bước.
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from demo.model_loader import (
    ModelLoader,
    make_grid_pil,
    prepare_portrait_preview,
    preprocess_uploaded_image,
    sanitize_seed,
    tensor_to_pil,
    timed_run,
)

SLIDER_MODE_ORIG = "Ảnh gốc ↔ Vẽ bù"
SLIDER_MODE_MASKED = "Đã che ↔ Vẽ bù"

# Tọa độ tỷ lệ (x1, y1, x2, y2) khớp vùng mặt CelebA CenterCrop(148)->64x64
MASK_PRESETS: Dict[str, Tuple[float, float, float, float]] = {
    "Mắt": (0.18, 0.34, 0.82, 0.54),
    "Miệng": (0.24, 0.64, 0.76, 0.88),
    "Giữa": (0.25, 0.25, 0.75, 0.75),
    "Nửa mặt": (0.50, 0.00, 1.00, 1.00),
    "Che hết": (0.00, 0.00, 1.00, 1.00),
    # Giữ tương thích ngược cho các script figure/test cũ
    "Che vùng mắt (Eyes)": (0.18, 0.34, 0.82, 0.54),
    "Che miệng & cằm (Mouth)": (0.24, 0.64, 0.76, 0.88),
    "Khối vuông giữa mặt (Center Block)": (0.25, 0.25, 0.75, 0.75),
    "Nửa mặt phải (Right Half)": (0.50, 0.00, 1.00, 1.00),
    "Nửa mặt dưới (Lower Half)": (0.00, 0.50, 1.00, 1.00),
}

MASK_BRUSH_RGBA = (17, 24, 39, 255)   # #111827 đặc 100%
MASK_PREVIEW_RGB = (31, 41, 55)       # #1f2937 đặc 100%
_EDITOR_DISPLAY_NONCE = itertools.count(1)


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
    upscale: int = 320,
) -> Image.Image:
    """Tạo ảnh 'Đã che' với vùng mask==0 tô đặc kín 100% (#1f2937) hoàn toàn trong RAM."""
    x = x_known[0] if x_known.dim() == 4 else x_known
    m = mask[0, 0] if mask.dim() == 4 else mask[0]

    target_size = upscale if upscale > 0 else m.shape[-1]
    base = tensor_to_pil(x, upscale=upscale if upscale > 0 else None)
    arr = np.asarray(base, dtype=np.uint8).copy()

    hole_small = (m.detach().cpu().numpy() < 0.5).astype(np.uint8) * 255
    hole_pil = Image.fromarray(hole_small, mode="L")
    if hole_pil.size != (target_size, target_size):
        hole_pil = hole_pil.resize((target_size, target_size), Image.Resampling.NEAREST)
    hole_mask = np.asarray(hole_pil, dtype=np.uint8) > 127

    arr[hole_mask] = MASK_PREVIEW_RGB
    return Image.fromarray(arr, mode="RGB")


def _center_square_box(w: int, h: int) -> Tuple[int, int, int, int]:
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return left, top, left + side, top + side


def _flatten_rgba_to_rgb(img: Image.Image) -> Image.Image:
    """Chuyển ảnh (kể cả RGBA/LA/palette có alpha) sang RGB trên nền trắng #FFFFFF."""
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")
    return img.convert("RGB")


def _extract_bg_from_editor(
    editor_value: Optional[Dict[str, Any] | Image.Image],
    fallback: Image.Image,
) -> Image.Image:
    """Trích ảnh nền từ dữ liệu ImageEditor, fallback an toàn nếu chưa có ảnh."""
    bg = None
    if isinstance(editor_value, dict):
        bg = editor_value.get("background") or editor_value.get("composite")
    elif isinstance(editor_value, Image.Image):
        bg = editor_value
    return bg if bg is not None else fallback


def make_editor_value_with_preset(
    bg_img: Image.Image,
    preset_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Tạo dict hợp lệ cho gr.ImageEditor với vùng che đặc hoàn toàn (#111827, alpha=255)."""
    bg_rgba = _flatten_rgba_to_rgb(bg_img).convert("RGBA")
    if not preset_name or preset_name not in MASK_PRESETS:
        return {"background": bg_rgba, "layers": [], "composite": bg_rgba}

    w, h = bg_rgba.size
    left, top, right, bottom = _center_square_box(w, h)
    side = right - left

    x1, y1, x2, y2 = MASK_PRESETS[preset_name]
    rx1 = left + int(round(x1 * side))
    ry1 = top + int(round(y1 * side))
    rx2 = left + int(round(x2 * side))
    ry2 = top + int(round(y2 * side))

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rectangle(
        [rx1, ry1, max(rx1 + 1, rx2 - 1), max(ry1 + 1, ry2 - 1)],
        fill=MASK_BRUSH_RGBA,
    )
    composite = Image.alpha_composite(bg_rgba, layer)
    return {"background": bg_rgba, "layers": [layer], "composite": composite}


def _apply_display_nonce(img: Image.Image) -> Image.Image:
    """
    Đảo 1 LSB trên 2 pixel góc của bản sao hiển thị để mỗi lần bấm preset / Xóa luôn tạo URL
    mới trong GRADIO_CACHE, tránh lỗi kẹt spinner của ImageEditor khi nhận cùng URL cũ.
    """
    disp = img.copy()
    w, h = disp.size
    if w > 0 and h > 0:
        n = next(_EDITOR_DISPLAY_NONCE) & 63
        r0, g0, b0, a0 = disp.getpixel((0, 0))
        disp.putpixel((0, 0), (r0 ^ (n & 1), g0 ^ ((n >> 1) & 1), b0 ^ ((n >> 2) & 1), a0))
        rw, gw, bw, aw = disp.getpixel((w - 1, h - 1))
        disp.putpixel((w - 1, h - 1), (rw ^ ((n >> 3) & 1), gw ^ ((n >> 4) & 1), bw ^ ((n >> 5) & 1), aw))
    return disp


def make_editor_display_with_preset(
    bg_img: Image.Image,
    preset_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Tạo dict hiển thị cho gr.ImageEditor với layers=[] để tránh lỗi JS add_layer_from_url
    của Gradio 6.33.0. Vùng preset được vẽ tạm lên bản sao hiển thị; ảnh sạch giữ ở clean_bg_state.
    """
    bg_rgba = _flatten_rgba_to_rgb(bg_img).convert("RGBA")
    if not preset_name or preset_name not in MASK_PRESETS:
        disp = _apply_display_nonce(bg_rgba)
        return {"background": disp, "layers": [], "composite": disp}

    disp = bg_rgba.copy()
    w, h = disp.size
    left, top, right, bottom = _center_square_box(w, h)
    side = right - left

    x1, y1, x2, y2 = MASK_PRESETS[preset_name]
    rx1 = left + int(round(x1 * side))
    ry1 = top + int(round(y1 * side))
    rx2 = left + int(round(x2 * side))
    ry2 = top + int(round(y2 * side))

    draw = ImageDraw.Draw(disp)
    draw.rectangle(
        [rx1, ry1, max(rx1 + 1, rx2 - 1), max(ry1 + 1, ry2 - 1)],
        fill=MASK_BRUSH_RGBA,
    )
    disp = _apply_display_nonce(disp)
    return {"background": disp, "layers": [], "composite": disp}


def _apply_preset_to_editor(
    clean_bg: Optional[Image.Image],
    editor_value: Optional[Dict[str, Any] | Image.Image],
    preset_name: Optional[str],
    default_bg: Image.Image,
) -> Tuple[Dict[str, Any], Image.Image, Optional[str], Image.Image]:
    bg = clean_bg if clean_bg is not None else _extract_bg_from_editor(editor_value, default_bg)
    clean_320 = tensor_to_pil(preprocess_uploaded_image(bg, image_size=64), upscale=320)
    active_preset = preset_name if (preset_name and preset_name in MASK_PRESETS) else None
    disp_dict = make_editor_display_with_preset(clean_320, active_preset)
    return disp_dict, clean_320, active_preset, disp_dict["background"]


def _images_match_64(img_a: Optional[Image.Image], img_b: Optional[Image.Image], max_mad: float = 6.0) -> bool:
    """So sánh nhanh 2 ảnh ở kích thước 64×64 để phân biệt echo nội bộ của Gradio WebP với ảnh upload mới."""
    if img_a is None or img_b is None:
        return False
    a_64 = np.asarray(
        _flatten_rgba_to_rgb(img_a).resize((64, 64), Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    b_64 = np.asarray(
        _flatten_rgba_to_rgb(img_b).resize((64, 64), Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    return float(np.abs(a_64 - b_64).mean()) < max_mad


def align_face_for_celeba(img: Image.Image, out_size: int = 320) -> Tuple[Image.Image, bool, str]:
    """
    Căn chỉnh ảnh người dùng tải lên tương đương CelebA (CenterCrop 148 -> 64x64):
    - Xoay đúng chiều EXIF, thu gọn sớm ảnh > 1024px, phẳng hóa alpha trên nền trắng.
    - Phát hiện khuôn mặt bằng OpenCV Haar Cascade (haarcascade_frontalface_default.xml).
    - Nếu phát hiện mặt: crop khung vuông tỷ lệ 1.65× hộp mặt (tâm lệch nhẹ lên trán) -> resize.
    - Nếu không phát hiện được mặt: fallback về CenterCrop vuông và báo trạng thái rõ ràng.
    """
    transposed = ImageOps.exif_transpose(img)
    work = (transposed if transposed is not None else img).copy()
    if max(work.size) > 1024:
        work.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    rgb = _flatten_rgba_to_rgb(work)

    if cv2 is not None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(cascade_path)
        if not detector.empty():
            arr_rgb = np.asarray(rgb, dtype=np.uint8)
            gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                img_w, img_h = rgb.size
                crop_side = max(32, min(min(img_w, img_h), int(round(max(fw, fh) * 1.65))))
                cx = fx + 0.50 * fw
                cy = fy + 0.44 * fh
                left = max(0, min(img_w - crop_side, int(round(cx - crop_side / 2.0))))
                top = max(0, min(img_h - crop_side, int(round(cy - crop_side / 2.0))))
                aligned = rgb.crop((left, top, left + crop_side, top + crop_side)).resize(
                    (out_size, out_size), Image.Resampling.LANCZOS
                )
                return (
                    aligned,
                    True,
                    '<div class="card-sub" style="color:#059669;">'
                    "✓ Đã phát hiện khuôn mặt &amp; căn chỉnh tỷ lệ CelebA (64×64). Hãy tô vùng che hoặc chọn Preset."
                    "</div>",
                )

    fallback = prepare_portrait_preview(rgb, size=out_size, max_input_side=1024)
    return (
        fallback,
        False,
        '<div class="card-sub" style="color:#D97706;">'
        "⚠ Không phát hiện rõ khuôn mặt — đã tự động CenterCrop vuông (64×64). Hãy tô vùng che hoặc chọn Preset."
        "</div>",
    )


def extract_image_and_mask_from_editor(
    editor_value: Optional[Dict[str, Any] | Image.Image],
    image_size: int = 64,
    clean_bg: Optional[Image.Image] = None,
    preset_name: Optional[str] = None,
    allow_empty_mask: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Trích xuất ảnh gốc (1, 3, 64, 64) trong [-1, 1] và mask nhị phân (1, 1, 64, 64)
    từ dữ liệu gr.ImageEditor (1.0 = giữ lại, 0.0 = vùng tô che cần vẽ bù).
    Hợp nhất preset_name (nếu có) với mọi nét cọ tay từ layers của ImageEditor.
    """
    if editor_value is None:
        if allow_empty_mask and clean_bg is not None:
            x_k = preprocess_uploaded_image(clean_bg, image_size=image_size)
            hole_only = np.zeros((image_size, image_size), dtype=bool)
            if preset_name and preset_name in MASK_PRESETS:
                pm = build_rect_mask(*MASK_PRESETS[preset_name], size=image_size)
                hole_only |= (pm[0, 0].numpy() < 0.5)
            m = torch.ones((1, 1, image_size, image_size), dtype=torch.float32)
            if hole_only.any():
                m[0, 0, torch.from_numpy(hole_only)] = 0.0
            return x_k, m
        raise gr.Error("Vui lòng chọn ảnh mẫu hoặc tải ảnh khuôn mặt vào khung vẽ.")

    if isinstance(editor_value, Image.Image):
        if allow_empty_mask:
            orig_source = clean_bg if clean_bg is not None else editor_value
            x_k = preprocess_uploaded_image(orig_source, image_size=image_size)
            hole_only = np.zeros((image_size, image_size), dtype=bool)
            if preset_name and preset_name in MASK_PRESETS:
                pm = build_rect_mask(*MASK_PRESETS[preset_name], size=image_size)
                hole_only |= (pm[0, 0].numpy() < 0.5)
            m = torch.ones((1, 1, image_size, image_size), dtype=torch.float32)
            if hole_only.any():
                m[0, 0, torch.from_numpy(hole_only)] = 0.0
            return x_k, m
        raise gr.Error("Chưa có nét vẽ che. Hãy tô trực tiếp lên ảnh hoặc chọn 1 nút Preset.")

    editor_bg = editor_value.get("background") or editor_value.get("composite")
    orig_source = clean_bg if clean_bg is not None else editor_bg
    if orig_source is None:
        raise gr.Error("Vui lòng chọn ảnh mẫu hoặc kéo thả ảnh chân dung vào khung.")

    x_known = preprocess_uploaded_image(orig_source, image_size=image_size)
    hole_64 = np.zeros((image_size, image_size), dtype=bool)

    if preset_name and preset_name in MASK_PRESETS:
        preset_mask = build_rect_mask(*MASK_PRESETS[preset_name], size=image_size)
        hole_64 |= (preset_mask[0, 0].numpy() < 0.5)

    layers = editor_value.get("layers") or []
    for layer in layers:
        if layer is None:
            continue
        layer_rgba = layer.convert("RGBA")
        lw, lh = layer_rgba.size
        crop_box = _center_square_box(lw, lh)
        alpha_crop = layer_rgba.getchannel("A").crop(crop_box)
        alpha_64 = np.asarray(
            alpha_crop.resize((image_size, image_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        hole_64 |= (alpha_64 > 10)

    # Fallback chỉ khi cả preset lẫn layers đều rỗng nhưng composite khác ảnh gốc sạch
    if not hole_64.any() and editor_value.get("composite") is not None:
        comp_rgb = _flatten_rgba_to_rgb(editor_value["composite"])
        cw, ch = comp_rgb.size
        comp_box = _center_square_box(cw, ch)
        comp_64 = np.asarray(
            comp_rgb.crop(comp_box).resize((image_size, image_size), Image.Resampling.BILINEAR),
            dtype=np.int16,
        )
        brush_rgb = np.array(MASK_BRUSH_RGBA[:3], dtype=np.int16)
        if np.abs(comp_64 - brush_rgb).max() <= 3:
            hole_64[:] = True
        else:
            orig_rgb = _flatten_rgba_to_rgb(orig_source)
            ow, oh = orig_rgb.size
            orig_box = _center_square_box(ow, oh)
            orig_64 = np.asarray(
                orig_rgb.crop(orig_box).resize((image_size, image_size), Image.Resampling.BILINEAR),
                dtype=np.int16,
            )
            diff = np.abs(comp_64 - orig_64).max(axis=-1)
            hole_64 = diff > 15

    if not hole_64.any():
        if allow_empty_mask:
            return x_known, torch.ones((1, 1, image_size, image_size), dtype=torch.float32)
        raise gr.Error("Chưa có vùng che. Hãy tô trực tiếp lên ảnh hoặc chọn 1 nút Preset.")

    mask = torch.ones((1, 1, image_size, image_size), dtype=torch.float32)
    mask[0, 0, torch.from_numpy(hole_64)] = 0.0
    return x_known, mask


def select_slider_pair(
    mode: str,
    state: Optional[Dict[str, Image.Image]],
) -> Optional[Tuple[Image.Image, Image.Image]]:
    """Chuyển cặp ảnh hiển thị trên ImageSlider từ gr.State mà không chạy lại mô hình."""
    if not state:
        return None
    if mode == SLIDER_MODE_MASKED:
        return (state["masked"], state["result"])
    return (state["orig"], state["result"])


def _format_inpaint_sub_html(
    elapsed_ms: float,
    hole_pct: float,
    steps: int,
    eta: float,
    u_steps: int,
) -> str:
    if hole_pct >= 99.95:
        pct_str = "100%"
    elif hole_pct >= 1.0:
        pct_str = f"{hole_pct:.0f}%"
    else:
        pct_str = f"{hole_pct:.1f}%"
    return (
        '<div class="card-sub">'
        f"{elapsed_ms / 1000.0:.2f}s · DDIM-{steps} · η={eta:.1f} · U={u_steps} · Che {pct_str}"
        "</div>"
    )


def _execute_inpaint_batch(
    x_known: torch.Tensor,
    mask: torch.Tensor,
    sample_steps: int,
    eta: float,
    resample_steps: int,
    seed: Any,
    num_variants: int,
    loader: ModelLoader,
    slider_mode: str = SLIDER_MODE_ORIG,
) -> Tuple[Tuple[Image.Image, Image.Image], List[Tuple[Image.Image, str]], str, Dict[str, Image.Image]]:
    """Thực thi RePaint Inpainting chung và đóng gói ImageSlider + Gallery + info HTML + State."""
    steps_clamped = max(20, min(int(sample_steps), 100))
    eta_clamped = max(0.0, min(float(eta), 1.0))
    resample_clamped = max(1, min(int(resample_steps), 3))
    variants_clamped = 4 if int(num_variants) >= 4 else 1
    seed_int = sanitize_seed(seed)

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
            seed=seed_int,
        ),
        loader.device,
    )

    orig_320 = tensor_to_pil(x_known[0], upscale=320)
    masked_320 = make_masked_preview_pil(x_known, mask, upscale=320)
    primary_320 = tensor_to_pil(out[0], upscale=320)

    if variants_clamped == 1:
        gallery = [
            (orig_320, "Ảnh gốc"),
            (masked_320, "Đã che"),
            (primary_320, "Vẽ bù"),
        ]
    else:
        gallery = [(orig_320, "Ảnh gốc"), (masked_320, "Đã che")]
        for idx in range(variants_clamped):
            gallery.append((tensor_to_pil(out[idx], upscale=320), f"Phương án {idx + 1}"))

    hole_pct = (1.0 - mask.mean().item()) * 100.0
    info_html = _format_inpaint_sub_html(
        elapsed_ms,
        hole_pct,
        steps_clamped,
        eta_clamped,
        resample_clamped,
    )
    state = {"orig": orig_320, "masked": masked_320, "result": primary_320}
    slider_pair = select_slider_pair(slider_mode, state) or (orig_320, primary_320)
    return slider_pair, gallery, info_html, state


@torch.inference_mode()
def run_ddpm_inpaint_editor(
    editor_value: Optional[Dict[str, Any] | Image.Image],
    sample_steps: int,
    eta: float,
    resample_steps: int,
    seed: Any,
    num_variants: int,
    loader: ModelLoader,
    slider_mode: str = SLIDER_MODE_ORIG,
    clean_bg: Optional[Image.Image] = None,
    preset_name: Optional[str] = None,
) -> Tuple[Tuple[Image.Image, Image.Image], List[Tuple[Image.Image, str]], str, Dict[str, Image.Image]]:
    """Chạy RePaint Inpainting từ gr.ImageEditor và trả về ImageSlider + Gallery + dòng thông số + State."""
    x_known, mask = extract_image_and_mask_from_editor(
        editor_value,
        image_size=64,
        clean_bg=clean_bg,
        preset_name=preset_name,
        allow_empty_mask=True,
    )

    orig_320 = tensor_to_pil(x_known[0], upscale=320)
    if not bool((mask < 0.5).any().item()):
        gr.Warning("Chưa có vùng che — hãy tô lên ảnh hoặc bấm 1 nút preset.")
        gallery = [
            (orig_320, "Ảnh gốc"),
            (orig_320, "Đã che"),
            (orig_320, "Vẽ bù"),
        ]
        state = {"orig": orig_320, "masked": orig_320, "result": orig_320}
        return (orig_320, orig_320), gallery, '<div class="card-sub">Chưa có vùng che (0%)</div>', state

    return _execute_inpaint_batch(
        x_known,
        mask,
        sample_steps,
        eta,
        resample_steps,
        seed,
        num_variants,
        loader,
        slider_mode=slider_mode,
    )


# Giữ nguyên API run_ddpm_inpaint phục vụ các script/test gọi trực tiếp theo tọa độ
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
    """API inpaint theo tọa độ hộp chữ nhật (an toàn đa người dùng: U trong 1..3, tối đa 4 phương án)."""
    x_known, src_desc = _resolve_source_tensor(source_mode, sample_label, uploaded_img, loader)
    mask = build_rect_mask(x1, y1, x2, y2, size=64)

    steps_clamped = max(20, min(int(sample_steps), 100))
    eta_clamped = max(0.0, min(float(eta), 1.0))
    resample_clamped = max(1, min(int(resample_steps), 3))
    variants_clamped = 4 if int(num_variants) >= 4 else 1

    x_batch = x_known.repeat(variants_clamped, 1, 1, 1)
    mask_batch = mask.repeat(variants_clamped, 1, 1, 1)

    seed_int = sanitize_seed(seed)
    model = loader.get_ddpm(use_ema=True)
    out, elapsed_ms = timed_run(
        lambda: model.inpaint(
            x_batch,
            mask_batch,
            sampler="ddim",
            sample_steps=steps_clamped,
            eta=eta_clamped,
            resample_steps=resample_clamped,
            seed=seed_int,
        ),
        loader.device,
    )

    orig_pil = tensor_to_pil(x_known[0], upscale=256)
    masked_pil = make_masked_preview_pil(x_known, mask, upscale=256)
    if variants_clamped == 1:
        inpaint_pil = tensor_to_pil(out[0], upscale=256)
    else:
        inpaint_pil = make_grid_pil(out, nrow=2, padding=3, scale_factor=3, pad_value=0.98)

    hole_pct = (1.0 - mask.mean().item()) * 100.0
    info_md = (
        f"- **Nguồn ảnh:** {src_desc}\n"
        f"- **Vùng che:** `{hole_pct:.1f}%` diện tích | **Cấu hình:** `DDIM-{steps_clamped}`, `η={eta_clamped:.2f}`, "
        f"`RePaint U={resample_clamped}`, `variants={variants_clamped}`, `seed={seed_int}`\n"
        f"- **Thời gian chạy ({loader.device_name}):** `{elapsed_ms:.1f} ms` (`{elapsed_ms / 1000.0:.2f} s`)"
    )
    return orig_pil, masked_pil, inpaint_pil, info_md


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
    """Chạy Quá trình khử nhiễu (tối đa 4 ảnh) và trả về lưới ảnh + trajectory 8 bước."""
    sampler_key = "ddpm" if sampler.upper().startswith("DDPM") else "ddim"
    num_images = max(1, min(int(num_images), 4))
    nrow = 1 if num_images == 1 else 2
    steps_clamped = max(10, min(int(sample_steps), 100))
    eta_clamped = max(0.0, min(float(eta), 1.0))

    steps_arg = None if sampler_key == "ddpm" else steps_clamped
    eta_arg = 0.0 if sampler_key == "ddpm" else eta_clamped

    seed_int = sanitize_seed(seed)
    model = loader.get_ddpm(use_ema=bool(use_ema))

    (imgs, frames), elapsed_ms = timed_run(
        lambda: model.sample_with_trajectory(
            num_samples=num_images,
            device=loader.device,
            sampler=sampler_key,
            sample_steps=steps_arg,
            eta=eta_arg,
            num_frames=8,
            seed=seed_int,
        ),
        loader.device,
    )

    grid_pil = make_grid_pil(imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98)
    traj_pil = make_grid_pil(frames[:, 0], nrow=8, padding=3, scale_factor=3, pad_value=0.98)

    cfg_str = "DDPM-500" if sampler_key == "ddpm" else f"DDIM-{steps_arg} · η={eta_arg:.1f}"
    ema_str = "EMA Bật" if use_ema else "EMA Tắt"
    status_html = (
        '<div class="card-sub">'
        f"{elapsed_ms / 1000.0:.2f}s · {cfg_str} · {ema_str} · {num_images} ảnh · Seed {seed_int}"
        "</div>"
    )
    return grid_pil, traj_pil, status_html


def build_ddpm_tab(loader: ModelLoader, preload: bool = True) -> None:
    """Dựng Tab 2: Sub-tab 2A Vẽ bù (RePaint) & Sub-tab 2B Quá trình khử nhiễu."""
    samples = loader.get_celeba_test_samples()
    default_sample = samples[1] if len(samples) > 1 else samples[0]
    default_bg_320 = default_sample["pil_320"]
    init_editor_val = make_editor_display_with_preset(default_bg_320, "Mắt")

    if preload:
        init_slider, init_gallery, init_info_html, init_state = run_ddpm_inpaint_editor(
            init_editor_val,
            50,
            1.0,
            3,
            42,
            1,
            loader,
            slider_mode=SLIDER_MODE_ORIG,
            clean_bg=default_bg_320,
            preset_name="Mắt",
        )
        init_st_grid, init_st_traj, init_st_html = run_ddpm_studio(
            "DDIM", 50, 1.0, True, 42, 4, loader
        )
    else:
        init_slider = (default_bg_320, default_bg_320)
        init_gallery = [(default_bg_320, "Ảnh gốc")]
        init_info_html = ""
        init_state = {"orig": default_bg_320, "masked": default_bg_320, "result": default_bg_320}
        init_st_grid = init_st_traj = None
        init_st_html = ""

    with gr.Tabs():
        # ------------------------------------------------------------------
        # Sub-tab 2A (Mặc định): Vẽ bù (RePaint)
        # ------------------------------------------------------------------
        with gr.Tab("Vẽ bù (RePaint)"):
            clean_bg_state = gr.State(value=default_bg_320)
            preset_mask_state = gr.State(value="Mắt")
            expected_editor_bg_state = gr.State(value=init_editor_val["background"])
            sample_strip = gr.Gallery(
                value=[s["pil_256"] for s in samples],
                show_label=False,
                buttons=[],
                container=False,
                columns=8,
                height="auto",
                allow_preview=False,
                object_fit="cover",
                interactive=False,
                type="pil",
                elem_classes=["sample-strip"],
            )

            with gr.Row():
                with gr.Column(scale=1, min_width=240, elem_classes=["mono-card"]):
                    gr.HTML('<div class="section-title">1. Chọn ảnh &amp; Tô vùng che</div>')
                    inpaint_editor = gr.ImageEditor(
                        value=init_editor_val,
                        type="pil",
                        image_mode="RGBA",
                        format="png",
                        show_label=False,
                        buttons=[],
                        container=False,
                        height=340,
                        sources=("upload",),
                        transforms=(),
                        layers=gr.LayerOptions(allow_additional_layers=False),
                        brush=gr.Brush(
                            default_size=26,
                            colors=["#111827"],
                            default_color="#111827",
                            color_mode="fixed",
                        ),
                        eraser=gr.Eraser(default_size=26),
                        elem_classes=["re-editor"],
                    )
                    upload_status_html = gr.HTML(
                        value='<div class="card-sub">Chọn 1 trong 8 ảnh CelebA Test ở trên hoặc tải ảnh chân dung của bạn lên khung vẽ.</div>'
                    )

                    with gr.Row(elem_classes=["preset-row"]):
                        btn_eyes = gr.Button("Mắt", size="sm", variant="secondary", elem_classes=["preset-btn"])
                        btn_mouth = gr.Button("Miệng", size="sm", variant="secondary", elem_classes=["preset-btn"])
                        btn_center = gr.Button("Giữa", size="sm", variant="secondary", elem_classes=["preset-btn"])
                        btn_right = gr.Button("Nửa mặt", size="sm", variant="secondary", elem_classes=["preset-btn"])
                        btn_full = gr.Button("Che hết", size="sm", variant="secondary", elem_classes=["preset-btn"])
                        btn_clear = gr.Button("Xóa", size="sm", variant="secondary", elem_classes=["preset-btn"])

                    inpaint_run_btn = gr.Button("Vẽ bù", variant="primary")

                    with gr.Accordion("Tùy chỉnh nâng cao", open=False):
                        with gr.Row():
                            inpaint_steps = gr.Slider(20, 100, value=50, step=10, label="Steps", min_width=120)
                            inpaint_eta = gr.Slider(0.0, 1.0, value=1.0, step=0.1, label="η", min_width=120)
                        with gr.Row():
                            resample_steps = gr.Slider(1, 3, value=3, step=1, label="Jump-back U", min_width=120)
                        with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                            num_variants = gr.Radio(
                                choices=[1, 4], value=1, label="Số phương án", show_label=True, container=True, scale=2
                            )
                            inpaint_seed = gr.Number(
                                value=42, precision=0, label="Seed", show_label=True, container=True, scale=2
                            )
                            inpaint_rand_btn = gr.Button(
                                "Ngẫu nhiên", variant="secondary", scale=1, min_width=108, elem_classes=["secondary-btn"]
                            )

                with gr.Column(scale=1, min_width=240, elem_classes=["mono-card"]):
                    gr.HTML('<div class="section-title">2. Kết quả &amp; Đối chiếu</div>')
                    inpaint_state = gr.State(value=init_state)
                    slider_mode = gr.Radio(
                        choices=[SLIDER_MODE_ORIG, SLIDER_MODE_MASKED],
                        value=SLIDER_MODE_ORIG,
                        show_label=False,
                        container=False,
                        elem_classes=["mode-switch"],
                    )
                    result_slider = gr.ImageSlider(
                        value=init_slider,
                        type="pil",
                        show_label=False,
                        buttons=[],
                        container=False,
                        interactive=False,
                        slider_position=50,
                        max_height=340,
                        elem_classes=["clean-img"],
                    )
                    inpaint_info_html = gr.HTML(value=init_info_html)
                    result_gallery = gr.Gallery(
                        value=init_gallery,
                        show_label=False,
                        buttons=[],
                        container=False,
                        columns=3,
                        height="auto",
                        object_fit="cover",
                        interactive=False,
                        type="pil",
                        elem_classes=["result-gallery"],
                    )

            def _on_sample_strip_select(evt: gr.SelectData) -> Tuple[Dict[str, Any], Image.Image, None, Image.Image, str]:
                idx = int(evt.index) if evt is not None and evt.index is not None else 0
                idx = max(0, min(idx, len(samples) - 1))
                chosen_320 = samples[idx]["pil_320"]
                disp_dict = make_editor_display_with_preset(chosen_320, None)
                msg = '<div class="card-sub">✓ Đã nạp ảnh mẫu CelebA Test chuẩn 64×64. Hãy tô vùng che hoặc chọn Preset.</div>'
                return disp_dict, chosen_320, None, disp_dict["background"], msg

            def _on_editor_upload(
                editor_value: Optional[Dict[str, Any] | Image.Image],
                expected_bg: Optional[Image.Image],
            ):
                if editor_value is None:
                    return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
                bg = _extract_bg_from_editor(editor_value, default_bg_320)
                if _images_match_64(bg, expected_bg):
                    return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
                aligned_320, _, status_html = align_face_for_celeba(bg, out_size=320)
                disp_dict = make_editor_display_with_preset(aligned_320, None)
                return disp_dict, aligned_320, None, disp_dict["background"], status_html

            sample_strip.select(
                fn=_on_sample_strip_select,
                outputs=[
                    inpaint_editor,
                    clean_bg_state,
                    preset_mask_state,
                    expected_editor_bg_state,
                    upload_status_html,
                ],
                queue=False,
                show_progress="hidden",
            )

            inpaint_editor.upload(
                fn=_on_editor_upload,
                inputs=[inpaint_editor, expected_editor_bg_state],
                outputs=[
                    inpaint_editor,
                    clean_bg_state,
                    preset_mask_state,
                    expected_editor_bg_state,
                    upload_status_html,
                ],
                queue=False,
                show_progress="hidden",
            )

            inpaint_editor.clear(
                fn=lambda: (None, None),
                outputs=[preset_mask_state, expected_editor_bg_state],
                queue=False,
                show_progress="hidden",
            )

            btn_eyes.click(
                fn=lambda cbg: _apply_preset_to_editor(cbg, None, "Mắt", default_bg_320),
                inputs=[clean_bg_state],
                outputs=[inpaint_editor, clean_bg_state, preset_mask_state, expected_editor_bg_state],
                queue=False,
                show_progress="hidden",
            )
            btn_mouth.click(
                fn=lambda cbg: _apply_preset_to_editor(cbg, None, "Miệng", default_bg_320),
                inputs=[clean_bg_state],
                outputs=[inpaint_editor, clean_bg_state, preset_mask_state, expected_editor_bg_state],
                queue=False,
                show_progress="hidden",
            )
            btn_center.click(
                fn=lambda cbg: _apply_preset_to_editor(cbg, None, "Giữa", default_bg_320),
                inputs=[clean_bg_state],
                outputs=[inpaint_editor, clean_bg_state, preset_mask_state, expected_editor_bg_state],
                queue=False,
                show_progress="hidden",
            )
            btn_right.click(
                fn=lambda cbg: _apply_preset_to_editor(cbg, None, "Nửa mặt", default_bg_320),
                inputs=[clean_bg_state],
                outputs=[inpaint_editor, clean_bg_state, preset_mask_state, expected_editor_bg_state],
                queue=False,
                show_progress="hidden",
            )
            btn_full.click(
                fn=lambda cbg: _apply_preset_to_editor(cbg, None, "Che hết", default_bg_320),
                inputs=[clean_bg_state],
                outputs=[inpaint_editor, clean_bg_state, preset_mask_state, expected_editor_bg_state],
                queue=False,
                show_progress="hidden",
            )
            btn_clear.click(
                fn=lambda cbg: _apply_preset_to_editor(cbg, None, None, default_bg_320),
                inputs=[clean_bg_state],
                outputs=[inpaint_editor, clean_bg_state, preset_mask_state, expected_editor_bg_state],
                queue=False,
                show_progress="hidden",
            )
            inpaint_rand_btn.click(
                fn=lambda: random.randint(1, 99999),
                outputs=[inpaint_seed],
                queue=False,
            )

            slider_mode.change(
                fn=select_slider_pair,
                inputs=[slider_mode, inpaint_state],
                outputs=[result_slider],
                queue=False,
            )

            inpaint_run_btn.click(
                fn=lambda ed, st, et, u, sd, nv, md, cbg, pnm: run_ddpm_inpaint_editor(
                    ed, st, et, u, sd, nv, loader, slider_mode=md, clean_bg=cbg, preset_name=pnm
                ),
                inputs=[
                    inpaint_editor,
                    inpaint_steps,
                    inpaint_eta,
                    resample_steps,
                    inpaint_seed,
                    num_variants,
                    slider_mode,
                    clean_bg_state,
                    preset_mask_state,
                ],
                outputs=[result_slider, result_gallery, inpaint_info_html, inpaint_state],
                concurrency_id="gpu_queue",
                concurrency_limit=1,
            )

        # ------------------------------------------------------------------
        # Sub-tab 2B: Quá trình khử nhiễu
        # ------------------------------------------------------------------
        with gr.Tab("Quá trình khử nhiễu"):
            with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                sampler = gr.Radio(
                    choices=["DDIM", "DDPM-500"], value="DDIM", label="Sampler", show_label=True, container=True, scale=2
                )
                sample_steps = gr.Slider(10, 100, step=5, value=50, label="Steps", scale=2, min_width=130)
                eta = gr.Slider(0.0, 1.0, step=0.1, value=1.0, label="η", scale=2, min_width=130)
                use_ema = gr.Checkbox(value=True, label="Dùng EMA", scale=1)

            with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                num_images = gr.Radio(
                    choices=[1, 2, 4], value=4, label="Số ảnh", show_label=True, container=True, scale=2
                )
                seed = gr.Number(value=42, precision=0, label="Seed", show_label=True, container=True, scale=2)
                st_rand_btn = gr.Button(
                    "Ngẫu nhiên", variant="secondary", scale=1, min_width=108, elem_classes=["secondary-btn"]
                )
                studio_btn = gr.Button("Sinh ảnh", variant="primary", scale=2, min_width=108)

            studio_status_html = gr.HTML(value=init_st_html)

            with gr.Row():
                with gr.Column(min_width=240, elem_classes=["mono-card"]):
                    gr.HTML('<div class="card-title">Ảnh sinh</div>')
                    studio_grid = gr.Image(
                        value=init_st_grid,
                        type="pil",
                        show_label=False,
                        buttons=[],
                        container=False,
                        interactive=False,
                        elem_classes=["clean-img"],
                    )
                with gr.Column(min_width=240, elem_classes=["mono-card"]):
                    gr.HTML('<div class="card-title">Trajectory 8 bước (x_T → x_0)</div>')
                    studio_traj = gr.Image(
                        value=init_st_traj,
                        type="pil",
                        show_label=False,
                        buttons=[],
                        container=False,
                        interactive=False,
                        elem_classes=["clean-img"],
                    )

            sampler.change(
                fn=lambda sp: (
                    gr.update(interactive=not str(sp).upper().startswith("DDPM")),
                    gr.update(interactive=not str(sp).upper().startswith("DDPM")),
                ),
                inputs=[sampler],
                outputs=[sample_steps, eta],
                queue=False,
            )
            st_rand_btn.click(
                fn=lambda: random.randint(1, 99999),
                outputs=[seed],
                queue=False,
            )
            studio_btn.click(
                fn=lambda sp, st, et, em, sd, ni: run_ddpm_studio(sp, st, et, em, sd, ni, loader),
                inputs=[sampler, sample_steps, eta, use_ema, seed, num_images],
                outputs=[studio_grid, studio_traj, studio_status_html],
                concurrency_id="gpu_queue",
                concurrency_limit=1,
            )
