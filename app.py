"""
app.py - Entry point của Interactive Web Demo (VAE vs DCGAN vs SmallDDPM + RePaint Inpainting).

Giao diện thích ứng cho máy tính và điện thoại trên Gradio 6.33.0.
Hỗ trợ chế độ Public Multi-User (hàng đợi chống tràn VRAM concurrency=1, max_size=20).
Chạy ứng dụng:
    py -3.14 app.py
"""

from __future__ import annotations

import argparse
import functools
import os
import shutil
import uuid
import gradio as gr
import gradio.route_utils as _gr_route_utils
import gradio.routes as _gr_routes

from demo.model_loader import ModelLoader, get_model_loader
from demo.tab_compare import build_compare_tab
from demo.tab_dcgan import build_dcgan_tab
from demo.tab_ddpm import build_ddpm_tab
from demo.tab_human_eval import build_human_eval_tab
from demo.tab_vae import build_vae_tab

APP_THEME = gr.themes.Base(
    primary_hue="teal",
    secondary_hue="teal",
    neutral_hue="slate",
    radius_size="md",
    spacing_size="md",
).set(
    body_background_fill="#f3f7f7",
    background_fill_primary="#ffffff",
    background_fill_secondary="#f3f7f7",
    block_background_fill="#ffffff",
    block_border_color="#e5e7eb",
    block_border_width="1px",
    border_color_primary="#e5e7eb",
    button_border_width="1px",
    button_primary_background_fill="#08786e",
    button_primary_background_fill_hover="#065f58",
    button_primary_border_color="#08786e",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#f9fafb",
    button_secondary_background_fill_hover="#f3f4f6",
    button_secondary_border_color="#d1d5db",
    button_secondary_text_color="#24434a",
    input_background_fill="#ffffff",
    input_border_color="#d1d5db",
)

APP_CSS = """
.gradio-container {
    --font: "Segoe UI", Arial, sans-serif;
    --muted: #506570;
    --accent: #08786e;
    max-width: 1220px !important;
    margin: auto;
    padding: 26px 24px !important;
}
.dark .gradio-container, .gradio-container.dark {
    --muted: #b0c4ce;
    --accent: #5eead4;
}
.app-header {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    padding: 28px 34px;
    border-radius: 20px;
    background: linear-gradient(110deg, #102738, #10464e 62%, #08786e);
}
.app-header::after {
    content: "";
    position: absolute;
    z-index: -1;
    inset: -105% -6% -130% 40%;
    background: repeating-radial-gradient(ellipse at center,
        transparent 0 9px, #8affdf77 10px, transparent 11px 14px);
    transform: rotate(-16deg) scaleY(.67);
    mask-image: linear-gradient(90deg, transparent, black 65%);
}
.app-header .app-title {
    font-size: clamp(24px, 3vw, 34px);
    letter-spacing: -.035em;
    line-height: 1.25;
    color: white;
    margin: 0;
}
.app-header .app-subtitle {
    margin: 7px 0 0;
    color: #cff3ec;
    font-size: 15px;
    line-height: 1.5;
}
.tab-nav {
    gap: 6px !important;
    border: none !important;
    padding: 6px 0;
}
.tab-nav button[role="tab"] {
    font-size: 15px !important;
    font-weight: 600 !important;
    color: var(--muted) !important;
    background: transparent !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 22px !important;
    white-space: nowrap !important;
}
.tab-nav button[role="tab"]:hover {
    background: var(--background-fill-secondary) !important;
}
.tab-nav button[aria-selected="true"] {
    color: var(--accent) !important;
    background: color-mix(in srgb, var(--accent) 12%, transparent) !important;
}
.gradio-container [role="tabpanel"] {
    border: none !important;
    padding: 0 !important;
}
.control-bar, .mono-card {
    background: var(--block-background-fill) !important;
    border: 1px solid var(--block-border-color) !important;
    border-radius: 16px !important;
    padding: 16px !important;
    box-shadow: 0 4px 14px #123c4608;
    box-sizing: border-box;
}
.control-bar {
    align-items: flex-end !important;
    gap: 14px !important;
    padding: 18px 22px !important;
}
.control-bar .form, .control-bar .block {
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    background: transparent !important;
}
.control-bar .form { gap: 16px !important; }
.control-bar label > span, .control-bar legend {
    font-size: 14px !important;
    font-weight: 600 !important;
}
button.primary, button.secondary {
    min-height: 44px;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
.mono-card {
    gap: 12px !important;
    --marker: var(--accent);
}
.comparison-grid {
    display: grid !important;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px !important;
}
.comparison-grid .mono-card { min-width: 0 !important; }
.comparison-grid .mono-card:nth-child(2) { --marker: #8263dc; }
.comparison-grid .mono-card:nth-child(3) { --marker: #3784de; }
.comparison-grid .mono-card:nth-child(4) { --marker: #e68a34; }
.card-title, .section-title {
    font-size: 17px;
    font-weight: 650;
    line-height: 1.4;
    color: var(--body-text-color);
}
.card-title::before {
    content: "";
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--marker);
    margin-right: 9px;
}
.card-sub {
    font-size: 14px;
    color: var(--muted);
    line-height: 1.5;
    font-variant-numeric: tabular-nums;
}
.card-sub strong {
    color: var(--body-text-color);
}
.status-ok { color: #059669 !important; }
.status-warn { color: #d97706 !important; }
.dark .status-ok { color: #34d399 !important; }
.dark .status-warn { color: #fbbf24 !important; }
/* Ảnh và slider sạch sẽ */
.clean-img, .clean-img > div, .clean-img img {
    border-radius: 8px !important;
    overflow: hidden !important;
}
.clean-img img {
    width: 100% !important;
    height: auto !important;
    display: block !important;
}
.eval-face img {
    width: auto !important;
    max-width: min(280px, 100%) !important;
    max-height: 280px !important;
    margin: 0 auto !important;
    object-fit: contain !important;
}
/* Dải chọn mẫu & gallery đối chiếu: bỏ hoàn toàn khoảng trắng thừa và thanh cuộn dọc */
.sample-strip,
.result-gallery {
    height: auto !important;
    min-height: 0 !important;
    max-height: none !important;
    overflow: visible !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin-bottom: 10px !important;
}
.sample-strip .grid-wrap,
.sample-strip .gallery-container,
.result-gallery .grid-wrap,
.result-gallery .gallery-container {
    height: auto !important;
    min-height: 0 !important;
    max-height: none !important;
    overflow: visible !important;
    padding: 0 !important;
    border: none !important;
    background: transparent !important;
}
.sample-strip .grid-container {
    display: grid !important;
    grid-template-columns: repeat(8, minmax(0, 1fr)) !important;
    gap: 6px !important;
    padding: 0 !important;
}
.sample-strip .grid-container > *,
.sample-strip .gallery-item,
.sample-strip .thumbnail-item {
    border-radius: 8px !important;
    overflow: hidden !important;
    aspect-ratio: 1 / 1 !important;
    height: auto !important;
    min-height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
}
.sample-strip .thumbnail-item {
    border: 1px solid var(--border-color-primary) !important;
}
.sample-strip .thumbnail-item img {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover !important;
    display: block !important;
}
.re-editor {
    max-width: 100% !important;
    overflow: hidden !important;
}
.upload-portrait-btn {
    width: 100% !important;
    margin-bottom: 10px !important;
}
.sample-strip .caption-label {
    display: none !important;
}
.result-gallery {
    margin-top: 10px !important;
    margin-bottom: 0 !important;
}
.result-gallery .grid-container {
    gap: 6px !important;
    padding: 0 !important;
}
.result-gallery .thumbnail-item {
    border-radius: 8px !important;
    border: 1px solid var(--border-color-primary) !important;
    overflow: hidden !important;
    height: auto !important;
}
.result-gallery .caption-label {
    font-size: 11.5px !important;
    color: #374151 !important;
    background: rgba(255, 255, 255, 0.92) !important;
    padding: 2px 6px !important;
}
.dark .result-gallery .caption-label {
    color: var(--body-text-color) !important;
    background: rgba(15, 23, 42, 0.88) !important;
}
/* Hàng 6 nút preset gọn 3x2 / 6x1 */
.preset-row {
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 6px !important;
    margin: 8px 0 !important;
}
.preset-row button {
    width: 100% !important;
    min-height: 42px !important;
    font-size: 13px !important;
    padding: 6px 8px !important;
}
/* Nút chuyển chế độ đối chiếu trên ImageSlider */
.mode-switch {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 0 8px 0 !important;
}
.mode-switch fieldset {
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
.mode-switch .wrap {
    gap: 6px !important;
}
/* Bảng số liệu chuẩn gọn khít 390px, không tràn ngang */
.bench-table {
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    font-size: 13px;
    color: var(--body-text-color);
}
.bench-table th,
.bench-table td {
    padding: 8px 6px;
    border-bottom: 1px solid var(--border-color-primary);
    white-space: nowrap;
}
.bench-table th {
    font-weight: 600;
    color: var(--muted);
    font-size: 12px;
    text-align: right;
    white-space: normal;
    line-height: 1.25;
}
.eval-table th:nth-child(1), .eval-table td:nth-child(1) { width: 33%; }
.eval-table th:nth-child(2), .eval-table td:nth-child(2) { width: 15%; }
.eval-table th:nth-child(3), .eval-table td:nth-child(3) { width: 24%; }
.eval-table th:nth-child(4), .eval-table td:nth-child(4) { width: 28%; }
.bench-table td {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.bench-table th:first-child,
.bench-table td:first-child {
    width: 34%;
    text-align: left;
    font-weight: 600;
    color: var(--body-text-color);
}
.bench-table tr:last-child td {
    border-bottom: none;
}
@media (max-width: 980px) {
    .comparison-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 768px) {
    .gradio-container { padding: 12px !important; }
    .app-header { padding: 20px; }
    .app-header::after { opacity: .4; }
    .app-header .app-subtitle { font-size: 14px; }
    .tab-nav { gap: 2px !important; }
    .tab-nav button[role="tab"] {
        font-size: 13px !important;
        padding: 10px 8px !important;
    }
    .control-bar, .mono-card {
        min-width: 0 !important;
        padding: 12px !important;
        gap: 10px !important;
    }
    .row:not(.comparison-grid):has(> .mono-card) { flex-direction: column !important; gap: 10px !important; }
    .control-bar > .form { flex-basis: 100% !important; }
    .control-bar .block { min-width: min(125px, 100%) !important; }
    .control-bar .block:has(.slider_input_container) { flex-basis: 100% !important; }
    .control-bar > button { flex: 1 1 auto !important; }
    .comparison-grid { gap: 10px !important; }
    .comparison-grid .mono-card { padding: 10px !important; }
    .card-title, .section-title { font-size: 15px; }
    .card-sub, .bench-table { font-size: 12px; }
    .bench-table th, .bench-table td { padding: 7px 3px; }
    .preset-row button { min-width: 0 !important; padding: 6px 3px !important; }
    .sample-strip .grid-container {
        grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    }
}
@media (max-width: 360px) {
    .comparison-grid { grid-template-columns: 1fr; }
}
"""


def _build_header_html(loader: ModelLoader | None = None) -> str:
    return (
        '<header class="app-header">'
        '  <h1 class="app-title">CelebA Face Generation</h1>'
        '  <p class="app-subtitle">Sinh ảnh khuôn mặt và so sánh VAE, DCGAN với SmallDDPM.</p>'
        '</header>'
    )


_UPLOAD_PATCH_INSTALLED = False


def _atomic_place_upload_file(src: str, dest: str) -> None:
    """Đặt file upload vào cache an toàn trên Windows, tuyệt đối không ghi đè làm rỗng file đã tồn tại."""
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        try:
            os.unlink(src)
        except OSError:
            pass
        return

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        os.replace(src, dest)
        return
    except OSError:
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            try:
                os.unlink(src)
            except OSError:
                pass
            return

    tmp_dest = f"{dest}.{uuid.uuid4().hex}.tmp"
    try:
        shutil.copy2(src, tmp_dest)
        os.replace(tmp_dest, dest)
    finally:
        if os.path.exists(tmp_dest):
            try:
                os.unlink(tmp_dest)
            except OSError:
                pass
        if os.path.exists(src):
            try:
                os.unlink(src)
            except OSError:
                pass


def install_gradio_windows_upload_patch() -> None:
    """
    Vá lỗi race-condition khi /gradio_api/upload trên Windows gặp trùng SHA256:
    Gradio 6.33 dùng force_move=False rồi chạy shutil.move trong BackgroundTasks,
    gây shutil.copy2 mở file đích chế độ 'wb' (truncate 0 byte) đúng lúc ImageEditor.preprocess đọc ảnh.
    """
    global _UPLOAD_PATCH_INSTALLED
    if _UPLOAD_PATCH_INSTALLED:
        return

    orig_upload_fn = _gr_route_utils.upload_fn

    @functools.wraps(orig_upload_fn)
    async def _safe_upload_fn(*args, **kwargs):
        output_files, files_to_copy, locations = await orig_upload_fn(*args, **kwargs)
        for src, dest in zip(files_to_copy, locations, strict=False):
            _atomic_place_upload_file(src, dest)
        return output_files, [], []

    def _safe_move_uploaded_files_to_cache(files: list[str], destinations: list[str]) -> None:
        for src, dest in zip(files, destinations, strict=False):
            _atomic_place_upload_file(src, dest)

    _gr_route_utils.upload_fn = _safe_upload_fn
    _gr_routes.upload_fn = _safe_upload_fn
    _gr_route_utils.move_uploaded_files_to_cache = _safe_move_uploaded_files_to_cache
    _gr_routes.move_uploaded_files_to_cache = _safe_move_uploaded_files_to_cache
    _UPLOAD_PATCH_INSTALLED = True


def build_app(loader: ModelLoader | None = None, preload_defaults: bool = True) -> gr.Blocks:
    """Khởi tạo giao diện Gradio 5 tab theo kiến trúc module với hàng đợi bảo vệ VRAM."""
    install_gradio_windows_upload_patch()
    loader = loader or get_model_loader()

    with gr.Blocks(title="CelebA Face Generation") as demo:
        gr.HTML(_build_header_html(loader))

        with gr.Tabs():
            with gr.Tab("So sánh"):
                build_compare_tab(loader, preload=preload_defaults)
            with gr.Tab("SmallDDPM"):
                build_ddpm_tab(loader, preload=preload_defaults)
            with gr.Tab("VAE"):
                build_vae_tab(loader)
            with gr.Tab("DCGAN"):
                build_dcgan_tab(loader)
            with gr.Tab("Đánh giá mù"):
                build_human_eval_tab(loader)

    demo.queue(default_concurrency_limit=1, max_size=20)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Gradio Interactive Demo cho VAE, DCGAN và SmallDDPM")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Địa chỉ bind server (mặc định 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="Cổng web demo (mặc định 7860)")
    parser.add_argument("--share", action="store_true", help="Tạo link public Gradio share")
    args = parser.parse_args()

    install_gradio_windows_upload_patch()
    demo = build_app(preload_defaults=True)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        max_file_size="15mb",
        theme=APP_THEME,
        css=APP_CSS,
    )


if __name__ == "__main__":
    main()
