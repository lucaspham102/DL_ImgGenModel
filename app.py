"""
app.py - Entry point của Interactive Web Demo (VAE vs DCGAN vs SmallDDPM + RePaint Inpainting).

Thiết kế tối giản Monochrome (Apple/Vercel) & Mobile-First trên Gradio 6.33.0.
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
from demo.tab_human_eval import build_human_eval_tab
from demo.tab_vae import build_vae_tab

APP_THEME = gr.themes.Base(
    primary_hue="neutral",
    secondary_hue="neutral",
    neutral_hue="slate",
    radius_size="md",
    spacing_size="sm",
).set(
    body_background_fill="#fafafa",
    background_fill_primary="#ffffff",
    background_fill_secondary="#fafafa",
    block_background_fill="#ffffff",
    block_border_color="#e5e7eb",
    block_border_width="1px",
    border_color_primary="#e5e7eb",
    button_border_width="1px",
    button_primary_background_fill="#111827",
    button_primary_background_fill_hover="#1f2937",
    button_primary_border_color="#111827",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#f9fafb",
    button_secondary_background_fill_hover="#f3f4f6",
    button_secondary_border_color="#d1d5db",
    button_secondary_text_color="#111827",
    input_background_fill="#ffffff",
    input_border_color="#d1d5db",
)

APP_CSS = """
html, body {
    margin: 0;
    padding: 0;
    overflow-x: hidden;
}
body, .gradio-container {
    background: #fafafa !important;
    color: #111827 !important;
}
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 14px 18px 28px !important;
    box-sizing: border-box !important;
}
/* Header tối giản không khung card dày */
.app-header {
    padding: 4px 2px 10px 2px;
    margin: 0;
}
.app-title {
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #111827;
    line-height: 1.25;
    margin: 0;
}
.app-subtitle {
    font-size: 13px;
    color: #6b7280;
    margin: 2px 0 0 0;
    line-height: 1.35;
}
/* Tab bar tối giản monochrome: 1 hàng gọn trên mobile 390px */
.tab-nav {
    border-bottom: 1px solid #e5e7eb !important;
    gap: 2px !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    scrollbar-width: none !important;
}
.tab-nav::-webkit-scrollbar {
    display: none !important;
}
.tab-nav button,
[role="tablist"] button {
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: #6b7280 !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 8px 12px !important;
    white-space: nowrap !important;
}
.tab-nav button.selected,
[role="tablist"] button[aria-selected="true"] {
    color: #111827 !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #111827 !important;
}
/* Thanh điều khiển gọn, giữ nhãn rõ ràng và không cắt spinbutton của Slider */
.control-bar {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    padding: 12px 14px !important;
    margin-bottom: 12px !important;
    box-shadow: none !important;
    display: flex !important;
    align-items: flex-end !important;
    flex-wrap: wrap !important;
    gap: 10px !important;
    box-sizing: border-box !important;
}
.control-bar > * {
    min-width: 0 !important;
    max-width: 100% !important;
}
.control-bar > div,
.control-bar .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
button.primary {
    background: #111827 !important;
    border: 1px solid #111827 !important;
    color: #ffffff !important;
    min-height: 42px !important;
    white-space: nowrap !important;
}
button.primary:hover {
    background: #1f2937 !important;
    border-color: #1f2937 !important;
}
.control-bar .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
.control-bar .wrap,
.control-bar fieldset {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}
.control-bar label > span,
.control-bar fieldset > legend,
.control-bar [data-testid="block-info"] {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: #4b5563 !important;
    margin-bottom: 4px !important;
    line-height: 1.25 !important;
}
.control-bar .wrap-inner,
.control-bar .wrap > label {
    min-height: 42px !important;
}
.control-bar [data-testid="number"] input[type="number"],
.control-bar .gr-number input[type="number"] {
    min-height: 42px !important;
    height: 42px !important;
    box-sizing: border-box !important;
}
.control-bar > button,
.control-bar button.primary,
.control-bar button.secondary,
.control-bar .secondary-btn {
    min-height: 42px !important;
    height: 42px !important;
    white-space: nowrap !important;
    box-sizing: border-box !important;
}
.control-bar .block:has(.slider_input_container),
.control-bar .form:has(.slider_input_container),
.control-bar .wrap:has(.slider_input_container),
.slider_input_container {
    overflow: visible !important;
    height: auto !important;
    min-height: 0 !important;
}
.slider_input_container {
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}
.slider_input_container input[type="range"] {
    min-width: 0 !important;
    flex: 1 1 0 !important;
    width: auto !important;
}
.slider_input_container .min_value,
.slider_input_container .max_value {
    display: inline !important;
    flex: 0 0 auto !important;
    font-size: 11.5px !important;
    line-height: 1.2 !important;
    white-space: nowrap !important;
}
.head {
    align-items: center !important;
    gap: 6px !important;
    margin-bottom: 6px !important;
    flex-wrap: nowrap !important;
}
.head > label {
    white-space: nowrap !important;
}
.head .tab-like-container {
    height: 28px !important;
    min-height: 28px !important;
    margin-bottom: 0 !important;
    flex: 0 0 auto !important;
}
.head input[type="number"],
.head button,
.range_slider input[type="number"] {
    min-height: 26px !important;
    height: 26px !important;
    line-height: 1.2 !important;
    padding: 2px 6px !important;
    box-sizing: border-box !important;
}
/* Nút phụ & Preset có viền rõ ràng, tối thiểu 42px dễ chạm trên mobile */
button.secondary,
.secondary-btn,
.secondary-btn button,
.preset-btn,
.preset-btn button,
.preset-row button {
    border: 1px solid #d1d5db !important;
    background: #f9fafb !important;
    color: #111827 !important;
    min-height: 42px !important;
    white-space: nowrap !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}
button.secondary:hover,
.secondary-btn:hover,
.secondary-btn button:hover,
.preset-btn:hover,
.preset-btn button:hover,
.preset-row button:hover {
    background: #f3f4f6 !important;
    border-color: #9ca3af !important;
}
/* Card trắng viền mảnh */
.mono-card {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    padding: 12px !important;
    box-shadow: none !important;
}
.card-title {
    font-size: 14px;
    font-weight: 600;
    color: #111827;
    line-height: 1.3;
    margin-bottom: 8px;
}
.card-sub {
    font-size: 12px;
    color: #6b7280;
    line-height: 1.4;
    margin-top: 8px;
}
.section-title {
    font-size: 13.5px;
    font-weight: 600;
    color: #111827;
    line-height: 1.3;
    margin-bottom: 8px;
}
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
    border: 1px solid #e5e7eb !important;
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
    border: 1px solid #e5e7eb !important;
    overflow: hidden !important;
    height: auto !important;
}
.result-gallery .caption-label {
    font-size: 11.5px !important;
    color: #374151 !important;
    background: rgba(255, 255, 255, 0.92) !important;
    padding: 2px 6px !important;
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
    color: #111827;
}
.bench-table th,
.bench-table td {
    padding: 8px 6px;
    border-bottom: 1px solid #e5e7eb;
    white-space: nowrap;
}
.bench-table th {
    font-weight: 600;
    color: #6b7280;
    font-size: 12px;
    text-align: right;
}
.bench-table td {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.bench-table th:first-child,
.bench-table td:first-child {
    width: 34%;
    text-align: left;
    font-weight: 600;
    color: #111827;
}
.bench-table tr:last-child td {
    border-bottom: none;
}
@media (max-width: 768px) {
    .app-title {
        font-size: 18px;
    }
    .tab-nav {
        gap: 0 !important;
        justify-content: flex-start !important;
    }
    .tab-nav button,
    [role="tablist"] button {
        font-size: 13px !important;
        padding: 7px 9px !important;
        flex: 0 0 auto !important;
    }
    .row:has(> .mono-card) {
        flex-direction: column !important;
        gap: 10px !important;
    }
    .mono-card {
        padding: 10px !important;
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
    }
    .control-bar {
        padding: 10px !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }
    .control-bar > div {
        flex: 1 1 130px !important;
        min-width: 110px !important;
        max-width: 100% !important;
    }
    .control-bar > div:has(.slider_input_container),
    .control-bar .block:has(.slider_input_container),
    .control-bar .form:has(.slider_input_container) {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 0 !important;
        margin-bottom: 6px !important;
        overflow: visible !important;
    }
    .control-bar > button,
    .control-bar button.primary,
    .control-bar button.secondary,
    .control-bar .secondary-btn {
        flex: 1 1 auto !important;
        min-width: max-content !important;
        width: auto !important;
        max-width: 100% !important;
        padding: 0 14px !important;
    }
    .preset-row button {
        font-size: 12.5px !important;
        padding: 6px 4px !important;
    }
    .sample-strip .grid-container {
        grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    }
    .bench-table {
        font-size: 12px;
    }
    .bench-table th,
    .bench-table td {
        padding: 7px 4px;
    }
}
"""

APP_HEAD_CSS = """
<style>
@media (max-width: 768px) {
    html,
    body,
    gradio-app,
    .gradio-container,
    .gradio-container > .main,
    .gradio-container .wrap,
    .gradio-container .contain {
        width: 100% !important;
        max-width: 100% !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
        box-sizing: border-box !important;
    }
    .gradio-container {
        padding: 8px 10px 24px !important;
        overflow-x: hidden !important;
    }
    .control-bar .block:has(.slider_input_container),
    .control-bar .form:has(.slider_input_container),
    .control-bar .wrap:has(.slider_input_container),
    .slider_input_container {
        overflow: visible !important;
        height: auto !important;
        min-height: 0 !important;
    }
}
</style>
"""


def _build_header_html(loader: ModelLoader | None = None) -> str:
    return (
        '<header class="app-header">'
        '  <h1 class="app-title">CelebA Face Generation</h1>'
        '  <p class="app-subtitle">VAE · DCGAN · SmallDDPM</p>'
        '</header>'
    )


def build_app(loader: ModelLoader | None = None, preload_defaults: bool = True) -> gr.Blocks:
    """Khởi tạo giao diện Gradio 5 tab theo kiến trúc module với hàng đợi bảo vệ VRAM."""
    loader = loader or get_model_loader()

    with gr.Blocks(title="CelebA Face Generation") as demo:
        gr.HTML(_build_header_html(loader))

        with gr.Tabs():
            with gr.Tab("So sánh"):
                build_compare_tab(loader, preload=preload_defaults)
            with gr.Tab("DDPM"):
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

    demo = build_app(preload_defaults=True)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        max_file_size="15mb",
        theme=APP_THEME,
        css=APP_CSS,
        head=APP_HEAD_CSS,
    )


if __name__ == "__main__":
    main()
