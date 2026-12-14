"""
demo/tab_dcgan.py - Tab 4 (Khoa): DCGAN Studio, an toàn đa người dùng.

Bốn tab con:
  1. Sinh mẫu        : epoch 25, đo thời gian trực tiếp (khung của Dương, giữ nguyên).
  2. Truncation      : thanh trượt ψ, thu hẹp z' = ψ·z, đánh đổi độ nét <-> độ đa dạng.
  3. Latent walk     : nội suy z_A -> z_B bằng SLERP hoặc tuyến tính, ghi ‖z‖ từng khung.
  4. Tiến hoá epoch  : cùng một z đưa qua checkpoint epoch 15 -> 20 -> 25.

Tuân thủ quy chuẩn bàn giao: mọi sự kiện chạy model gắn concurrency_id="gpu_queue";
handler bọc @torch.inference_mode(); seed qua sanitize_seed + torch.Generator cục bộ;
trả PIL.Image trong RAM; checkpoint epoch 15/20 nạp lười qua loader.get_dcgan(path) (có cache).

Xuất hình 300 DPI cho mục Bonus của báo cáo (chạy từ thư mục gốc repo):
    python -m demo.tab_dcgan --export-figure outputs/figures/fig_bonus_dcgan.png
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from PIL import Image
import torch

from demo.model_loader import PROJECT_ROOT, ModelLoader, make_grid_pil, sanitize_seed, timed_run

EPOCH_CKPTS = {
    15: "outputs/checkpoints/dcgan_celeba_epoch015.pt",
    20: "outputs/checkpoints/dcgan_celeba_epoch020.pt",
    25: "outputs/checkpoints/dcgan_celeba_epoch025.pt",
}
MAX_IMAGES = 8
PSI_MIN = 0.6  # thực nghiệm: ψ ≤ 0.5 làm ảnh sụp thành mảng xám (xem hình Bonus)
GPU_EVENT = dict(concurrency_id="gpu_queue", concurrency_limit=1)


# ---------------------------------------------------------------------------
# Thuật toán (không phụ thuộc Gradio)
# ---------------------------------------------------------------------------
def sample_z(n: int, nz: int, seed: Any, device: torch.device) -> torch.Tensor:
    """z ~ N(0, I) tái lập được bằng Generator cục bộ (không đụng seed toàn cục)."""
    gen = torch.Generator(device=device).manual_seed(sanitize_seed(seed))
    return torch.randn(n, nz, generator=gen, device=device)


def truncate_z(z: torch.Tensor, psi: float) -> torch.Tensor:
    """
    Truncation trick trên không gian z: z' = ψ·z, kéo z về trung bình 0 của N(0, I).
    Giữ nguyên "danh tính" từng z nên kéo thanh trượt thấy cùng khuôn mặt biến đổi.
    ψ = 1 là không cắt; ψ > 1 là nới rộng (đa dạng, tương phản mạnh, dễ méo hơn).
    DCGAN không có mạng ánh xạ như StyleGAN, nên ψ quá nhỏ đưa ‖z‖ ra khỏi vùng ≈ √nz
    mà G từng thấy khi train và ảnh sụp thành mảng xám.
    """
    return z * psi


def interpolate_z(z1: torch.Tensor, z2: torch.Tensor, steps: int, method: str = "slerp") -> torch.Tensor:
    """
    Trả về (steps, nz) đi từ z1 tới z2.
    Nội suy tuyến tính (như DCGAN.interpolate) làm ‖z‖ ở giữa co lại, ví dụ từ ~10 còn ~7.5
    với nz=100. SLERP đi trên mặt cầu nên giữ ‖z‖ ổn định.
    """
    ts = torch.linspace(0, 1, steps, device=z1.device)[:, None]
    if method == "linear":
        return (1 - ts) * z1 + ts * z2
    if method != "slerp":
        raise ValueError(f"method phải là 'slerp' hoặc 'linear', nhận {method!r}")
    omega = torch.acos(torch.dot(z1 / z1.norm(), z2 / z2.norm()).clamp(-1.0, 1.0))
    if torch.sin(omega).abs() < 1e-6:  # gần song song: SLERP suy biến về tuyến tính
        return (1 - ts) * z1 + ts * z2
    return (torch.sin((1 - ts) * omega) * z1 + torch.sin(ts * omega) * z2) / torch.sin(omega)


def load_epoch_fids() -> Dict[int, float]:
    """FID từng epoch từ outputs/eval_dcgan_epoch0XX_celeba.json, nếu có."""
    fids = {}
    for epoch in EPOCH_CKPTS:
        path = PROJECT_ROOT / "outputs" / f"eval_dcgan_epoch{epoch:03d}_celeba.json"
        if path.is_file():
            with open(path, encoding="utf-8") as f:
                fids[epoch] = json.load(f).get("FID")
    return fids


def _sub(text: str) -> str:
    return f'<div class="card-sub">{text}</div>'


def _random_seed() -> int:
    return random.randint(0, 99_999)


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_dcgan_basic(
    num_images: int,
    seed: Any,
    loader: ModelLoader,
) -> Tuple[Image.Image, str]:
    """Sinh mẫu cơ bản từ checkpoint DCGAN (epoch 25) bằng Generator cục bộ."""
    num_images = max(1, min(4 if num_images is None else int(float(num_images)), 8))
    seed_int = sanitize_seed(seed)
    nrow = 2 if num_images <= 4 else 4
    dcgan = loader.get_dcgan()
    was_training = dcgan.generator.training
    try:
        dcgan.generator.eval()
        gen = torch.Generator(device=loader.device).manual_seed(seed_int)
        imgs, elapsed_ms = timed_run(
            lambda: dcgan.generator(torch.randn(num_images, dcgan.nz, device=loader.device, generator=gen)),
            loader.device,
        )
    finally:
        dcgan.generator.train(was_training)

    metrics = loader.get_eval_metrics().get("dcgan", {})
    fid = metrics.get("FID", "N/A")
    lpips = (metrics.get("diversity") or {}).get("pairwise_lpips", "N/A")
    fid_str = f"{fid:.2f}" if isinstance(fid, (int, float)) else str(fid)
    lp_str = f"{lpips:.3f}" if isinstance(lpips, (int, float)) else str(lpips)
    info_md = (
        f"FID {fid_str} · LPIPS {lp_str} · {elapsed_ms / 1000.0:.2f}s ({elapsed_ms:.1f} ms / {num_images} ảnh)"
    )
    return make_grid_pil(imgs, nrow=nrow, padding=3, scale_factor=3, pad_value=0.98), info_md


@torch.inference_mode()
def run_truncation(psi: float, seed: Any, loader: ModelLoader) -> Tuple[Image.Image, str]:
    dcgan = loader.get_dcgan()
    psi = float(min(max(0.8 if psi is None else float(psi), PSI_MIN), 1.5))
    z = truncate_z(sample_z(MAX_IMAGES, dcgan.nz, seed, loader.device), psi)
    info = (f"ψ = {psi:.1f} · ‖z‖ trung bình {z.norm(dim=1).mean().item():.1f} "
            f"(khi train ‖z‖ ≈ {dcgan.nz ** 0.5:.0f}) · seed {sanitize_seed(seed)}")
    return make_grid_pil(dcgan.generator(z), nrow=4), _sub(info)


@torch.inference_mode()
def run_walk(seed_a: Any, seed_b: Any, steps: int, method: str,
             loader: ModelLoader) -> Tuple[Image.Image, str]:
    dcgan = loader.get_dcgan()
    seed_a, seed_b = sanitize_seed(seed_a), sanitize_seed(seed_b)
    if seed_a == seed_b:
        gr.Warning("Seed A và Seed B đang trùng nhau, hãy đổi một seed để thấy nội suy.")
    steps = max(2, min(8 if steps is None else int(float(steps)), MAX_IMAGES))
    z1 = sample_z(1, dcgan.nz, seed_a, loader.device)[0]
    z2 = sample_z(1, dcgan.nz, seed_b, loader.device)[0]
    zs = interpolate_z(z1, z2, steps, method)
    norms = " · ".join(f"{v:.1f}" for v in zs.norm(dim=1).tolist())
    info = (f"{'SLERP' if method == 'slerp' else 'Tuyến tính'} · seed {seed_a} → {seed_b} "
            f"(trái → phải, trên → dưới) · ‖z‖ từng khung: {norms}")
    return make_grid_pil(dcgan.generator(zs), nrow=4), _sub(info)


@torch.inference_mode()
def run_progression(seed: Any, n_faces: int, loader: ModelLoader) -> Tuple[Image.Image, str]:
    n_faces = max(1, min(2 if n_faces is None else int(float(n_faces)), MAX_IMAGES // len(EPOCH_CKPTS)))
    models = {}
    for epoch, path in EPOCH_CKPTS.items():
        try:
            models[epoch] = loader.get_dcgan(path)  # nạp lười lần đầu, các lần sau lấy từ cache
        except FileNotFoundError:
            continue
    if not models:
        gr.Warning("Chưa có checkpoint DCGAN epoch 15/20/25 trong outputs/checkpoints/.")
        return None, ""
    missing = [e for e in EPOCH_CKPTS if e not in models]
    if missing:
        gr.Warning("Thiếu checkpoint epoch " + ", ".join(map(str, missing)) + " trong outputs/checkpoints/.")

    fids = load_epoch_fids()
    epochs = sorted(models)
    z = sample_z(n_faces, models[epochs[0]].nz, seed, loader.device)
    per_epoch = torch.stack([models[e].generator(z) for e in epochs], dim=1)  # (n_faces, n_epochs, 3, H, W)
    grid = make_grid_pil(per_epoch.flatten(0, 1), nrow=len(epochs))
    cols = " · ".join(f"epoch {e}" + (f" (FID {fids[e]:.2f})" if fids.get(e) is not None else "") for e in epochs)
    return grid, _sub(f"Cột trái → phải: {cols}. Mỗi hàng là cùng một z (seed {sanitize_seed(seed)}). "
                      "FID tính trên 2.000 mẫu.")


# ---------------------------------------------------------------------------
# Giao diện
# ---------------------------------------------------------------------------
def _clean_image() -> gr.Image:
    return gr.Image(type="pil", show_label=False, buttons=[], container=False,
                    interactive=False, elem_classes=["clean-img"])


def _seed_box(label: str = "Seed", value: int = 42) -> gr.Number:
    return gr.Number(value=value, precision=0, label=label, show_label=True, container=True, scale=2)


def _random_btn() -> gr.Button:
    return gr.Button("Ngẫu nhiên", variant="secondary", scale=1, min_width=108, elem_classes=["secondary-btn"])


def build_dcgan_tab(loader: ModelLoader) -> None:
    """Dựng Tab DCGAN; app.py gọi bên trong `with gr.Tab("DCGAN")`.

    Dùng nút chuyển chế độ (mode-switch) thay cho tab con: trên màn hình 390 px,
    4 tab con sẽ bị Gradio gom vào nút "⋯" và người quét QR khó thấy.
    """
    modes = ["Sinh mẫu", "Truncation", "Nội suy", "Epoch"]
    mode = gr.Radio(choices=modes, value=modes[0], show_label=False, container=False,
                    elem_classes=["mode-switch"])
    sections = []

    with gr.Column():
        # 1 ------------------------------------------------------------------
        with gr.Column(visible=True) as sec:
            sections.append(sec)
            with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                num_images = gr.Radio(choices=[4, 8], value=4, label="Số ảnh", show_label=True,
                                      container=True, scale=2)
                seed = _seed_box()
                gen_btn = gr.Button("Sinh mẫu DCGAN", variant="primary", scale=2, min_width=120)
            with gr.Column(elem_classes=["mono-card"]):
                gr.HTML('<div class="card-title">DCGAN (Epoch 25)</div>')
                dcgan_grid = _clean_image()
                dcgan_info = gr.Markdown()
            gen_btn.click(fn=lambda n, s: run_dcgan_basic(n, s, loader), inputs=[num_images, seed],
                          outputs=[dcgan_grid, dcgan_info], **GPU_EVENT)

        # 2 ------------------------------------------------------------------
        with gr.Column(visible=False) as sec:
            sections.append(sec)
            with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                psi = gr.Slider(PSI_MIN, 1.5, value=0.8, step=0.1, label="ψ", scale=3, min_width=150)
                trunc_seed = _seed_box()
                trunc_rand = _random_btn()
                trunc_btn = gr.Button("Sinh 8 ảnh", variant="primary", scale=2, min_width=108)
            with gr.Column(elem_classes=["mono-card"]):
                gr.HTML('<div class="card-title">Truncation trick · z\' = ψ·z</div>')
                trunc_img = _clean_image()
                trunc_info = gr.HTML(_sub("ψ = 1 là ảnh gốc. ψ &lt; 1: mặt nhạt, \"trung bình\" hơn. "
                                          "ψ &gt; 1: màu đậm, tương phản mạnh, dễ méo."))
            trunc_inputs = [psi, trunc_seed]
            trunc_fn = lambda p, s: run_truncation(p, s, loader)  # noqa: E731
            trunc_btn.click(fn=trunc_fn, inputs=trunc_inputs, outputs=[trunc_img, trunc_info], **GPU_EVENT)
            psi.release(fn=trunc_fn, inputs=trunc_inputs, outputs=[trunc_img, trunc_info], **GPU_EVENT)
            trunc_rand.click(fn=_random_seed, inputs=None, outputs=trunc_seed).then(
                fn=trunc_fn, inputs=trunc_inputs, outputs=[trunc_img, trunc_info], **GPU_EVENT)

        # 3 ------------------------------------------------------------------
        with gr.Column(visible=False) as sec:
            sections.append(sec)
            with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                seed_a = _seed_box("Seed A", 7)
                seed_b = _seed_box("Seed B", 123)
                walk_rand = _random_btn()
            with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                method = gr.Radio(choices=[("SLERP", "slerp"), ("Tuyến tính", "linear")], value="slerp",
                                  label="Nội suy", show_label=True, container=True, scale=2)
                steps = gr.Slider(5, MAX_IMAGES, value=8, step=1, label="Số khung", scale=2, min_width=130)
                walk_btn = gr.Button("Nội suy A → B", variant="primary", scale=2, min_width=108)
            with gr.Column(elem_classes=["mono-card"]):
                gr.HTML('<div class="card-title">Latent walk A → B</div>')
                walk_img = _clean_image()
                walk_info = gr.HTML(_sub("SLERP đi trên mặt cầu nên giữ ‖z‖; tuyến tính làm ‖z‖ co lại ở giữa dải."))
            walk_inputs = [seed_a, seed_b, steps, method]
            walk_fn = lambda a, b, k, m: run_walk(a, b, k, m, loader)  # noqa: E731
            walk_btn.click(fn=walk_fn, inputs=walk_inputs, outputs=[walk_img, walk_info], **GPU_EVENT)
            walk_rand.click(fn=lambda: (_random_seed(), _random_seed()), inputs=None,
                            outputs=[seed_a, seed_b]).then(
                fn=walk_fn, inputs=walk_inputs, outputs=[walk_img, walk_info], **GPU_EVENT)

        # 4 ------------------------------------------------------------------
        with gr.Column(visible=False) as sec:
            sections.append(sec)
            with gr.Row(equal_height=False, elem_classes=["control-bar"]):
                n_faces = gr.Radio(choices=[1, 2], value=2, label="Số khuôn mặt", show_label=True,
                                   container=True, scale=2)
                prog_seed = _seed_box()
                prog_rand = _random_btn()
                prog_btn = gr.Button("So sánh 15 → 20 → 25", variant="primary", scale=2, min_width=120)
            with gr.Column(elem_classes=["mono-card"]):
                gr.HTML('<div class="card-title">Cùng một z qua epoch 15 → 20 → 25</div>')
                prog_img = _clean_image()
                prog_info = gr.HTML(_sub("Lần bấm đầu tiên nạp thêm checkpoint epoch 15 và 20 (vài giây)."))
            prog_inputs = [prog_seed, n_faces]
            prog_fn = lambda s, n: run_progression(s, n, loader)  # noqa: E731
            prog_btn.click(fn=prog_fn, inputs=prog_inputs, outputs=[prog_img, prog_info], **GPU_EVENT)
            prog_rand.click(fn=_random_seed, inputs=None, outputs=prog_seed).then(
                fn=prog_fn, inputs=prog_inputs, outputs=[prog_img, prog_info], **GPU_EVENT)

    mode.change(fn=lambda m: [gr.update(visible=(m == name)) for name in modes],
                inputs=mode, outputs=sections, queue=False)


# ---------------------------------------------------------------------------
# Hình 300 DPI cho mục Bonus của báo cáo
# ---------------------------------------------------------------------------
@torch.inference_mode()
def export_report_figure(loader: ModelLoader, out_path: str, seeds: Optional[List[int]] = None,
                         walk_seeds=(7, 123), steps: int = 8) -> str:
    """
    Xuất hình Bonus DCGAN (300 DPI) gồm 3 phần:
      (a) Truncation trick (ψ ∈ [0.3..1.5], thấy rõ sụp đổ ở ψ ≤ 0.5)
      (b) Latent walk SLERP vs Tuyến tính kèm chuẩn ‖z‖ từng khung
      (c) Tiến hóa cùng một z qua Epoch 15 -> 20 -> 25 (kèm FID từng epoch)
    """
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = seeds or [42, 2024, 31415]
    psis = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5]
    dcgan = loader.get_dcgan()
    g, nz, device = dcgan.generator, dcgan.nz, loader.device

    def tile(x):
        return ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()

    fig = plt.figure(figsize=(12.2, 11.2))
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=[len(seeds), 2.35, 2.55], hspace=0.10)

    # (a) Truncation trick
    ax = top.subplots(len(seeds), len(psis))
    top.subplots_adjust(top=0.86)
    top.suptitle("(a) Truncation trick (thu hẹp z' = ψ·z) — cùng một z trên mỗi hàng",
                 fontsize=12, fontweight="bold", y=0.98)
    for r, s in enumerate(seeds):
        z = sample_z(1, nz, s, device)
        imgs = g(torch.cat([truncate_z(z, p) for p in psis]))
        for c, p in enumerate(psis):
            ax[r, c].imshow(tile(imgs[c]))
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(f"ψ = {p}" + (" (gốc)" if p == 1.0 else ""), fontsize=10)
        ax[r, 0].set_ylabel(f"seed {s}", fontsize=9)

    # (b) Latent walk: SLERP vs Tuyến tính
    ax = middle.subplots(2, steps)
    middle.subplots_adjust(top=0.84)
    middle.suptitle(f"(b) Latent walk seed {walk_seeds[0]} → seed {walk_seeds[1]} (SLERP vs Tuyến tính)",
                    fontsize=12, fontweight="bold", y=0.98)
    z1 = sample_z(1, nz, walk_seeds[0], device)[0]
    z2 = sample_z(1, nz, walk_seeds[1], device)[0]
    for r, method in enumerate(["slerp", "linear"]):
        zs = interpolate_z(z1, z2, steps, method)
        imgs = g(zs)
        for c in range(steps):
            ax[r, c].imshow(tile(imgs[c]))
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            ax[r, c].set_xlabel(f"‖z‖={zs[c].norm().item():.1f}", fontsize=8)
        ax[r, 0].set_ylabel("SLERP" if method == "slerp" else "Tuyến tính", fontsize=10)

    # (c) Tiến hóa qua Epoch 15 -> 20 -> 25
    prog_epochs = sorted(EPOCH_CKPTS)
    prog_models = {}
    for ep in prog_epochs:
        try:
            prog_models[ep] = loader.get_dcgan(EPOCH_CKPTS[ep])
        except FileNotFoundError:
            continue
    fids = load_epoch_fids()
    pair_seeds = [(42, 7), (2024, 123)]  # 2 hàng × 2 cặp = 4 khuôn mặt qua 3 epoch -> 2 hàng × 6 cột
    n_ep = len(prog_models)
    ax = bottom.subplots(len(pair_seeds), max(1, n_ep * 2))
    bottom.subplots_adjust(top=0.76)
    bottom.suptitle("(c) Tiến hóa cùng vector z qua các mốc huấn luyện (Epoch 15 → 20 → 25)",
                    fontsize=12, fontweight="bold", y=0.98)
    if prog_models:
        eps_avail = sorted(prog_models)
        for r, (sa, sb) in enumerate(pair_seeds):
            for p_idx, s_val in enumerate((sa, sb)):
                z_pair = sample_z(1, prog_models[eps_avail[0]].nz, s_val, device)
                for c_ep, ep in enumerate(eps_avail):
                    col = p_idx * n_ep + c_ep
                    img_ep = prog_models[ep].generator(z_pair)[0]
                    ax[r, col].imshow(tile(img_ep))
                    ax[r, col].set_xticks([])
                    ax[r, col].set_yticks([])
                    if r == 0:
                        fid_str = f"\n(FID {fids[ep]:.2f})" if fids.get(ep) is not None else ""
                        ax[r, col].set_title(f"Ep {ep}{fid_str}", fontsize=9.2)
                    ax[r, col].set_xlabel(f"seed {s_val}", fontsize=8)
        ax[0, 0].set_ylabel("Nhóm A", fontsize=9.5)
        ax[1, 0].set_ylabel("Nhóm B", fontsize=9.5)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xuất hình Bonus DCGAN (300 DPI)")
    parser.add_argument("--export-figure", default="outputs/figures/fig_bonus_dcgan.png")
    args = parser.parse_args()
    print("[+] Đã lưu:", export_report_figure(ModelLoader(), args.export_figure))