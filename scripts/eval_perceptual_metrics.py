"""
scripts/eval_perceptual_metrics.py - Đo các chỉ số bám sát cảm nhận mắt người:
  1. CMMD (CLIP Maximum Mean Discrepancy, Jayasumana et al., CVPR 2024) với RBF kernel (sigma=10.0, scale=1000).
  2. CLIP-IQA (zero-shot cosine similarity giữa prompt tích cực và tiêu cực trên CLIP).

Chạy:
    py -3.14 scripts/eval_perceptual_metrics.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataloader import denormalize, get_dataloaders
from models.dcgan import DCGAN
from models.ddpm import SmallDDPM
from models.vae import VAE
from utils.logger import load_checkpoint, set_seed

POS_PROMPT = "a high quality, sharp, realistic photo of a human face"
NEG_PROMPT = "a blurry, distorted, low quality, artificial face"

EXISTING_FID_FILES = {
    "vae": "outputs/eval_vae_celeba.json",
    "dcgan_ep25": "outputs/eval_dcgan_celeba.json",
    "ddpm_ddim100_eta1": "outputs/eval_ddpm_ddim100_eta1_celeba.json",
    "ddpm_ddim50_eta0": "outputs/eval_ddpm_ddim50_celeba.json",
    "ddpm_500": "outputs/eval_ddpm_celeba.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đo CMMD và CLIP-IQA trên CelebA Test (seed cố định)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--clip-model", type=str, default="openai/clip-vit-large-patch14-336")
    parser.add_argument(
        "--include-ddpm500",
        action="store_true",
        help="Chạy thêm DDPM-500 đầy đủ (mất ~10.5 phút cho 2,000 ảnh trên RTX 5060 Ti)",
    )
    return parser.parse_args()


def _tensors_to_pil_list(imgs: torch.Tensor) -> List[Image.Image]:
    imgs_01 = denormalize(imgs.detach().float().cpu(), clamp=True)
    arr = (imgs_01.permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]


def _load_clip_backend(model_name: str, device: torch.device):
    from transformers import CLIPModel, CLIPProcessor

    candidates = [model_name]
    if model_name != "openai/clip-vit-base-patch32":
        candidates.append("openai/clip-vit-base-patch32")

    last_err: Exception | None = None
    for cand in candidates:
        try:
            print(f"[*] Đang tải CLIP model: {cand} ...")
            processor = CLIPProcessor.from_pretrained(cand)
            model = CLIPModel.from_pretrained(cand).to(device)
            model.eval()
            print(f"[+] Đã nạp CLIP model thành công: {cand}")
            return cand, model, processor
        except Exception as exc:
            last_err = exc
            print(f"[!] Không tải được {cand}: {exc}")

    raise RuntimeError(f"Không thể tải bất kỳ CLIP model nào: {last_err}")


def _extract_projected_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    if isinstance(out, (tuple, list)) and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Không trích xuất được tensor từ output CLIP: {type(out)}")


@torch.no_grad()
def encode_clip_texts(model: Any, processor: Any, prompts: List[str], device: torch.device) -> torch.Tensor:
    inputs = processor(text=prompts, padding=True, truncation=True, return_tensors="pt").to(device)
    if hasattr(model, "text_model") and hasattr(model, "text_projection"):
        text_out = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        embeds = model.text_projection(text_out.pooler_output)
    else:
        embeds = _extract_projected_tensor(model.get_text_features(**inputs))
    assert embeds.ndim == 2, f"Expected 2D text embeddings, got {tuple(embeds.shape)}"
    return embeds.float().cpu()


@torch.no_grad()
def encode_clip_images(
    model: Any,
    processor: Any,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Trích xuất CLIP image embeddings CHƯA chuẩn hóa L2 (CPU float32)."""
    feats: List[torch.Tensor] = []
    for start in range(0, images.shape[0], batch_size):
        pil_batch = _tensors_to_pil_list(images[start : start + batch_size])
        inputs = processor(images=pil_batch, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        if hasattr(model, "vision_model") and hasattr(model, "visual_projection"):
            vis_out = model.vision_model(pixel_values=pixel_values)
            embeds = model.visual_projection(vis_out.pooler_output)
        else:
            embeds = _extract_projected_tensor(model.get_image_features(pixel_values=pixel_values))
        assert embeds.ndim == 2, f"Expected 2D image embeddings, got {tuple(embeds.shape)}"
        feats.append(embeds.float().cpu())
    return torch.cat(feats, dim=0)


def compute_cmmd(
    real_embeds: torch.Tensor,
    fake_embeds: torch.Tensor,
    sigma: float = 10.0,
    scale: float = 1000.0,
) -> float:
    """
    Tính CMMD (Jayasumana et al., CVPR 2024) bằng unbiased MMD^2 U-statistic
    với RBF kernel (sigma=10.0, scale=1000) trên CLIP image embeddings đã chuẩn hóa L2.
    """
    x = F.normalize(real_embeds.to(dtype=torch.float64), p=2, dim=-1)
    y = F.normalize(fake_embeds.to(dtype=torch.float64), p=2, dim=-1)
    m, n = x.shape[0], y.shape[0]
    if m < 2 or n < 2:
        raise ValueError("Cần ít nhất 2 mẫu mỗi tập để tính unbiased MMD^2.")

    gamma = 1.0 / (2.0 * (sigma ** 2))
    x_sq = (x ** 2).sum(dim=1, keepdim=True)
    y_sq = (y ** 2).sum(dim=1, keepdim=True)

    d_xx = (x_sq + x_sq.T - 2.0 * (x @ x.T)).clamp_min(0.0)
    d_yy = (y_sq + y_sq.T - 2.0 * (y @ y.T)).clamp_min(0.0)
    d_xy = (x_sq + y_sq.T - 2.0 * (x @ y.T)).clamp_min(0.0)

    k_xx = torch.exp(-gamma * d_xx)
    k_yy = torch.exp(-gamma * d_yy)
    k_xy = torch.exp(-gamma * d_xy)

    mmd2 = (
        (k_xx.sum() - m) / (m * (m - 1))
        + (k_yy.sum() - n) / (n * (n - 1))
        - 2.0 * k_xy.mean()
    )
    return float((scale * mmd2).item())


def compute_clip_iqa(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính CLIP-IQA từng ảnh (0..1) dựa trên softmax cosine similarity giữa
    prompt tích cực và prompt tiêu cực.
    """
    img_norm = F.normalize(image_embeds.float(), p=2, dim=-1)
    txt_norm = F.normalize(text_embeds.float(), p=2, dim=-1)
    assert img_norm.shape[1] == txt_norm.shape[1], (
        f"Image dim {img_norm.shape[1]} != Text dim {txt_norm.shape[1]}"
    )
    cos_sim = img_norm @ txt_norm.T  # (N, 2): [cos_pos, cos_neg]
    logits = logit_scale * cos_sim
    probs = torch.softmax(logits, dim=-1)[:, 0]
    margin = cos_sim[:, 0] - cos_sim[:, 1]
    return probs.numpy(), margin.numpy()


def _load_existing_fid(model_key: str) -> float | None:
    rel = EXISTING_FID_FILES.get(model_key)
    if not rel:
        return None
    p = PROJECT_ROOT / rel
    if not p.is_file():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f).get("FID")


@torch.no_grad()
def _generate_samples(
    sample_fn,
    num_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Tuple[torch.Tensor, float]:
    set_seed(seed)
    chunks: List[torch.Tensor] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    done = 0
    while done < num_samples:
        cur_bs = min(batch_size, num_samples - done)
        chunks.append(sample_fn(cur_bs, device).detach().cpu())
        done += cur_bs
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return torch.cat(chunks, dim=0)[:num_samples], elapsed


def _configure_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_fid_vs_human_metrics(summary: Dict[str, Any], out_path: Path) -> None:
    _configure_plot_style()
    order = ["vae", "dcgan_ep25", "ddpm_ddim50_eta0", "ddpm_ddim100_eta1"]
    if "ddpm_500" in summary["models"]:
        order.append("ddpm_500")

    label_map = {
        "vae": "VAE\n(z=128)",
        "dcgan_ep25": "DCGAN\n(Ep 25)",
        "ddpm_ddim50_eta0": "DDIM-50\n(η=0, ODE)",
        "ddpm_ddim100_eta1": "DDIM-100\n(η=1, SDE)",
        "ddpm_500": "DDPM-500\n(EMA)",
    }
    colors = {
        "vae": "#64748B",
        "dcgan_ep25": "#2563EB",
        "ddpm_ddim50_eta0": "#D97706",
        "ddpm_ddim100_eta1": "#059669",
        "ddpm_500": "#0F766E",
    }

    labels = [label_map[k] for k in order]
    bar_colors = [colors[k] for k in order]
    fids = [summary["models"][k]["FID"] or 0.0 for k in order]
    cmmds = [summary["models"][k]["CMMD"] for k in order]
    iqa_means = [summary["models"][k]["clip_iqa_mean"] for k in order]
    iqa_stds = [summary["models"][k]["clip_iqa_std"] for k in order]
    real_iqa = summary["real_celeba"]["clip_iqa_mean"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2), dpi=300)
    x = np.arange(len(order))

    # Panel (a): FID
    bars1 = axes[0].bar(x, fids, color=bar_colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    axes[0].set_title("(a) FID (↓ tốt hơn)")
    axes[0].set_ylabel("FID (InceptionV3, 2,000 mẫu)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, max(fids) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars1, fids):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + max(fids) * 0.025, f"{val:.2f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")

    # Panel (b): CMMD
    bars2 = axes[1].bar(x, cmmds, color=bar_colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    axes[1].set_title("(b) CMMD — CLIP MMD (↓ tốt hơn)")
    axes[1].set_ylabel("CMMD (RBF σ=10, ×1000)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, max(cmmds) * 1.20)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars2, cmmds):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(cmmds) * 0.025, f"{val:.3f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")

    # Panel (c): CLIP-IQA
    bars3 = axes[2].bar(
        x, iqa_means, yerr=iqa_stds, capsize=4,
        color=bar_colors, width=0.58, edgecolor="#1E293B", linewidth=0.7,
        error_kw=dict(ecolor="#334155", lw=1.0),
    )
    axes[2].axhline(real_iqa, color="#DC2626", linestyle="--", linewidth=1.4,
                    label=f"CelebA Real Upper Bound ({real_iqa:.3f})")
    axes[2].set_title("(c) CLIP-IQA (↑ tự nhiên & sắc nét)")
    axes[2].set_ylabel("CLIP-IQA Score [0, 1]")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(0, 1.12)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    for bar, val, sd in zip(bars3, iqa_means, iqa_stds):
        axes[2].text(bar.get_x() + bar.get_width() / 2, min(1.03, val + sd + 0.025), f"{val:.3f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    clip_short = summary["clip_model"].split("/")[-1]
    fig.suptitle(
        f"FID vs. Human-Aligned Metrics (CMMD & CLIP-IQA via {clip_short}, N={summary['num_samples']:,}, seed={summary['seed']})",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_metric_disagreement(
    dcgan_imgs: torch.Tensor,
    dcgan_scores: np.ndarray,
    ddpm_imgs: torch.Tensor,
    ddpm_scores: np.ndarray,
    out_path: Path,
) -> None:
    _configure_plot_style()
    n_cols = 8
    dc_order = np.argsort(dcgan_scores)
    dd_order = np.argsort(ddpm_scores)

    rows = [
        ("DCGAN (Ep 25)\nTop-8 CLIP-IQA", dcgan_imgs, dcgan_scores, dc_order[-n_cols:][::-1], "#059669"),
        ("DCGAN (Ep 25)\nBottom-8 CLIP-IQA", dcgan_imgs, dcgan_scores, dc_order[:n_cols], "#DC2626"),
        ("DDIM-100 (η=1, EMA)\nTop-8 CLIP-IQA", ddpm_imgs, ddpm_scores, dd_order[-n_cols:][::-1], "#059669"),
        ("DDIM-100 (η=1, EMA)\nBottom-8 CLIP-IQA", ddpm_imgs, ddpm_scores, dd_order[:n_cols], "#DC2626"),
    ]

    fig, axes = plt.subplots(4, n_cols, figsize=(13.6, 7.6), dpi=300)
    for r_idx, (row_title, imgs, scores, idxs, accent) in enumerate(rows):
        for c_idx, img_idx in enumerate(idxs):
            ax = axes[r_idx, c_idx]
            rgb = denormalize(imgs[int(img_idx)], clamp=True).permute(1, 2, 0).numpy()
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(accent if c_idx == 0 else "#CBD5E1")
                spine.set_linewidth(1.4 if c_idx == 0 else 0.7)
            ax.set_xlabel(f"IQA {scores[int(img_idx)]:.3f}", fontsize=8.3, color="#1E293B", labelpad=3)
            if c_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.2, fontweight="bold", color=accent, labelpad=8)

    fig.suptitle(
        "Qualitative Inspection of Metric Extremes: Highest vs. Lowest CLIP-IQA (DCGAN vs. SmallDDPM, N=2,000)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Thiết bị đánh giá: {device} | Seed: {args.seed} | Num samples: {args.num_samples}")

    # 1. Thu thập 2,000 ảnh thật CelebA Test
    _, _, test_loader = get_dataloaders("celeba", root="./data", batch_size=args.batch_size)
    real_chunks: List[torch.Tensor] = []
    collected = 0
    for x_real, _ in test_loader:
        real_chunks.append(x_real.cpu())
        collected += x_real.shape[0]
        if collected >= args.num_samples:
            break
    real_images = torch.cat(real_chunks, dim=0)[: args.num_samples]
    print(f"[+] Đã nạp {real_images.shape[0]} ảnh CelebA Test chuẩn hóa {tuple(real_images.shape[1:])}.")

    # 2. Nạp CLIP model & encode text prompts + real images
    clip_name, clip_model, clip_proc = _load_clip_backend(args.clip_model, device)
    text_embeds = encode_clip_texts(clip_model, clip_proc, [POS_PROMPT, NEG_PROMPT], device)
    real_embeds = encode_clip_images(clip_model, clip_proc, real_images, device, batch_size=64)
    real_iqa, real_margin = compute_clip_iqa(real_embeds, text_embeds)
    half = real_embeds.shape[0] // 2
    real_split_cmmd = compute_cmmd(real_embeds[:half], real_embeds[half : 2 * half])
    print(f"[+] Real CelebA: CLIP-IQA={real_iqa.mean():.4f}±{real_iqa.std():.4f}, Split CMMD={real_split_cmmd:.4f}")

    # 3. Chuẩn bị các mô hình từ checkpoint có sẵn (TUYỆT ĐỐI KHÔNG train)
    vae_ckpt = PROJECT_ROOT / "outputs/checkpoints/vae_celeba_best.pt"
    vae_cfg = torch.load(vae_ckpt, map_location="cpu", weights_only=False).get("config") or {}
    vae = VAE(in_channels=vae_cfg.get("in_channels", 3), latent_dim=vae_cfg.get("latent_dim", 128)).to(device)
    load_checkpoint(str(vae_ckpt), models={"vae": vae}, map_location=device, restore_rng=False)
    vae.eval()

    dcgan_ckpt = PROJECT_ROOT / "outputs/checkpoints/dcgan_celeba_last.pt"
    dcgan_cfg = torch.load(dcgan_ckpt, map_location="cpu", weights_only=False).get("config") or {}
    dcgan = DCGAN(
        nz=dcgan_cfg.get("nz", 100),
        ngf=dcgan_cfg.get("ngf", 64),
        ndf=dcgan_cfg.get("ndf", 64),
    ).to(device)
    load_checkpoint(str(dcgan_ckpt), models={"G": dcgan.generator}, map_location=device, restore_rng=False)
    dcgan.eval()

    ddpm_ckpt = PROJECT_ROOT / "outputs/checkpoints/ddpm_celeba_linear_best.pt"
    ddpm_state = torch.load(ddpm_ckpt, map_location="cpu", weights_only=False)
    ddpm_cfg = ddpm_state.get("config") or {}
    ddpm = SmallDDPM(
        in_channels=ddpm_cfg.get("in_channels", 3),
        image_size=ddpm_cfg.get("image_size", 64),
        base_channels=ddpm_cfg.get("base_channels", 64),
        timesteps=ddpm_cfg.get("timesteps", 500),
        schedule=ddpm_cfg.get("schedule", "linear"),
    ).to(device)
    load_checkpoint(str(ddpm_ckpt), models={"ema": ddpm}, map_location=device, restore_rng=False)
    ddpm.eval()

    specs = [
        ("vae", "VAE (Epoch 40, z=128)", str(vae_ckpt.relative_to(PROJECT_ROOT)),
         lambda n, dev: vae.sample(n, device=dev)),
        ("dcgan_ep25", "DCGAN (Epoch 25, last)", str(dcgan_ckpt.relative_to(PROJECT_ROOT)),
         lambda n, dev: dcgan.sample(n, device=dev)),
        ("ddpm_ddim100_eta1", "SmallDDPM (DDIM-100, η=1.0, EMA)", str(ddpm_ckpt.relative_to(PROJECT_ROOT)),
         lambda n, dev: ddpm.sample(n, device=dev, sampler="ddim", sample_steps=100, eta=1.0)),
        ("ddpm_ddim50_eta0", "SmallDDPM (DDIM-50, η=0.0, EMA)", str(ddpm_ckpt.relative_to(PROJECT_ROOT)),
         lambda n, dev: ddpm.sample(n, device=dev, sampler="ddim", sample_steps=50, eta=0.0)),
    ]
    if args.include_ddpm500:
        specs.append(
            ("ddpm_500", "SmallDDPM (DDPM-500, EMA)", str(ddpm_ckpt.relative_to(PROJECT_ROOT)),
             lambda n, dev: ddpm.sample(n, device=dev, sampler="ddpm"))
        )

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "num_samples": args.num_samples,
        "clip_model": clip_name,
        "cmmd_params": {"sigma": 10.0, "scale": 1000.0, "normalized_embeddings": True},
        "clip_iqa_prompts": {"positive": POS_PROMPT, "negative": NEG_PROMPT, "logit_scale": 100.0},
        "real_celeba": {
            "num_samples": int(real_images.shape[0]),
            "real_split_cmmd_1k_vs_1k": round(real_split_cmmd, 4),
            "clip_iqa_mean": round(float(real_iqa.mean()), 4),
            "clip_iqa_std": round(float(real_iqa.std()), 4),
            "clip_iqa_median": round(float(np.median(real_iqa)), 4),
            "clip_iqa_p10": round(float(np.percentile(real_iqa, 10)), 4),
            "clip_iqa_p90": round(float(np.percentile(real_iqa, 90)), 4),
            "cosine_margin_mean": round(float(real_margin.mean()), 5),
        },
        "models": {},
    }

    cached_for_grid: Dict[str, Tuple[torch.Tensor, np.ndarray]] = {}

    for key, label, ckpt_rel, fn in specs:
        print(f"\n[*] Đang sinh {args.num_samples} ảnh cho {label} ...")
        gen_imgs, gen_sec = _generate_samples(fn, args.num_samples, args.batch_size, device, args.seed)
        gen_embeds = encode_clip_images(clip_model, clip_proc, gen_imgs, device, batch_size=64)
        cmmd_val = compute_cmmd(real_embeds, gen_embeds, sigma=10.0, scale=1000.0)
        iqa_scores, iqa_margin = compute_clip_iqa(gen_embeds, text_embeds)
        fid_val = _load_existing_fid(key)

        summary["models"][key] = {
            "label": label,
            "checkpoint": ckpt_rel.replace("\\", "/"),
            "FID": fid_val,
            "CMMD": round(cmmd_val, 4),
            "clip_iqa_mean": round(float(iqa_scores.mean()), 4),
            "clip_iqa_std": round(float(iqa_scores.std()), 4),
            "clip_iqa_median": round(float(np.median(iqa_scores)), 4),
            "clip_iqa_p10": round(float(np.percentile(iqa_scores, 10)), 4),
            "clip_iqa_p90": round(float(np.percentile(iqa_scores, 90)), 4),
            "cosine_margin_mean": round(float(iqa_margin.mean()), 5),
            "generation_time_sec": round(gen_sec, 2),
        }
        print(
            f"[+] {label}: FID={fid_val} | CMMD={cmmd_val:.4f} | "
            f"CLIP-IQA={iqa_scores.mean():.4f}±{iqa_scores.std():.4f} | gen={gen_sec:.2f}s"
        )
        if key in ("dcgan_ep25", "ddpm_ddim100_eta1"):
            cached_for_grid[key] = (gen_imgs, iqa_scores)

    out_json = PROJECT_ROOT / "outputs/eval_perceptual_summary.json"
    os.makedirs(out_json.parent, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[+] Đã lưu JSON tổng hợp: {out_json}")

    fig1 = PROJECT_ROOT / "outputs/figures/fig_fid_vs_human_metrics.png"
    plot_fid_vs_human_metrics(summary, fig1)
    print(f"[+] Đã xuất biểu đồ đối chiếu: {fig1}")

    fig2 = PROJECT_ROOT / "outputs/figures/fig_metric_disagreement.png"
    dc_imgs, dc_iqa = cached_for_grid["dcgan_ep25"]
    dd_imgs, dd_iqa = cached_for_grid["ddpm_ddim100_eta1"]
    plot_metric_disagreement(dc_imgs, dc_iqa, dd_imgs, dd_iqa, fig2)
    print(f"[+] Đã xuất lưới phân tích metric disagreement: {fig2}")


if __name__ == "__main__":
    main()
