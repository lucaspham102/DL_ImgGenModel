"""
demo/model_loader.py - Nạp và cache các checkpoint đã chốt (VAE, DCGAN, DDPM)
trên CUDA/CPU cùng số liệu đánh giá JSON chuẩn và ảnh mẫu CelebA Test.
"""

from __future__ import annotations

import glob
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torchvision.utils as vutils

from data.dataloader import build_transform, denormalize
from models.dcgan import DCGAN
from models.ddpm import SmallDDPM
from models.vae import VAE
from utils.logger import load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATHS = {
    "vae": Path("outputs/checkpoints/vae_celeba_best.pt"),
    "dcgan": Path("outputs/checkpoints/dcgan_celeba_epoch025.pt"),
    "ddpm": Path("outputs/checkpoints/ddpm_celeba_linear_best.pt"),
}

EVAL_JSON_PATHS = {
    "vae": Path("outputs/eval_vae_celeba.json"),
    "dcgan": Path("outputs/eval_dcgan_celeba.json"),
    "ddpm": Path("outputs/eval_ddpm_celeba.json"),
    "ddpm_ddim100_eta1": Path("outputs/eval_ddpm_ddim100_eta1_celeba.json"),
    "ddpm_ddim50_eta1": Path("outputs/eval_ddpm_ddim50_eta1_celeba.json"),
    "ddpm_ddim50": Path("outputs/eval_ddpm_ddim50_celeba.json"),
    "ddpm_ddim50_noema": Path("outputs/eval_ddpm_ddim50_noema_celeba.json"),
}

# 8 ảnh chân dung chính diện từ CelebA Test (partition 2) đã kiểm tra trực quan
CURATED_TEST_FILENAMES = [
    "182641.jpg",
    "182644.jpg",
    "182646.jpg",
    "182651.jpg",
    "182655.jpg",
    "182659.jpg",
    "182660.jpg",
    "182661.jpg",
]


def _resolve_repo_path(rel_or_abs: Path | str) -> Path:
    path = Path(rel_or_abs)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def tensor_to_pil(x: torch.Tensor, upscale: Optional[int] = None) -> Image.Image:
    """Chuyển tensor ảnh (3, H, W) hoặc (1, 3, H, W) trong [-1, 1] sang PIL.Image RGB."""
    if x.dim() == 4:
        x = x[0]
    img_01 = denormalize(x.detach().float().cpu(), clamp=True)
    arr = (img_01.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    if upscale is not None and upscale > 0:
        pil = pil.resize((upscale, upscale), Image.Resampling.LANCZOS)
    return pil


def make_grid_pil(
    tensors: torch.Tensor,
    nrow: int,
    padding: int = 3,
    scale_factor: int = 3,
    pad_value: float = 0.98,
) -> Image.Image:
    """Ghép batch tensor (B, 3, H, W) trong [-1, 1] thành ảnh lưới PIL nền sáng sắc nét."""
    grid = vutils.make_grid(
        tensors.detach().float().cpu(),
        nrow=nrow,
        padding=padding,
        normalize=True,
        value_range=(-1.0, 1.0),
        pad_value=pad_value,
    )
    arr = (grid.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    if scale_factor > 1:
        pil = pil.resize(
            (pil.width * scale_factor, pil.height * scale_factor),
            Image.Resampling.LANCZOS,
        )
    return pil


def sanitize_seed(seed: Any, default: int = 42) -> int:
    """Chuẩn hóa seed đầu vào an toàn, tránh TypeError (None/rỗng) và OverflowError (> int32)."""
    if seed is None:
        return default
    if isinstance(seed, str) and not seed.strip():
        return default
    try:
        val = int(float(seed))
    except (TypeError, ValueError, OverflowError):
        return default
    return abs(val) % (2**31 - 1)


def prepare_portrait_preview(
    img: Image.Image,
    size: int = 320,
    max_input_side: int = 1024,
) -> Image.Image:
    """
    Xoay đúng chiều EXIF (iPhone/Android), thu gọn sớm ảnh >1024px để tiết kiệm RAM,
    ghép nền trắng #FFFFFF nếu có kênh alpha, rồi center-crop vuông và resize về (size, size).
    """
    transposed = ImageOps.exif_transpose(img)
    work = (transposed if transposed is not None else img).copy()
    if max(work.size) > max_input_side:
        work.thumbnail((max_input_side, max_input_side), Image.Resampling.LANCZOS)

    has_alpha = work.mode in ("RGBA", "LA") or (work.mode == "P" and "transparency" in work.info)
    if has_alpha:
        rgba = work.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
    else:
        rgb = work.convert("RGB")

    w, h = rgb.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = rgb.crop((left, top, left + side, top + side))
    resample = Image.Resampling.BOX if (side >= size and side % size == 0) else Image.Resampling.LANCZOS
    return cropped.resize((size, size), resample)


def preprocess_uploaded_image(img: Image.Image, image_size: int = 64) -> torch.Tensor:
    """
    Chuẩn hóa ảnh người dùng tải lên (EXIF transpose, thu gọn sớm, nền trắng RGBA,
    center-square-crop) về tensor (1, 3, image_size, image_size) trong [-1.0, 1.0].
    """
    resized = prepare_portrait_preview(img, size=image_size, max_input_side=1024)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor * 2.0 - 1.0


def timed_run(fn: Callable[[], Any], device: torch.device) -> Tuple[Any, float]:
    """Đo thời gian thực thi chính xác (ms) với torch.cuda.synchronize() khi dùng GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms


class ModelLoader:
    """Quản lý nạp lười (lazy-load) và cache các mô hình VAE, DCGAN, DDPM và metadata."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.device_name = torch.cuda.get_device_name(self.device)
        else:
            self.device_name = "CPU"

        self._vae: Optional[VAE] = None
        self._dcgan_cache: Dict[str, DCGAN] = {}
        self._ddpm_cache: Dict[bool, SmallDDPM] = {}
        self._eval_metrics: Optional[Dict[str, Dict[str, Any]]] = None
        self._test_samples: Optional[List[Dict[str, Any]]] = None
        self._eval_transform = build_transform("celeba", 64, rgb=True, is_train=False)
        self._test_image_paths: Optional[List[Path]] = None

    @torch.inference_mode()
    def _warmup_model(self, model_kind: str, model: Any) -> None:
        """Chạy 1 forward giả kích thước 1 để làm nóng CUDA kernel trước lần đo thời gian đầu tiên."""
        if model_kind == "vae":
            _ = model.decode(torch.zeros(1, model.latent_dim, device=self.device))
        elif model_kind == "dcgan":
            _ = model.generator(torch.zeros(1, model.nz, device=self.device))
        elif model_kind == "ddpm":
            _ = model.unet(
                torch.zeros(1, model.in_channels, model.image_size, model.image_size, device=self.device),
                torch.zeros(1, dtype=torch.long, device=self.device),
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def warmup(self) -> None:
        """Nạp và làm nóng cả 3 mô hình chính (VAE, DCGAN, SmallDDPM EMA)."""
        self.get_vae()
        self.get_dcgan()
        self.get_ddpm(use_ema=True)

    def get_vae(self) -> VAE:
        if self._vae is not None:
            return self._vae
        ckpt_path = _resolve_repo_path(CHECKPOINT_PATHS["vae"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint VAE: {ckpt_path}")
        with torch.inference_mode(False):
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = state.get("config") or {}
            model = VAE(
                in_channels=cfg.get("in_channels", 3),
                latent_dim=cfg.get("latent_dim", 128),
            ).to(self.device)
            load_checkpoint(str(ckpt_path), models={"vae": model}, map_location=self.device, restore_rng=False)
            model.eval()
        self._warmup_model("vae", model)
        self._vae = model
        return self._vae

    def get_dcgan(self, ckpt_rel_path: Optional[str] = None) -> DCGAN:
        rel_path = Path(ckpt_rel_path) if ckpt_rel_path else CHECKPOINT_PATHS["dcgan"]
        key = str(rel_path)
        if key in self._dcgan_cache:
            return self._dcgan_cache[key]
        ckpt_path = _resolve_repo_path(rel_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint DCGAN: {ckpt_path}")
        with torch.inference_mode(False):
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = state.get("config") or {}
            model = DCGAN(
                nz=cfg.get("nz", 100),
                ngf=cfg.get("ngf", 64),
                ndf=cfg.get("ndf", 64),
            ).to(self.device)
            load_checkpoint(str(ckpt_path), models={"G": model.generator}, map_location=self.device, restore_rng=False)
            model.eval()
        self._warmup_model("dcgan", model)
        self._dcgan_cache[key] = model
        return model

    def get_ddpm(self, use_ema: bool = True) -> SmallDDPM:
        use_ema = bool(use_ema)
        if use_ema in self._ddpm_cache:
            return self._ddpm_cache[use_ema]
        ckpt_path = _resolve_repo_path(CHECKPOINT_PATHS["ddpm"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint DDPM: {ckpt_path}")
        with torch.inference_mode(False):
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = state.get("config") or {}
            model = SmallDDPM(
                in_channels=cfg.get("in_channels", 3),
                image_size=cfg.get("image_size", 64),
                base_channels=cfg.get("base_channels", 64),
                timesteps=cfg.get("timesteps", 500),
                schedule=cfg.get("schedule", "linear"),
            ).to(self.device)
            saved_models = state.get("models") or {}
            model_key = "ema" if (use_ema and "ema" in saved_models) else "ddpm"
            load_checkpoint(str(ckpt_path), models={model_key: model}, map_location=self.device, restore_rng=False)
            model.eval()
        self._warmup_model("ddpm", model)
        self._ddpm_cache[use_ema] = model
        return self._ddpm_cache[use_ema]

    def get_param_counts(self) -> Dict[str, Dict[str, int]]:
        vae = self.get_vae()
        dcgan = self.get_dcgan()
        ddpm = self.get_ddpm(use_ema=True)
        return {
            "vae": {
                "total": sum(p.numel() for p in vae.parameters()),
                "generator": sum(p.numel() for p in vae.decoder.parameters()),
            },
            "dcgan": {
                "total": sum(p.numel() for p in dcgan.parameters()),
                "generator": sum(p.numel() for p in dcgan.generator.parameters()),
            },
            "ddpm": {
                "total": sum(p.numel() for p in ddpm.unet.parameters()),
                "generator": sum(p.numel() for p in ddpm.unet.parameters()),
            },
        }

    def get_eval_metrics(self) -> Dict[str, Dict[str, Any]]:
        if self._eval_metrics is not None:
            return self._eval_metrics
        metrics: Dict[str, Dict[str, Any]] = {}
        for key, rel_path in EVAL_JSON_PATHS.items():
            full_path = _resolve_repo_path(rel_path)
            if full_path.is_file():
                with open(full_path, "r", encoding="utf-8") as f:
                    metrics[key] = json.load(f)
        self._eval_metrics = metrics
        return self._eval_metrics

    def _get_test_image_paths(self) -> List[Path]:
        """Lấy và cache danh sách ảnh từ tập CelebA Test (hoặc img_align_celeba nếu chưa tách)."""
        if self._test_image_paths is not None:
            return self._test_image_paths

        paths: List[Path] = []
        test_dir = _resolve_repo_path("data/celeba/test")
        fallback_dir = _resolve_repo_path("data/celeba/img_align_celeba")
        if test_dir.is_dir():
            paths = [Path(p) for p in sorted(glob.glob(str(test_dir / "*.jpg")))]
        elif fallback_dir.is_dir():
            paths = [Path(p) for p in sorted(glob.glob(str(fallback_dir / "*.jpg")))]

        self._test_image_paths = paths
        return self._test_image_paths

    def get_real_celeba_batch(self, num_images: int, seed: int) -> torch.Tensor:
        """
        Lấy ngẫu nhiên có kiểm soát theo seed cục bộ `num_images` ảnh thật 64x64 trong [-1, 1]
        từ tập CelebA Test để làm thẻ Đối chứng ở Tab 1.
        """
        num_images = max(1, int(num_images))
        rng = random.Random(int(seed))
        paths = self._get_test_image_paths()

        tensors: List[torch.Tensor] = []
        if paths:
            if len(paths) >= num_images:
                chosen = rng.sample(paths, num_images)
            else:
                chosen = [rng.choice(paths) for _ in range(num_images)]
            for p in chosen:
                with Image.open(p) as im:
                    tensors.append(self._eval_transform(im.convert("RGB")))
            return torch.stack(tensors, dim=0)

        samples = self.get_celeba_test_samples()
        if len(samples) >= num_images:
            chosen_samples = rng.sample(samples, num_images)
        else:
            chosen_samples = [rng.choice(samples) for _ in range(num_images)]
        return torch.stack([s["tensor"] for s in chosen_samples], dim=0)

    def get_celeba_test_samples(self) -> List[Dict[str, Any]]:
        """
        Nạp 8 ảnh chân dung cố định từ tập CelebA Test (partition 2) với transform chuẩn 64x64 [-1, 1].
        """
        if self._test_samples is not None:
            return self._test_samples

        tf_eval = self._eval_transform
        test_dir = _resolve_repo_path("data/celeba/test")
        fallback_dir = _resolve_repo_path("data/celeba/img_align_celeba")

        chosen_paths: List[Path] = []
        for fname in CURATED_TEST_FILENAMES:
            p1 = test_dir / fname
            p2 = fallback_dir / fname
            if p1.is_file():
                chosen_paths.append(p1)
            elif p2.is_file():
                chosen_paths.append(p2)

        if not chosen_paths and test_dir.is_dir():
            chosen_paths = [Path(p) for p in sorted(glob.glob(str(test_dir / "*.jpg")))[:8]]

        samples: List[Dict[str, Any]] = []
        if chosen_paths:
            for idx, p in enumerate(chosen_paths, start=1):
                with Image.open(p) as im:
                    tensor = tf_eval(im.convert("RGB"))  # (3, 64, 64) trong [-1, 1]
                samples.append(
                    {
                        "id": p.name,
                        "label": f"CelebA Test #{idx} ({p.name})",
                        "tensor": tensor,
                        "pil_64": tensor_to_pil(tensor, upscale=None),
                        "pil_256": tensor_to_pil(tensor, upscale=256),
                        "pil_320": tensor_to_pil(tensor, upscale=320),
                    }
                )
        else:
            # Fallback an toàn nếu máy clone chưa tải thư mục data/celeba
            ddpm = self.get_ddpm(use_ema=True)
            gen_imgs, _ = ddpm.sample_with_trajectory(
                num_samples=4, device=self.device, sampler="ddim", sample_steps=50, eta=1.0, seed=42
            )
            for idx in range(gen_imgs.shape[0]):
                t_cpu = gen_imgs[idx].cpu()
                samples.append(
                    {
                        "id": f"fallback_{idx + 1}.png",
                        "label": f"Fallback Sample #{idx + 1}",
                        "tensor": t_cpu,
                        "pil_64": tensor_to_pil(t_cpu, upscale=None),
                        "pil_256": tensor_to_pil(t_cpu, upscale=256),
                        "pil_320": tensor_to_pil(t_cpu, upscale=320),
                    }
                )

        self._test_samples = samples
        return self._test_samples


_DEFAULT_LOADER: Optional[ModelLoader] = None


def get_model_loader() -> ModelLoader:
    """Trả về singleton ModelLoader dùng chung cho toàn bộ các tab."""
    global _DEFAULT_LOADER
    if _DEFAULT_LOADER is None:
        _DEFAULT_LOADER = ModelLoader()
    return _DEFAULT_LOADER
