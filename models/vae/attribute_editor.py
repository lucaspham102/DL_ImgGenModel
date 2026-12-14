"""Điều chỉnh trung bình hậu nghiệm của VAE theo ba hướng CelebA."""
from pathlib import Path
import torch

ATTRS = ("Smiling", "Eyeglasses", "Blond_Hair")
OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "attributes"
WEIGHTS = OUTPUT / "vae_attributes.pt"


def load_directions():
    data = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    directions = torch.stack([data[name] for name in ATTRS])
    if directions.ndim != 2 or not torch.isfinite(directions).all():
        raise ValueError("Vector thuộc tính không hợp lệ")
    return directions


@torch.inference_mode()
def edit(vae, image, directions, strengths):
    """Một ảnh CHW, một hoặc nhiều bộ hệ số (n, 3)."""
    mu, _ = vae.encode(image.unsqueeze(0))
    alpha = torch.as_tensor(strengths, device=mu.device, dtype=mu.dtype)
    return vae.decode(mu + alpha @ directions.to(mu))
