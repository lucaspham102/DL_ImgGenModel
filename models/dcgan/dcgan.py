"""
models/dcgan/dcgan.py - Kiến trúc DCGAN (Radford et al., 2015) cho ảnh 3x64x64.

- Generator     : z (B, nz) -> ảnh (B, 3, 64, 64) trong miền [-1, 1] (Tanh).
- Discriminator : ảnh (B, 3, 64, 64) -> logit (B,). Không có Sigmoid ở cuối,
                  loss dùng BCEWithLogits để ổn định số học (và an toàn với AMP).
- DCGAN         : gói G + D, cung cấp `sample(num_samples, device)` cho evaluate.py.

Quy tắc kiến trúc theo bài báo gốc:
  * Thay pooling bằng strided conv (D) và transposed conv (G).
  * BatchNorm ở cả G và D, trừ lớp ra của G và lớp vào của D.
  * G dùng ReLU (lớp cuối Tanh), D dùng LeakyReLU(0.2).
  * Khởi tạo trọng số N(0, 0.02); BatchNorm gamma ~ N(1, 0.02), beta = 0.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def weights_init(module: nn.Module) -> None:
    """Khởi tạo trọng số theo DCGAN paper. Dùng: model.apply(weights_init)."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class Generator(nn.Module):
    """
    z (B, nz) -> (B, out_channels, 64, 64)

        nz x 1 x 1
        -> (ngf*8) x 4 x 4
        -> (ngf*4) x 8 x 8
        -> (ngf*2) x 16 x 16
        -> (ngf)   x 32 x 32
        -> out_channels x 64 x 64  (Tanh)
    """

    def __init__(self, nz: int = 100, ngf: int = 64, out_channels: int = 3) -> None:
        super().__init__()
        if nz <= 0 or ngf <= 0 or out_channels <= 0:
            raise ValueError("nz, ngf và out_channels phải > 0")
        self.nz = nz
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf, out_channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 2:
            z = z[:, :, None, None]
        if z.dim() != 4 or z.shape[1] != self.nz:
            raise ValueError(f"z phải có shape (B, {self.nz}) hoặc (B, {self.nz}, 1, 1), nhận {tuple(z.shape)}")
        return self.net(z)


class Discriminator(nn.Module):
    """
    (B, in_channels, 64, 64) -> logit (B,)

        in_channels x 64 x 64
        -> ndf x 32 x 32        (không BatchNorm)
        -> (ndf*2) x 16 x 16
        -> (ndf*4) x 8 x 8
        -> (ndf*8) x 4 x 4
        -> 1 x 1 x 1            (logit)
    """

    def __init__(self, ndf: int = 64, in_channels: int = 3) -> None:
        super().__init__()
        if ndf <= 0 or in_channels <= 0:
            raise ValueError("ndf và in_channels phải > 0")
        self.in_channels = in_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1:] != (self.in_channels, 64, 64):
            raise ValueError(f"Ảnh phải có shape (B, {self.in_channels}, 64, 64), nhận {tuple(x.shape)}")
        return self.net(x).view(-1)


class DCGAN(nn.Module):
    """Gói Generator + Discriminator và các hàm loss / sinh ảnh dùng chung."""

    def __init__(self, nz: int = 100, ngf: int = 64, ndf: int = 64, channels: int = 3) -> None:
        super().__init__()
        self.nz = nz
        self.generator = Generator(nz=nz, ngf=ngf, out_channels=channels)
        self.discriminator = Discriminator(ndf=ndf, in_channels=channels)
        self.generator.apply(weights_init)
        self.discriminator.apply(weights_init)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.generator(z)

    @staticmethod
    def discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor,
                           real_label: float = 1.0) -> Dict[str, torch.Tensor]:
        """
        L_D = BCE(D(x), real_label) + BCE(D(G(z)), 0)
        real_label < 1 (vd 0.9) là one-sided label smoothing (Salimans et al., 2016).
        """
        loss_real = F.binary_cross_entropy_with_logits(real_logits, torch.full_like(real_logits, real_label))
        loss_fake = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
        return {"loss": loss_real + loss_fake, "loss_real": loss_real, "loss_fake": loss_fake}

    @staticmethod
    def generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
        """Non-saturating loss: L_G = BCE(D(G(z)), 1) = -log D(G(z))."""
        return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))

    @torch.no_grad()
    def sample(self, num_samples: int, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Giao diện chuẩn cho evaluate.py: z ~ N(0, I) -> G(z).
        Trả về tensor (num_samples, C, 64, 64) trong miền [-1, 1].
        """
        was_training = self.generator.training
        try:
            self.generator.eval()
            if device is None:
                device = next(self.generator.parameters()).device
            z = torch.randn(num_samples, self.nz, device=device)
            return self.generator(z)
        finally:
            self.generator.train(was_training)

    @torch.no_grad()
    def interpolate(self, z1: torch.Tensor, z2: torch.Tensor, steps: int = 8) -> torch.Tensor:
        """Nội suy tuyến tính giữa hai vector z (shape (nz,)) để trực quan hóa latent space."""
        was_training = self.generator.training
        try:
            self.generator.eval()
            alphas = torch.linspace(0, 1, steps, device=z1.device)[:, None]
            z = (1 - alphas) * z1[None] + alphas * z2[None]
            return self.generator(z)
        finally:
            self.generator.train(was_training)
