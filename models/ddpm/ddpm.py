"""
models/ddpm/ddpm.py - Kiến trúc Small DDPM (Ho et al., 2020) cho ảnh 3x64x64.

Gồm các thành phần thuần PyTorch, tách khối rõ ràng:
- SinusoidalTimeEmbedding : nhúng bước thời gian t -> vector đặc trưng
- ResBlock                : khối Residual chuẩn kèm điều kiện thời gian t
- SelfAttention2d         : Self-Attention ở bottleneck (8x8) giữ cấu trúc ảnh cân đối
- SmallUNet               : U-Net 3 cấp (64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64)
- SmallDDPM               : lịch nhiễu (linear/cosine), forward q_sample, loss, DDPM/DDIM sample
"""

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int, max_groups: int = 8) -> int:
    """Chọn số nhóm GroupNorm <= max_groups chia hết channels."""
    groups = min(max_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class SinusoidalTimeEmbedding(nn.Module):
    """
    Nhúng bước thời gian t dạng sin/cos (Ho et al., 2020) rồi chiếu qua MLP.

    Input:  t (B,) dạng int64/float32
    Output: (B, time_dim)
    """

    def __init__(self, dim: int, time_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        exponent = -math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * exponent)
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class ResBlock(nn.Module):
    """
    Khối Residual có điều kiện thời gian:
    GroupNorm -> SiLU -> Conv2d (+ time_emb) -> GroupNorm -> SiLU -> Conv2d + Skip.

    Input:  x (B, in_ch, H, W), time_emb (B, time_dim)
    Output: (B, out_ch, H, W)
    """

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, num_groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch, num_groups), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch),
        )

        self.norm2 = nn.GroupNorm(_num_groups(out_ch, num_groups), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(time_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """
    Khối Multi-Head Self-Attention 2D dùng ở bottleneck 8x8.

    Input:  x (B, C, H, W)
    Output: (B, C, H, W)
    """

    def __init__(self, channels: int, num_heads: int = 4, num_groups: int = 8) -> None:
        super().__init__()
        if channels % num_heads != 0:
            num_heads = 1
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm = nn.GroupNorm(_num_groups(channels, num_groups), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        norm_x = self.norm(x)
        qkv = self.qkv(norm_x).view(b, self.num_heads, 3 * self.head_dim, h * w)
        q, k, v = qkv.chunk(3, dim=2)  # mỗi tensor: (B, heads, head_dim, H*W)

        attn = torch.matmul(q.transpose(-2, -1), k) * self.scale  # (B, heads, H*W, H*W)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(v, attn.transpose(-2, -1))  # (B, heads, head_dim, H*W)
        out = out.reshape(b, c, h, w)
        return x + self.proj(out)


class SmallUNet(nn.Module):
    """
    Mạng U-Net gọn nhẹ dự đoán nhiễu epsilon_theta(x_t, t) cho ảnh 3x64x64.

    Kiến trúc 3 cấp downsample/upsample với kênh (64 -> 128 -> 256) khi base_channels=64:
        Encoder : (B, 3, 64, 64) -> 64@64x64 -> 128@32x32 -> 256@16x16 -> 256@8x8
        Bottleneck (8x8): ResBlock(256) -> SelfAttention2d(256) -> ResBlock(256)
        Decoder : 256@8x8 -> (+skip2)->128@16x16 -> (+skip1)->64@32x32 -> (+skip0)->64@64x64 -> (B, 3, 64, 64)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        channel_mults: Tuple[int, int, int] = (1, 2, 4),
    ) -> None:
        super().__init__()
        if len(channel_mults) != 3:
            raise ValueError("SmallUNet yêu cầu đúng 3 mức channel_mults (vd (1, 2, 4))")

        c1, c2, c3 = (base_channels * m for m in channel_mults)
        time_dim = base_channels * 4

        self.time_mlp = SinusoidalTimeEmbedding(dim=base_channels, time_dim=time_dim)
        self.init_conv = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)

        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.enc1 = ResBlock(c1, c1, time_dim)
        self.down1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1)

        self.enc2 = ResBlock(c1, c2, time_dim)
        self.down2 = nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1)

        self.enc3 = ResBlock(c2, c3, time_dim)
        self.down3 = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1)

        # Bottleneck: 8x8
        self.mid_block1 = ResBlock(c3, c3, time_dim)
        self.mid_attn = SelfAttention2d(c3)
        self.mid_block2 = ResBlock(c3, c3, time_dim)

        # Decoder: 8x8 -> 16x16 -> 32x32 -> 64x64
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c3, kernel_size=3, padding=1),
        )
        self.dec3 = ResBlock(c3 + c3, c2, time_dim)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
        )
        self.dec2 = ResBlock(c2 + c2, c1, time_dim)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
        )
        self.dec1 = ResBlock(c1 + c1, c1, time_dim)

        self.out_norm = nn.GroupNorm(_num_groups(c1, 8), c1)
        self.out_conv = nn.Conv2d(c1, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"x phải có 4 chiều (B, C, H, W), nhận {tuple(x.shape)}")
        t_emb = self.time_mlp(t)

        h = self.init_conv(x)

        s1 = self.enc1(h, t_emb)          # (B, c1, 64, 64)
        h = self.down1(s1)                # (B, c1, 32, 32)

        s2 = self.enc2(h, t_emb)          # (B, c2, 32, 32)
        h = self.down2(s2)                # (B, c2, 16, 16)

        s3 = self.enc3(h, t_emb)          # (B, c3, 16, 16)
        h = self.down3(s3)                # (B, c3, 8, 8)

        h = self.mid_block1(h, t_emb)     # (B, c3, 8, 8)
        h = self.mid_attn(h)              # (B, c3, 8, 8)
        h = self.mid_block2(h, t_emb)     # (B, c3, 8, 8)

        h = self.up3(h)                   # (B, c3, 16, 16)
        h = self.dec3(torch.cat([h, s3], dim=1), t_emb)  # (B, c2, 16, 16)

        h = self.up2(h)                   # (B, c2, 32, 32)
        h = self.dec2(torch.cat([h, s2], dim=1), t_emb)  # (B, c1, 32, 32)

        h = self.up1(h)                   # (B, c1, 64, 64)
        h = self.dec1(torch.cat([h, s1], dim=1), t_emb)  # (B, c1, 64, 64)

        return self.out_conv(F.silu(self.out_norm(h)))


def _make_beta_schedule(
    timesteps: int,
    schedule: str = "linear",
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    """Tạo lịch phương sai beta_t dạng linear (Ho et al., 2020) hoặc cosine (Nichol & Dhariwal, 2021)."""
    schedule = schedule.lower()
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
    if schedule == "cosine":
        steps = timesteps + 1
        s = 0.008
        t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
        alphas_cumprod = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(min=1e-4, max=0.999)
    raise ValueError(f"schedule không hỗ trợ: '{schedule}'. Chọn 'linear' hoặc 'cosine'.")


class SmallDDPM(nn.Module):
    """
    Mô hình Denoising Diffusion Probabilistic Model (DDPM) cho ảnh (B, in_channels, image_size, image_size).
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 64,
        base_channels: int = 64,
        timesteps: int = 500,
        schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> None:
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps phải >= 2")

        self.in_channels = in_channels
        self.image_size = image_size
        self.base_channels = base_channels
        self.timesteps = timesteps
        self.schedule = schedule

        self.unet = SmallUNet(in_channels=in_channels, base_channels=base_channels)

        betas = _make_beta_schedule(timesteps, schedule=schedule, beta_start=beta_start, beta_end=beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

        # Hệ số posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)).clamp(min=1e-20)
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev.float())
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod.float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod.float())
        self.register_buffer("sqrt_recip_alphas", sqrt_recip_alphas.float())
        self.register_buffer("posterior_variance", posterior_variance.float())
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1.float())
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2.float())

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        """Lấy hệ số tại chỉ số t và reshape thành (B, 1, 1, 1) để broadcast với x."""
        out = coeff.gather(0, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Quá trình khuếch tán thuận: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps.

        Input:  x_0 (B, C, H, W), t (B,)
        Output: x_t (B, C, H, W)
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_om = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_ac * x_0 + sqrt_om * noise

    def compute_loss(self, x_0: torch.Tensor) -> torch.Tensor:
        """Lấy mẫu t ngẫu nhiên, thêm nhiễu Gaussian và tính MSE loss trên nhiễu dự đoán."""
        batch_size = x_0.shape[0]
        t = torch.randint(0, self.timesteps, (batch_size,), device=x_0.device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, noise=noise)
        pred_noise = self.unet(x_t, t)
        return F.mse_loss(pred_noise, noise)

    def forward(self, x_0: torch.Tensor) -> torch.Tensor:
        return self.compute_loss(x_0)

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t_index: int) -> torch.Tensor:
        """Thực hiện 1 bước khử nhiễu ngược p_theta(x_{t-1} | x_t) trong DDPM."""
        batch_size = x_t.shape[0]
        t = torch.full((batch_size,), t_index, device=x_t.device, dtype=torch.long)
        pred_noise = self.unet(x_t, t)

        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_om = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        pred_x0 = ((x_t - sqrt_om * pred_noise) / sqrt_ac).clamp(-1.0, 1.0)

        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        mean = coef1 * pred_x0 + coef2 * x_t

        if t_index == 0:
            return mean
        var = self._extract(self.posterior_variance, t, x_t.shape)
        return mean + torch.sqrt(var) * torch.randn_like(x_t)

    @torch.no_grad()
    def _ddim_sample(
        self,
        x_t: torch.Tensor,
        sample_steps: Optional[int] = None,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Lấy mẫu DDIM tổng quát (Song et al., 2020; eta=0 xác định, eta=1 ngẫu nhiên) với số bước <= timesteps."""
        steps = min(sample_steps or min(50, self.timesteps), self.timesteps)
        if steps < 1:
            raise ValueError("sample_steps phải >= 1")
        if eta < 0.0:
            raise ValueError("eta phải >= 0.0")

        # Tạo dãy chỉ số giảm dần từ T-1 về 0 (không trùng lặp)
        indices = torch.linspace(self.timesteps - 1, 0, steps, device=x_t.device).round().long()
        step_seq = torch.unique_consecutive(indices).tolist()
        if step_seq[-1] != 0:
            step_seq.append(0)

        batch_size = x_t.shape[0]
        for idx, t_cur in enumerate(step_seq):
            t = torch.full((batch_size,), t_cur, device=x_t.device, dtype=torch.long)
            pred_noise = self.unet(x_t, t)

            alpha_bar_t = self._extract(self.alphas_cumprod, t, x_t.shape)
            pred_x0 = ((x_t - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)).clamp(-1.0, 1.0)

            if idx == len(step_seq) - 1:
                x_t = pred_x0
            else:
                pred_eps = (x_t - torch.sqrt(alpha_bar_t) * pred_x0) / torch.sqrt(1.0 - alpha_bar_t)
                t_prev = step_seq[idx + 1]
                alpha_bar_prev = self.alphas_cumprod[t_prev]
                sigma_t = eta * torch.sqrt(
                    ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) * (1.0 - alpha_bar_t / alpha_bar_prev)
                )
                dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma_t ** 2).clamp(min=0.0)) * pred_eps
                x_t = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt
                if eta > 0.0:
                    x_t = x_t + sigma_t * torch.randn_like(x_t)

        return x_t

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        device: Optional[torch.device] = None,
        sampler: str = "ddpm",
        sample_steps: Optional[int] = None,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        Giao diện chuẩn cho evaluate.py: sinh ảnh từ nhiễu x_T ~ N(0, I).

        Returns:
            Tensor (num_samples, in_channels, image_size, image_size) trong miền [-1, 1].
        """
        was_training = self.training
        try:
            self.eval()
            if device is None:
                device = next(self.parameters()).device

            x = torch.randn(
                num_samples,
                self.in_channels,
                self.image_size,
                self.image_size,
                device=device,
            )

            mode = sampler.lower()
            if mode == "ddpm":
                for t_index in reversed(range(self.timesteps)):
                    x = self.p_sample(x, t_index)
            elif mode == "ddim":
                x = self._ddim_sample(x, sample_steps=sample_steps, eta=eta)
            else:
                raise ValueError(f"sampler không hỗ trợ: '{sampler}'. Chọn 'ddpm' hoặc 'ddim'.")

            return x.clamp(-1.0, 1.0)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def sample_trajectory(
        self,
        num_samples: int = 8,
        device: Optional[torch.device] = None,
        num_frames: int = 8,
    ) -> torch.Tensor:
        """
        Sinh ảnh theo vòng lặp DDPM và ghi lại num_frames khung trung gian (x_T -> ... -> x_0).

        Returns:
            Tensor (num_frames, num_samples, in_channels, image_size, image_size) trong [-1, 1].
        """
        if num_frames < 2:
            raise ValueError("num_frames phải >= 2")

        was_training = self.training
        try:
            self.eval()
            if device is None:
                device = next(self.parameters()).device

            x = torch.randn(
                num_samples,
                self.in_channels,
                self.image_size,
                self.image_size,
                device=device,
            )

            # Chọn các bước khử nhiễu cách đều nhau để chụp (num_frames - 1) khung; khung đầu là x_T
            capture_indices = set(
                torch.linspace(self.timesteps - 1, 0, num_frames - 1).round().long().tolist()
            )
            capture_indices.add(0)

            frames = [x.clamp(-1.0, 1.0).cpu()]
            for t_index in reversed(range(self.timesteps)):
                x = self.p_sample(x, t_index)
                if t_index in capture_indices:
                    frames.append(x.clamp(-1.0, 1.0).cpu())

            # Đảm bảo trả về đúng num_frames (x_T đầu tiên, x_0 cuối cùng)
            if len(frames) > num_frames:
                sel = torch.linspace(0, len(frames) - 1, num_frames).round().long().tolist()
                frames = [frames[i] for i in sel]

            return torch.stack(frames, dim=0)
        finally:
            self.train(was_training)

    @staticmethod
    def _randn_like_with_gen(
        tensor: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sinh nhiễu chuẩn tắc cùng shape/device/dtype với tensor, hỗ trợ generator cục bộ."""
        if generator is not None:
            return torch.randn(
                tensor.shape,
                device=tensor.device,
                dtype=tensor.dtype,
                generator=generator,
            )
        return torch.randn_like(tensor)

    def _build_ddim_steps(self, sample_steps: Optional[int], eta: float, device: torch.device) -> list:
        """Tạo dãy bước thời gian giảm dần cho DDIM khớp _ddim_sample."""
        steps = min(sample_steps or min(50, self.timesteps), self.timesteps)
        if steps < 1:
            raise ValueError("sample_steps phải >= 1")
        if eta < 0.0:
            raise ValueError("eta phải >= 0.0")

        indices = torch.linspace(self.timesteps - 1, 0, steps, device=device).round().long()
        step_seq = torch.unique_consecutive(indices).tolist()
        if step_seq[-1] != 0:
            step_seq.append(0)
        return step_seq

    @torch.no_grad()
    def _p_sample_step(
        self,
        x_t: torch.Tensor,
        t_index: int,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """1 bước khử nhiễu ngược DDPM giống p_sample nhưng hỗ trợ generator cục bộ."""
        batch_size = x_t.shape[0]
        t = torch.full((batch_size,), t_index, device=x_t.device, dtype=torch.long)
        pred_noise = self.unet(x_t, t)

        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_om = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        pred_x0 = ((x_t - sqrt_om * pred_noise) / sqrt_ac).clamp(-1.0, 1.0)

        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        mean = coef1 * pred_x0 + coef2 * x_t

        if t_index == 0:
            return mean
        var = self._extract(self.posterior_variance, t, x_t.shape)
        return mean + torch.sqrt(var) * self._randn_like_with_gen(x_t, generator)

    @torch.no_grad()
    def _ddim_step(
        self,
        x_t: torch.Tensor,
        t_cur: int,
        t_prev: Optional[int],
        eta: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """1 bước khử nhiễu ngược DDIM tổng quát (eta) kèm Consistent Clamping."""
        batch_size = x_t.shape[0]
        t = torch.full((batch_size,), t_cur, device=x_t.device, dtype=torch.long)
        pred_noise = self.unet(x_t, t)

        alpha_bar_t = self._extract(self.alphas_cumprod, t, x_t.shape)
        pred_x0 = ((x_t - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)).clamp(-1.0, 1.0)

        if t_prev is None or t_prev < 0:
            return pred_x0

        pred_eps = (x_t - torch.sqrt(alpha_bar_t) * pred_x0) / torch.sqrt(1.0 - alpha_bar_t)
        alpha_bar_prev = self.alphas_cumprod[t_prev]
        sigma_t = eta * torch.sqrt(
            ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) * (1.0 - alpha_bar_t / alpha_bar_prev)
        )
        dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma_t ** 2).clamp(min=0.0)) * pred_eps
        x_prev = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt
        if eta > 0.0:
            x_prev = x_prev + sigma_t * self._randn_like_with_gen(x_t, generator)
        return x_prev

    @torch.no_grad()
    def sample_with_trajectory(
        self,
        num_samples: int,
        device: Optional[torch.device] = None,
        sampler: str = "ddim",
        sample_steps: Optional[int] = 50,
        eta: float = 1.0,
        num_frames: int = 8,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sinh ảnh bằng DDPM hoặc DDIM và trả về cả chuỗi num_frames khung hình khử nhiễu.

        Returns:
            (x_final, frames) với:
                - x_final: Tensor (num_samples, C, H, W) trên device trong [-1, 1]
                - frames : Tensor (num_frames, num_samples, C, H, W) trên CPU trong [-1, 1]
        """
        if num_frames < 2:
            raise ValueError("num_frames phải >= 2")

        was_training = self.training
        try:
            self.eval()
            if device is None:
                device = next(self.parameters()).device

            gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None
            x = torch.randn(
                num_samples,
                self.in_channels,
                self.image_size,
                self.image_size,
                device=device,
                generator=gen,
            )

            mode = sampler.lower()
            if mode == "ddpm":
                step_seq = list(range(self.timesteps - 1, -1, -1))
            elif mode == "ddim":
                step_seq = self._build_ddim_steps(sample_steps, eta, device)
            else:
                raise ValueError(f"sampler không hỗ trợ: '{sampler}'. Chọn 'ddpm' hoặc 'ddim'.")

            capture_indices = set(
                torch.linspace(0, len(step_seq) - 1, num_frames - 1).round().long().tolist()
            )
            capture_indices.add(len(step_seq) - 1)

            frames = [x.clamp(-1.0, 1.0).cpu()]
            for idx, t_cur in enumerate(step_seq):
                is_last = idx == len(step_seq) - 1
                t_prev = None if is_last else step_seq[idx + 1]
                if mode == "ddpm":
                    x = self._p_sample_step(x, t_cur, generator=gen)
                else:
                    x = self._ddim_step(x, t_cur, t_prev, eta=eta, generator=gen)

                if idx in capture_indices:
                    frames.append(x.clamp(-1.0, 1.0).cpu())

            if len(frames) > num_frames:
                sel = torch.linspace(0, len(frames) - 1, num_frames).round().long().tolist()
                frames = [frames[i] for i in sel]

            return x.clamp(-1.0, 1.0), torch.stack(frames, dim=0)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def inpaint(
        self,
        x_known: torch.Tensor,
        mask: torch.Tensor,
        sampler: str = "ddim",
        sample_steps: Optional[int] = 50,
        eta: float = 1.0,
        resample_steps: int = 3,
        seed: Optional[int] = None,
        return_trajectory: bool = False,
        num_frames: int = 8,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        RePaint Inpainting (Lugmayr et al., 2022) không cần train lại (Zero-Training).

        Args:
            x_known: Ảnh gốc (B, C, H, W) trong miền [-1, 1].
            mask: Mặt nạ nhị phân (B, 1, H, W) hoặc (1, 1, H, W) trong {0.0, 1.0},
                  với 1.0 = vùng GIỮ LẠI (known), 0.0 = vùng BỊ CHE cần vẽ bù (hole).
            sampler: 'ddim' (mặc định) hoặc 'ddpm'.
            sample_steps: Số bước DDIM (mặc định 50).
            eta: Tham số ngẫu nhiên DDIM (mặc định 1.0).
            resample_steps: Số lần lặp RePaint jump-back U >= 1 (mặc định 3).
            seed: Seed tùy chọn để tái lập kết quả.
            return_trajectory: Nếu True, trả về thêm tensor khung hình quá trình khử nhiễu.
            num_frames: Số khung hình trajectory khi return_trajectory=True (>= 2).

        Returns:
            Ảnh hoàn chỉnh (B, C, H, W) trong [-1, 1], hoặc (ảnh, frames) nếu return_trajectory=True.
        """
        if x_known.dim() != 4 or x_known.shape[1:] != (self.in_channels, self.image_size, self.image_size):
            raise ValueError(
                f"x_known phải có dạng (B, {self.in_channels}, {self.image_size}, {self.image_size}), "
                f"nhận {tuple(x_known.shape)}"
            )
        if mask.dim() != 4 or mask.shape[1:] != (1, self.image_size, self.image_size):
            raise ValueError(
                f"mask phải có dạng (B|1, 1, {self.image_size}, {self.image_size}), nhận {tuple(mask.shape)}"
            )
        if mask.shape[0] not in (1, x_known.shape[0]):
            raise ValueError(
                f"Batch của mask ({mask.shape[0]}) phải bằng 1 hoặc batch của x_known ({x_known.shape[0]})"
            )
        if resample_steps < 1:
            raise ValueError("resample_steps phải >= 1")
        if return_trajectory and num_frames < 2:
            raise ValueError("num_frames phải >= 2")

        mode = sampler.lower()
        if mode not in ("ddpm", "ddim"):
            raise ValueError(f"sampler không hỗ trợ: '{sampler}'. Chọn 'ddpm' hoặc 'ddim'.")
        if eta < 0.0:
            raise ValueError("eta phải >= 0.0")

        was_training = self.training
        try:
            self.eval()
            device = next(self.parameters()).device
            x_known = x_known.to(device=device, dtype=torch.float32)
            mask = mask.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            if mask.shape[0] == 1 and x_known.shape[0] > 1:
                mask = mask.expand(x_known.shape[0], -1, -1, -1)

            gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None

            if mode == "ddpm":
                step_seq = list(range(self.timesteps - 1, -1, -1))
            else:
                step_seq = self._build_ddim_steps(sample_steps, eta, device)

            x_t = self._randn_like_with_gen(x_known, gen)

            if return_trajectory:
                capture_indices = set(
                    torch.linspace(0, len(step_seq) - 1, num_frames - 1).round().long().tolist()
                )
                capture_indices.add(len(step_seq) - 1)
                frames = [x_t.clamp(-1.0, 1.0).cpu()]
            else:
                capture_indices = set()
                frames = []

            for idx, t_cur in enumerate(step_seq):
                is_last = idx == len(step_seq) - 1
                t_prev = -1 if is_last else step_seq[idx + 1]
                num_u = 1 if is_last else resample_steps

                for u in range(num_u):
                    # 1. Nhánh Unknown: khử nhiễu 1 bước từ x_t -> x_{t_prev}^{unknown}
                    if mode == "ddpm":
                        x_unknown = self._p_sample_step(x_t, t_cur, generator=gen)
                    else:
                        x_unknown = self._ddim_step(
                            x_t,
                            t_cur,
                            None if is_last else t_prev,
                            eta=eta,
                            generator=gen,
                        )

                    # 2. Nhánh Known: đưa ảnh gốc về đúng mức nhiễu t_prev
                    if is_last:
                        x_known_prev = x_known
                    else:
                        ab_prev = self.alphas_cumprod[t_prev]
                        noise_known = self._randn_like_with_gen(x_known, gen)
                        x_known_prev = torch.sqrt(ab_prev) * x_known + torch.sqrt(1.0 - ab_prev) * noise_known

                    # 3. Trộn vùng giữ lại (mask=1) và vùng vẽ bù (mask=0)
                    x_prev = mask * x_known_prev + (1.0 - mask) * x_unknown

                    # 4. Jump-back (Resampling) từ t_prev lên lại t_cur để hòa trộn biên mượt hơn
                    if u < num_u - 1 and not is_last:
                        ab_cur = self.alphas_cumprod[t_cur]
                        ab_prev = self.alphas_cumprod[t_prev]
                        alpha_ratio = (ab_cur / ab_prev).clamp(min=1e-6, max=1.0)
                        noise_jump = self._randn_like_with_gen(x_prev, gen)
                        x_t = torch.sqrt(alpha_ratio) * x_prev + torch.sqrt(1.0 - alpha_ratio) * noise_jump
                    else:
                        x_t = x_prev

                if return_trajectory and idx in capture_indices:
                    frames.append(x_t.clamp(-1.0, 1.0).cpu())

            x_out = x_t.clamp(-1.0, 1.0)
            if return_trajectory:
                if len(frames) > num_frames:
                    sel = torch.linspace(0, len(frames) - 1, num_frames).round().long().tolist()
                    frames = [frames[i] for i in sel]
                return x_out, torch.stack(frames, dim=0)
            return x_out
        finally:
            self.train(was_training)
