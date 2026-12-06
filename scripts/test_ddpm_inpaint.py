"""
scripts/test_ddpm_inpaint.py - Kiểm thử tự động RePaint Inpainting và toàn bộ 4 tab demo.

Chạy:
    py -3.14 scripts/test_ddpm_inpaint.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app
from demo.model_loader import get_model_loader, timed_run
from demo.tab_compare import run_compare
from demo.tab_dcgan import run_dcgan_basic
from demo.tab_ddpm import (
    MASK_PRESETS,
    build_rect_mask,
    run_ddpm_inpaint,
    run_ddpm_studio,
)
from demo.tab_vae import run_vae_basic


def _assert_valid_tensor(x: torch.Tensor, expected_shape: tuple, name: str) -> None:
    assert tuple(x.shape) == expected_shape, f"{name}: shape {tuple(x.shape)} != {expected_shape}"
    assert torch.isfinite(x).all(), f"{name}: phát hiện NaN hoặc Inf"
    assert x.min().item() >= -1.0001 and x.max().item() <= 1.0001, (
        f"{name}: ngoài miền [-1, 1]: [{x.min().item():.4f}, {x.max().item():.4f}]"
    )


def _assert_valid_pil(img: Image.Image, name: str) -> None:
    assert isinstance(img, Image.Image), f"{name}: không phải PIL.Image"
    assert img.mode == "RGB", f"{name}: mode={img.mode} != RGB"
    assert img.width > 0 and img.height > 0, f"{name}: kích thước rỗng {img.size}"


def main() -> None:
    loader = get_model_loader()
    ddpm = loader.get_ddpm(use_ema=True)
    device = loader.device
    print(f"[*] Thiết bị kiểm thử: {loader.device_name} ({device})")

    # ------------------------------------------------------------------
    # Test 1: No Regression trên SmallDDPM.sample()
    # ------------------------------------------------------------------
    try:
        out_ddpm = ddpm.sample(num_samples=2, device=device, sampler="ddpm")
        _assert_valid_tensor(out_ddpm, (2, 3, 64, 64), "DDPM-500 sample")

        out_ddim0 = ddpm.sample(num_samples=4, device=device, sampler="ddim", sample_steps=50, eta=0.0)
        _assert_valid_tensor(out_ddim0, (4, 3, 64, 64), "DDIM-50 eta=0.0 sample")

        out_ddim1 = ddpm.sample(num_samples=4, device=device, sampler="ddim", sample_steps=50, eta=1.0)
        _assert_valid_tensor(out_ddim1, (4, 3, 64, 64), "DDIM-50 eta=1.0 sample")

        assert not ddpm.training, "Trạng thái ddpm.training phải được khôi phục về eval"
        print("[PASS] Test 1 (No Regression): sample() DDPM-500 & DDIM-50 (eta=0/1) đạt chuẩn shape/range [-1, 1].")
    except Exception as exc:
        print(f"[FAIL] Test 1 (No Regression): {exc}")
        raise

    # ------------------------------------------------------------------
    # Test 2: Mask Consistency (vùng known mask == 1 khớp tuyệt đối < 1e-5)
    # ------------------------------------------------------------------
    try:
        samples = loader.get_celeba_test_samples()
        x2 = torch.stack([samples[0]["tensor"], samples[1]["tensor"]], dim=0).to(device)
        x1, y1, x2_c, y2_c = MASK_PRESETS["Khối vuông giữa mặt (Center Block)"]
        mask_c = build_rect_mask(x1, y1, x2_c, y2_c, size=64).to(device)

        inpaint_ddim = ddpm.inpaint(
            x2, mask_c, sampler="ddim", sample_steps=50, eta=1.0, resample_steps=3, seed=42
        )
        _assert_valid_tensor(inpaint_ddim, (2, 3, 64, 64), "Inpaint DDIM-50")
        err_ddim = ((inpaint_ddim - x2).abs() * mask_c).max().item()
        assert err_ddim < 1e-5, f"Sai số vùng mask==1 (DDIM) = {err_ddim:.2e} >= 1e-5"

        inpaint_ddpm = ddpm.inpaint(
            x2[:1], mask_c, sampler="ddpm", resample_steps=1, seed=42
        )
        _assert_valid_tensor(inpaint_ddpm, (1, 3, 64, 64), "Inpaint DDPM-500")
        err_ddpm = ((inpaint_ddpm - x2[:1]).abs() * mask_c).max().item()
        assert err_ddpm < 1e-5, f"Sai số vùng mask==1 (DDPM) = {err_ddpm:.2e} >= 1e-5"

        print(
            f"[PASS] Test 2 (Mask Consistency): Max Abs Error trên vùng mask==1 là "
            f"{err_ddim:.2e} (DDIM-50 U=3) và {err_ddpm:.2e} (DDPM-500 U=1) (< 1e-5)."
        )
    except Exception as exc:
        print(f"[FAIL] Test 2 (Mask Consistency): {exc}")
        raise

    # ------------------------------------------------------------------
    # Test 3: Diversity, Resampling (U=1 vs U=3) & Benchmark Speed
    # ------------------------------------------------------------------
    try:
        x4 = torch.stack([s["tensor"] for s in samples[:4]], dim=0).to(device)
        hole = 1.0 - mask_c
        denom = hole.sum().item() * 3.0 * x4.shape[0]

        out_u1 = ddpm.inpaint(x4, mask_c, sampler="ddim", sample_steps=50, eta=1.0, resample_steps=1, seed=42)
        out_u3_s42 = ddpm.inpaint(x4, mask_c, sampler="ddim", sample_steps=50, eta=1.0, resample_steps=3, seed=42)
        out_u3_s123 = ddpm.inpaint(x4, mask_c, sampler="ddim", sample_steps=50, eta=1.0, resample_steps=3, seed=123)
        out_traj, frames = ddpm.inpaint(
            x4, mask_c, sampler="ddim", sample_steps=50, eta=1.0, resample_steps=3,
            seed=42, return_trajectory=True, num_frames=8
        )

        _assert_valid_tensor(out_u1, (4, 3, 64, 64), "Inpaint U=1")
        _assert_valid_tensor(out_u3_s42, (4, 3, 64, 64), "Inpaint U=3 seed=42")
        _assert_valid_tensor(out_u3_s123, (4, 3, 64, 64), "Inpaint U=3 seed=123")
        _assert_valid_tensor(out_traj, (4, 3, 64, 64), "Inpaint trajectory output")
        _assert_valid_tensor(frames, (8, 4, 3, 64, 64), "Inpaint trajectory frames")

        diff_seeds = ((out_u3_s42 - out_u3_s123).abs() * hole).sum().item() / denom
        diff_u = ((out_u1 - out_u3_s42).abs() * hole).sum().item() / denom
        assert diff_seeds > 0.05, f"Khác biệt giữa 2 seed quá nhỏ: {diff_seeds:.4f}"
        assert diff_u > 0.01, f"Khác biệt giữa U=1 và U=3 quá nhỏ: {diff_u:.4f}"

        # Đo thời gian trung bình 1 lượt inpainting đơn ảnh (B=1, DDIM-50, eta=1.0, U=3)
        _ = ddpm.inpaint(x4[:1], mask_c, sampler="ddim", sample_steps=50, eta=1.0, resample_steps=3, seed=7)
        times_ms = []
        for idx in range(3):
            _, ms = timed_run(
                lambda i=idx: ddpm.inpaint(
                    x4[:1], mask_c, sampler="ddim", sample_steps=50, eta=1.0, resample_steps=3, seed=100 + i
                ),
                device,
            )
            times_ms.append(ms)
        avg_ms = sum(times_ms) / len(times_ms)

        print(
            f"[PASS] Test 3 (Diversity & Resampling): diff(seed42 vs 123)={diff_seeds:.4f}, "
            f"diff(U=1 vs U=3)={diff_u:.4f} | Avg 1-img Inpaint (DDIM-50, U=3): {avg_ms:.1f} ms ({avg_ms/1000.0:.2f} s)."
        )
    except Exception as exc:
        print(f"[FAIL] Test 3 (Diversity & Resampling): {exc}")
        raise

    # ------------------------------------------------------------------
    # Test 4: Import app.py & Headless Check cả 4 tab trên GPU
    # ------------------------------------------------------------------
    try:
        blocks = app.build_app(loader)
        assert isinstance(blocks, gr.Blocks), "build_app() không trả về gr.Blocks"

        # Tab 1: Compare (gồm kiểm tra giới hạn DDPM-500 tối đa 4 ảnh khi yêu cầu 8 ảnh)
        v_img, d_img, dd_img, v_md, d_md, dd_md, tbl_md = run_compare(4, 42, "DDIM-50 (η=1.0, EMA)", loader)
        v8_img, d8_img, dd4_img, _, _, dd4_md, _ = run_compare(8, 42, "DDPM-500 (EMA)", loader)
        assert "DDPM-500 tự giới hạn tối đa 4 ảnh" in dd4_md, "DDPM-500 phải tự giới hạn tối đa 4 ảnh"
        for im, tag in [
            (v_img, "Compare-VAE"), (d_img, "Compare-DCGAN"), (dd_img, "Compare-DDPM"),
            (v8_img, "Compare-VAE-8"), (d8_img, "Compare-DCGAN-8"), (dd4_img, "Compare-DDPM500-Cap4"),
        ]:
            _assert_valid_pil(im, tag)
        assert all(isinstance(m, str) and len(m.strip()) > 0 for m in (v_md, d_md, dd_md, tbl_md))

        # Tab 2A: DDPM Studio (EMA & No-EMA + kiểm tra clamp num_images=9 -> 4)
        st_grid, st_traj, st_md = run_ddpm_studio("DDIM", 50, 1.0, True, 42, 4, loader)
        st_cap, _, st_cap_md = run_ddpm_studio("DDIM", 50, 1.0, True, 42, 9, loader)
        assert "cho 4 ảnh" in st_cap_md, "DDPM Studio phải tự giới hạn tối đa 4 ảnh"
        _assert_valid_pil(st_grid, "Studio-Grid-EMA")
        _assert_valid_pil(st_traj, "Studio-Traj-EMA")
        _assert_valid_pil(st_cap, "Studio-Grid-Cap4")
        assert len(st_md.strip()) > 0

        st_grid_noema, st_traj_noema, _ = run_ddpm_studio("DDIM", 50, 0.0, False, 42, 4, loader)
        _assert_valid_pil(st_grid_noema, "Studio-Grid-NoEMA")
        _assert_valid_pil(st_traj_noema, "Studio-Traj-NoEMA")

        # Tab 2B: RePaint Inpainting (1 variant, 4 variants, ảnh upload, và clamp resample_steps=5 -> 3)
        o1, m1, r1, info1 = run_ddpm_inpaint(
            "Ảnh mẫu CelebA Test", samples[0]["label"], None, 0.18, 0.34, 0.82, 0.54, 50, 1.0, 5, 42, 1, loader
        )
        assert "RePaint U=3" in info1, "RePaint phải tự giới hạn resample_steps tối đa U=3"
        o4, m4, r4, info4 = run_ddpm_inpaint(
            "Ảnh mẫu CelebA Test", samples[2]["label"], None, 0.25, 0.25, 0.75, 0.75, 50, 1.0, 3, 42, 4, loader
        )
        ou, mu, ru, infou = run_ddpm_inpaint(
            "Upload ảnh của bạn", samples[0]["label"], samples[1]["pil_256"], 0.24, 0.64, 0.76, 0.88, 50, 1.0, 3, 42, 1, loader
        )
        for im, tag in [
            (o1, "Inpaint-Orig-1"), (m1, "Inpaint-Mask-1"), (r1, "Inpaint-Out-1"),
            (o4, "Inpaint-Orig-4"), (m4, "Inpaint-Mask-4"), (r4, "Inpaint-Out-4"),
            (ou, "Inpaint-Orig-Up"), (mu, "Inpaint-Mask-Up"), (ru, "Inpaint-Out-Up"),
        ]:
            _assert_valid_pil(im, tag)
        assert all(len(s.strip()) > 0 for s in (info1, info4, infou))

        # Tab 3: VAE stub
        vae_g, vae_i = run_vae_basic(4, 42, loader)
        _assert_valid_pil(vae_g, "VAE-Tab")
        assert len(vae_i.strip()) > 0

        # Tab 4: DCGAN stub
        dcg_g, dcg_i = run_dcgan_basic(4, 42, loader)
        _assert_valid_pil(dcg_g, "DCGAN-Tab")
        assert len(dcg_i.strip()) > 0

        print("[PASS] Test 4 (Import & Headless App Check): Khởi tạo app.py và gọi backend cả 4 tab thành công.")
    except Exception as exc:
        print(f"[FAIL] Test 4 (Import & Headless App Check): {exc}")
        raise

    print("\n[+] TẤT CẢ 4 KIỂM THỬ ĐỀU PASS 100%.")


if __name__ == "__main__":
    main()
