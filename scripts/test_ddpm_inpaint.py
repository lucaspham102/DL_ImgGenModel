"""
scripts/test_ddpm_inpaint.py - Kiểm thử tự động RePaint Inpainting và toàn bộ 4 tab demo.

Chạy:
    py -3.14 scripts/test_ddpm_inpaint.py
"""

from __future__ import annotations

from io import BytesIO
import sys
from pathlib import Path

import numpy as np
import gradio as gr
from PIL import Image, ImageDraw
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app
from demo.model_loader import (
    get_model_loader,
    prepare_portrait_preview,
    preprocess_uploaded_image,
    sanitize_seed,
    tensor_to_pil,
    timed_run,
)
from demo.tab_compare import run_compare
from demo.tab_dcgan import run_dcgan_basic
from demo.tab_ddpm import (
    MASK_PRESETS,
    MASK_PREVIEW_RGB,
    SLIDER_MODE_MASKED,
    SLIDER_MODE_ORIG,
    align_face_for_celeba,
    build_rect_mask,
    extract_image_and_mask_from_editor,
    make_editor_display_with_preset,
    make_editor_value_with_preset,
    run_ddpm_inpaint,
    run_ddpm_inpaint_editor,
    run_ddpm_studio,
    select_slider_pair,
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
        x1, y1, x2_c, y2_c = MASK_PRESETS["Giữa"]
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

        # Tab 1: Compare (4 ảnh: Ảnh thật + VAE + DCGAN + SmallDDPM DDIM-100) + warm-up timing check
        real_a = loader.get_real_celeba_batch(4, 42)
        real_b = loader.get_real_celeba_batch(4, 42)
        real_c = loader.get_real_celeba_batch(4, 99)
        assert torch.allclose(real_a, real_b), "get_real_celeba_batch phải tái lập được theo seed"
        assert not torch.allclose(real_a, real_c), "Seed khác nhau phải chọn ảnh thật khác nhau"

        # Kiểm tra warm-up: lần đo đầu tiên của VAE trên GPU không bị cold-start spike (>50ms)
        vae = loader.get_vae()
        gen_warm = torch.Generator(device=device).manual_seed(42)
        with torch.inference_mode():
            _, vae_warm_ms = timed_run(
                lambda: vae.decode(torch.randn(4, vae.latent_dim, device=device, generator=gen_warm)),
                device,
            )
        if device.type == "cuda":
            assert vae_warm_ms < 50.0, f"VAE cold-start spike: {vae_warm_ms:.2f} ms >= 50 ms"

        r4_img, v_img, d_img, dd_img, r_sub, v_sub, d_sub, dd_sub, tbl_html = run_compare(4, 42, loader)
        r8_img, v8_img, d8_img, dd8_img, _, _, _, _, _ = run_compare(8, 42, loader)
        for im, tag in [
            (r4_img, "Compare-Real-4"), (v_img, "Compare-VAE-4"), (d_img, "Compare-DCGAN-4"), (dd_img, "Compare-DDPM-4"),
            (r8_img, "Compare-Real-8"), (v8_img, "Compare-VAE-8"), (d8_img, "Compare-DCGAN-8"), (dd8_img, "Compare-DDPM-8"),
        ]:
            _assert_valid_pil(im, tag)
        assert all(isinstance(s, str) and len(s.strip()) > 0 for s in (r_sub, v_sub, d_sub, dd_sub, tbl_html))
        assert all(col in tbl_html for col in ("Mô hình", "Params", "FID", "LPIPS"))
        assert all(row in tbl_html for row in ("VAE", "DCGAN", "SmallDDPM"))
        assert tbl_html.count("<tr>") == 4, f"Bảng chuẩn phải có 1 header + 3 dòng mô hình, nhận {tbl_html.count('<tr>')}"

        # Tab 2B: Quá trình khử nhiễu (EMA & No-EMA + kiểm tra clamp num_images=9 -> 4)
        st_grid, st_traj, st_md = run_ddpm_studio("DDIM", 50, 1.0, True, 42, 4, loader)
        st_cap, _, st_cap_md = run_ddpm_studio("DDIM", 50, 1.0, True, 42, 9, loader)
        assert "4 ảnh" in st_cap_md, "DDPM Studio phải tự giới hạn tối đa 4 ảnh"
        _assert_valid_pil(st_grid, "Studio-Grid-EMA")
        _assert_valid_pil(st_traj, "Studio-Traj-EMA")
        _assert_valid_pil(st_cap, "Studio-Grid-Cap4")
        assert len(st_md.strip()) > 0

        st_grid_noema, st_traj_noema, _ = run_ddpm_studio("DDIM", 50, 0.0, False, 42, 4, loader)
        _assert_valid_pil(st_grid_noema, "Studio-Grid-NoEMA")
        _assert_valid_pil(st_traj_noema, "Studio-Traj-NoEMA")

        # Tab 2A: RePaint Inpainting (1 variant, 4 variants, ảnh upload, và clamp resample_steps=5 -> 3)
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

        # Tab 2A (ImageEditor + ImageSlider): kiểm tra trích xuất mask cọ vẽ tay, preset Mắt, Che hết 100% & chuyển State
        # 1) Cọ vẽ tay trên ảnh chữ nhật không vuông (300x400)
        rect_bg = samples[0]["pil_320"].resize((300, 400)).convert("RGBA")
        brush_layer = Image.new("RGBA", (300, 400), (0, 0, 0, 0))
        ImageDraw.Draw(brush_layer).ellipse([95, 145, 205, 215], fill=(17, 24, 39, 255))
        hand_ed = {
            "background": rect_bg,
            "layers": [brush_layer],
            "composite": Image.alpha_composite(rect_bg, brush_layer),
        }
        xk_hand, m_hand = extract_image_and_mask_from_editor(hand_ed, image_size=64)
        _assert_valid_tensor(xk_hand, (1, 3, 64, 64), "Editor-Hand-X")
        assert tuple(m_hand.shape) == (1, 1, 64, 64)
        assert (m_hand == 0.0).any() and (m_hand == 1.0).any(), "Mask cọ tay phải có cả vùng 0 và 1"

        # 2) Preset Mắt + ImageEditor -> run_ddpm_inpaint_editor (1 và 4 phương án, clamp U=5->3)
        preset_ed = make_editor_value_with_preset(samples[1]["pil_320"], "Mắt")
        xk_pre, m_pre = extract_image_and_mask_from_editor(preset_ed, image_size=64)
        _assert_valid_tensor(xk_pre, (1, 3, 64, 64), "Editor-Preset-X")
        assert (m_pre == 0.0).any() and (m_pre == 1.0).any()

        slider1, gal1, html1, state1 = run_ddpm_inpaint_editor(
            preset_ed, 50, 1.0, 5, 42, 1, loader, slider_mode=SLIDER_MODE_ORIG
        )
        assert isinstance(slider1, tuple) and len(slider1) == 2
        _assert_valid_pil(slider1[0], "Editor-Slider-Before")
        _assert_valid_pil(slider1[1], "Editor-Slider-After")
        assert slider1[0] is state1["orig"] and slider1[1] is state1["result"]
        assert len(gal1) == 3 and "U=3" in html1

        slider4, gal4, html4, state4 = run_ddpm_inpaint_editor(
            hand_ed, 50, 1.0, 2, 42, 4, loader, slider_mode=SLIDER_MODE_MASKED
        )
        _assert_valid_pil(slider4[0], "Editor-Slider4-Before")
        _assert_valid_pil(slider4[1], "Editor-Slider4-After")
        assert slider4[0] is state4["masked"] and slider4[1] is state4["result"]
        assert len(gal4) == 6 and "U=2" in html4

        # 3) Preset Che hết (100% mask): mask == 0 toàn bộ, không NaN/Inf, Che 100%, ảnh Đã che tô đặc 100%
        full_ed = make_editor_value_with_preset(samples[0]["pil_320"], "Che hết")
        xk_full, m_full = extract_image_and_mask_from_editor(full_ed, image_size=64)
        _assert_valid_tensor(xk_full, (1, 3, 64, 64), "Editor-FullMask-X")
        assert (m_full == 0.0).all(), "Preset Che hết phải tạo mask == 0 toàn bộ (100%)"

        slider_full, gal_full, html_full, state_full = run_ddpm_inpaint_editor(
            full_ed, 20, 1.0, 1, 42, 1, loader, slider_mode=SLIDER_MODE_ORIG
        )
        _assert_valid_pil(slider_full[0], "FullMask-Orig")
        _assert_valid_pil(slider_full[1], "FullMask-Result")
        assert len(gal_full) == 3 and "Che 100%" in html_full, f"Thiếu 'Che 100%' trong info: {html_full}"
        masked_arr = np.asarray(state_full["masked"], dtype=np.uint8)
        assert np.all(masked_arr == np.array(MASK_PREVIEW_RGB, dtype=np.uint8)), (
            "Ảnh Đã che với preset Che hết phải tô đặc hoàn toàn #1f2937"
        )

        # 4) Chuyển chế độ ImageSlider từ State không gọi lại model
        pair_orig = select_slider_pair(SLIDER_MODE_ORIG, state_full)
        pair_masked = select_slider_pair(SLIDER_MODE_MASKED, state_full)
        assert pair_orig is not None and pair_orig[0] is state_full["orig"] and pair_orig[1] is state_full["result"]
        assert pair_masked is not None and pair_masked[0] is state_full["masked"] and pair_masked[1] is state_full["result"]

        # 5) Kiểm tra sanitize_seed + bad seeds trên cả 4 tab
        for bad in (None, "", "  ", "abc", -1, 999999999999, 10**20, 42.0):
            s_val = sanitize_seed(bad)
            assert isinstance(s_val, int) and 0 <= s_val < (2**31 - 1), f"sanitize_seed({bad!r})={s_val}"
        _ = run_compare(4, None, loader)
        _ = run_compare(4, 10**20, loader)
        _ = run_vae_basic(4, None, loader)
        _ = run_dcgan_basic(4, 10**20, loader)

        # 6) Kiểm tra RGBA trong suốt được ghép nền trắng #FFFFFF thay vì nền đen #000000
        rgba_im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(rgba_im).ellipse([32, 32, 96, 96], fill=(120, 80, 60, 255))
        t_rgba = preprocess_uploaded_image(rgba_im, image_size=64)
        _assert_valid_tensor(t_rgba, (1, 3, 64, 64), "Preprocess-RGBA")
        assert t_rgba[0, :, 0, 0].min().item() > 0.95, (
            f"Góc trong suốt RGBA phải thành nền trắng (>0.95), nhận {t_rgba[0, :, 0, 0]}"
        )

        # 7) Kiểm tra kịch bản Mắt + cọ tay chồng nét với clean_bg: Ảnh gốc sạch 100% và vẽ bù cả 2 vùng
        clean_bg = samples[1]["pil_320"]
        eye_ed = make_editor_value_with_preset(clean_bg, "Mắt")
        _, m_eye_only = extract_image_and_mask_from_editor(eye_ed, image_size=64, clean_bg=clean_bg)
        nose_layer = Image.new("RGBA", clean_bg.size, (0, 0, 0, 0))
        ImageDraw.Draw(nose_layer).rectangle([120, 145, 200, 260], fill=(17, 24, 39, 255))
        merged_ed = {
            "background": eye_ed["composite"],  # giả lập frontend gộp nhầm preset vào background
            "layers": [eye_ed["layers"][0], nose_layer],
            "composite": Image.alpha_composite(eye_ed["composite"], nose_layer),
        }
        xk_merged, m_merged = extract_image_and_mask_from_editor(merged_ed, image_size=64, clean_bg=clean_bg)
        assert (m_merged == 0.0).sum().item() > (m_eye_only == 0.0).sum().item(), (
            "Mask hợp nhất phải lớn hơn mask chỉ có Mắt"
        )
        sl_m, gal_m, html_m, st_m = run_ddpm_inpaint_editor(
            merged_ed, 20, 1.0, 1, 42, 1, loader, slider_mode=SLIDER_MODE_ORIG, clean_bg=clean_bg
        )
        expected_orig = tensor_to_pil(preprocess_uploaded_image(clean_bg, image_size=64), upscale=320)
        orig_diff = np.abs(
            np.asarray(st_m["orig"], dtype=np.int16) - np.asarray(expected_orig, dtype=np.int16)
        ).max()
        assert orig_diff == 0, f"Ảnh gốc bị dính vệt đen khi có clean_bg: max_diff={orig_diff}"
        assert "Che " in html_m

        # 7b) Kiểm tra make_editor_display_with_preset (layers=[]) + cọ tay + preset_name="Mắt"
        disp_ed = make_editor_display_with_preset(clean_bg, "Mắt")
        assert disp_ed["layers"] == [], "make_editor_display_with_preset phải trả về layers=[]"
        disp_with_hand = {
            "background": disp_ed["background"],
            "layers": [nose_layer],
            "composite": Image.alpha_composite(disp_ed["composite"], nose_layer),
        }
        _, m_disp_merged = extract_image_and_mask_from_editor(
            disp_with_hand, image_size=64, clean_bg=clean_bg, preset_name="Mắt"
        )
        assert (m_disp_merged == 0.0).sum().item() > (m_eye_only == 0.0).sum().item(), (
            "preset_name='Mắt' + layers cọ tay phải hợp nhất cả 2 vùng che"
        )
        _, _, _, st_dm = run_ddpm_inpaint_editor(
            disp_with_hand, 20, 1.0, 1, 42, 1, loader, slider_mode=SLIDER_MODE_ORIG, clean_bg=clean_bg, preset_name="Mắt"
        )
        assert np.abs(
            np.asarray(st_dm["orig"], dtype=np.int16) - np.asarray(expected_orig, dtype=np.int16)
        ).max() == 0

        # 8) Kiểm tra mask rỗng (Xóa -> Vẽ bù) không bắn gr.Error đỏ
        empty_ed = make_editor_value_with_preset(clean_bg, None)
        sl_e, gal_e, html_e, st_e = run_ddpm_inpaint_editor(
            empty_ed, 20, 1.0, 1, None, 1, loader, slider_mode=SLIDER_MODE_ORIG, clean_bg=clean_bg
        )
        assert "Chưa có vùng che (0%)" in html_e, f"Trạng thái mask rỗng sai: {html_e}"
        assert sl_e[0] is st_e["orig"] and len(gal_e) == 3

        # 9) Kiểm tra prepare_portrait_preview & preprocess_uploaded_image với ảnh 12MP EXIF Orientation = 6
        upright_12mp = Image.new("RGB", (3000, 4000), (240, 200, 170))
        dr_12mp = ImageDraw.Draw(upright_12mp)
        dr_12mp.rectangle([0, 0, 3000, 1100], fill=(230, 30, 30))       # Đỏ ở phía trên (khi đúng chiều)
        dr_12mp.rectangle([0, 2900, 3000, 4000], fill=(30, 60, 230))    # Xanh dương ở phía dưới
        raw_rotated = upright_12mp.transpose(Image.Transpose.ROTATE_90)  # (4000, 3000)
        exif_obj = raw_rotated.getexif()
        exif_obj[274] = 6  # Orientation = 6 (cần xoay 90° CW để đứng thẳng)
        buf_12mp = BytesIO()
        raw_rotated.save(buf_12mp, format="JPEG", quality=85, exif=exif_obj.tobytes())
        buf_12mp.seek(0)
        with Image.open(buf_12mp) as im_12mp:
            prev_320 = prepare_portrait_preview(im_12mp, size=320, max_input_side=1024)
            assert prev_320.size == (320, 320) and prev_320.mode == "RGB"
            prev_arr = np.asarray(prev_320, dtype=np.int16)
            top_px = prev_arr[10, 160]
            bot_px = prev_arr[309, 160]
            assert top_px[0] > top_px[2] + 100, f"EXIF Orientation=6 chưa xoay đỏ lên trên: top={top_px}"
            assert bot_px[2] > bot_px[0] + 100, f"EXIF Orientation=6 chưa xoay xanh xuống dưới: bot={bot_px}"

            t_12mp = preprocess_uploaded_image(im_12mp, image_size=64)
            _assert_valid_tensor(t_12mp, (1, 3, 64, 64), "Preprocess-12MP-EXIF6")

        # 10) Kiểm tra build_app(preload_defaults=True) khởi tạo sẵn không cảnh báo
        blocks_pre = app.build_app(loader, preload_defaults=True)
        assert isinstance(blocks_pre, gr.Blocks)

        # 11) Kiểm tra align_face_for_celeba 3 tầng (2-Eye Align / Haar Calibrated / CenterCrop) & không viền đen
        import cv2
        test_raw_path = PROJECT_ROOT / "data" / "celeba" / "test" / "182641.jpg"
        if test_raw_path.is_file():
            with Image.open(test_raw_path) as raw_im:
                raw_arr = np.asarray(raw_im.convert("RGB"), dtype=np.uint8)
            padded = cv2.copyMakeBorder(raw_arr, 100, 80, 60, 140, cv2.BORDER_REFLECT_101)
            ph, pw = padded.shape[:2]
            rot_m = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), -12.0, 1.0)
            rot_arr = cv2.warpAffine(padded, rot_m, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            al1, ok1, st1 = align_face_for_celeba(Image.fromarray(rot_arr, mode="RGB"), out_size=320)
            assert ok1 and "2-Eye Align" in st1, f"Kỳ vọng 2-Eye Align, nhận: {st1}"
            assert al1.size == (320, 320) and al1.mode == "RGB"
            al1_arr = np.asarray(al1, dtype=np.float32)
            assert min(
                al1_arr[0, :, :].mean(), al1_arr[-1, :, :].mean(),
                al1_arr[:, 0, :].mean(), al1_arr[:, -1, :].mean(),
            ) > 10.0, "Phát hiện viền đen sau 2-Eye Align"

            # Kịch bản ảnh thật chỉ bắt được mặt (chưa đủ 2 mắt) sát mép nền sáng -> Haar Calibrated không viền đen
            tier2_path = PROJECT_ROOT / "data" / "celeba" / "test" / "182639.jpg"
            if tier2_path.is_file():
                with Image.open(tier2_path) as t2_im:
                    t2_rgb = t2_im.convert("RGB")
                light_bg = Image.new("RGB", (320, 320), (210, 210, 210))
                light_bg.paste(t2_rgb, (10, 10))
                al2, ok2, st2 = align_face_for_celeba(light_bg, out_size=320)
                assert ok2 and "Haar Calibrated" in st2, f"Kỳ vọng Haar Calibrated, nhận: {st2}"
                assert al2.size == (320, 320) and al2.mode == "RGB"
                al2_arr = np.asarray(al2, dtype=np.float32)
                assert al2_arr[:12, :12, :].mean() > 50.0, "Góc ngoài sau BORDER_REFLECT_101 không được bị pad đen"

        blank_img = Image.new("RGB", (300, 200), (180, 180, 180))
        al3, ok3, st3 = align_face_for_celeba(blank_img, out_size=320)
        assert (not ok3) and ("CenterCrop" in st3), f"Kỳ vọng CenterCrop fallback, nhận: {st3}"
        assert al3.size == (320, 320) and al3.mode == "RGB"

        print("[PASS] Test 4 (Import & Headless App Check): Khởi tạo app.py, ImageEditor/Slider và cả 4 tab thành công.")
    except Exception as exc:
        print(f"[FAIL] Test 4 (Import & Headless App Check): {exc}")
        raise

    print("\n[+] TẤT CẢ 4 KIỂM THỬ ĐỀU PASS 100%.")


if __name__ == "__main__":
    main()
