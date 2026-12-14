"""
scripts/e2e_test_demo.py - Kiểm thử End-to-End (E2E) trên server Gradio 6.33 đang chạy thật cho cả 5 Tab.

Khởi chạy app.py trên port riêng (mặc định 7865), tương tác trực tiếp qua HTTP/SSE API thật của Gradio
(/gradio_api/upload, /gradio_api/run/predict, /gradio_api/queue/join + /gradio_api/queue/data),
cô lập hoàn toàn file phiếu Tab 5 bằng biến môi trường HUMAN_EVAL_VOTES_CSV,
xác minh 0 Traceback/Error trong log server và 0 thay đổi trên outputs/logs/human_eval_votes.csv.

Chạy:
    py -3.14 scripts/e2e_test_demo.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import mimetypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request
import uuid

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_VOTES_CSV = PROJECT_ROOT / "outputs" / "logs" / "human_eval_votes.csv"


def _file_digest(path: Path) -> Tuple[bool, int, Optional[str]]:
    if not path.is_file():
        return False, 0, None
    data = path.read_bytes()
    lines = len(data.decode("utf-8", errors="replace").splitlines())
    return True, lines, hashlib.sha256(data).hexdigest()


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_filedata(path: str, orig_name: str, base_url: str) -> Dict[str, Any]:
    quoted = urllib.parse.quote(path, safe="")
    return {
        "path": path,
        "url": f"{base_url}/gradio_api/file={quoted}",
        "size": None,
        "orig_name": orig_name,
        "mime_type": mimetypes.guess_type(orig_name)[0] or "image/png",
        "is_stream": False,
        "meta": {"_type": "gradio.FileData"},
    }


def _upload_bytes(base_url: str, filename: str, content: bytes) -> Dict[str, Any]:
    boundary = f"----GradioE2E{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="files"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/gradio_api/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        paths = json.loads(resp.read().decode("utf-8"))
    if not isinstance(paths, list) or not paths:
        raise RuntimeError(f"Upload failed, unexpected response: {paths}")
    return _make_filedata(paths[0], filename, base_url)


def _fetch_pil(base_url: str, file_obj: Any, label: str) -> Image.Image:
    if not isinstance(file_obj, dict) or not (file_obj.get("url") or file_obj.get("path")):
        raise AssertionError(f"{label}: expected FileData dict, got {file_obj!r}")
    url = file_obj.get("url") or f"{base_url}/gradio_api/file={urllib.parse.quote(file_obj['path'], safe='')}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = resp.read()
    if not data:
        raise AssertionError(f"{label}: downloaded empty image from {url}")
    im = Image.open(BytesIO(data))
    im.load()
    if im.width <= 0 or im.height <= 0:
        raise AssertionError(f"{label}: invalid image size {im.size}")
    return im


class GradioLiveClient:
    """Thin Gradio 6.33 HTTP/SSE client preserving session_hash for gr.State."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session_hash = uuid.uuid4().hex[:12]
        with urllib.request.urlopen(f"{self.base_url}/config", timeout=10) as resp:
            self.cfg = json.loads(resp.read().decode("utf-8"))
        self.comp_by_id: Dict[int, Dict[str, Any]] = {c["id"]: c for c in self.cfg.get("components", [])}
        self.deps: List[Dict[str, Any]] = self.cfg.get("dependencies", [])

    def new_session(self) -> None:
        self.session_hash = uuid.uuid4().hex[:12]

    def find_dep(
        self,
        *,
        api_name: Optional[str] = None,
        target_value: Optional[str] = None,
        target_type: Optional[str] = None,
        trigger: Optional[str] = None,
        index_in_matches: int = 0,
    ) -> Dict[str, Any]:
        matches: List[Dict[str, Any]] = []
        for dep in self.deps:
            if api_name is not None and dep.get("api_name") != api_name:
                continue
            targs = dep.get("targets", [])
            if trigger is not None and not any(t[1] == trigger for t in targs):
                continue
            if target_type is not None:
                if not any(self.comp_by_id.get(t[0], {}).get("type") == target_type for t in targs):
                    continue
            if target_value is not None:
                if not any(self.comp_by_id.get(t[0], {}).get("props", {}).get("value") == target_value for t in targs):
                    continue
            matches.append(dep)
        if not matches:
            raise LookupError(
                f"No dependency matched api={api_name}, target_value={target_value}, target_type={target_type}, trigger={trigger}"
            )
        return matches[index_in_matches]

    def call(
        self,
        dep: Dict[str, Any],
        data: List[Any],
        event_data: Any = None,
        timeout: int = 180,
    ) -> List[Any]:
        payload = {
            "data": data,
            "event_data": event_data,
            "fn_index": dep["id"],
            "trigger_id": dep["targets"][0][0],
            "session_hash": self.session_hash,
        }
        if dep.get("queue") is False:
            req = urllib.request.Request(
                f"{self.base_url}/gradio_api/run/predict",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if "error" in res and res["error"]:
                raise RuntimeError(f"run/predict error on fn_index={dep['id']}: {res}")
            return res["data"]

        req = urllib.request.Request(
            f"{self.base_url}/gradio_api/queue/join",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            _ = json.loads(resp.read().decode("utf-8"))

        sse_url = f"{self.base_url}/gradio_api/queue/data?session_hash={self.session_hash}"
        with urllib.request.urlopen(sse_url, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                msg = json.loads(line[5:].strip())
                if msg.get("msg") == "process_completed":
                    if not msg.get("success", False):
                        raise RuntimeError(
                            f"queue process_completed failed on fn_index={dep['id']}: {msg}"
                        )
                    return msg["output"]["data"]
        raise RuntimeError(f"SSE stream ended without process_completed for fn_index={dep['id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E test suite for live Gradio 5-tab demo")
    parser.add_argument("--port", type=int, default=7865)
    args = parser.parse_args()

    votes_before = _file_digest(REAL_VOTES_CSV)
    print(f"[*] Real votes CSV before: exists={votes_before[0]}, lines={votes_before[1]}, sha256={votes_before[2]}")

    results: List[Tuple[str, str, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))

    with tempfile.TemporaryDirectory(prefix="e2e_demo_") as tmp_dir:
        tmp_csv = Path(tmp_dir) / "human_eval_votes_e2e.csv"
        env = os.environ.copy()
        env["HUMAN_EVAL_VOTES_CSV"] = str(tmp_csv)
        env["PYTHONUNBUFFERED"] = "1"

        log_lines: List[str] = []
        proc = subprocess.Popen(
            [sys.executable, "-u", str(PROJECT_ROOT / "app.py"), "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def _drain_logs() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                log_lines.append(line.rstrip("\r\n"))

        log_thread = threading.Thread(target=_drain_logs, daemon=True)
        log_thread.start()

        base_url = f"http://127.0.0.1:{args.port}"
        try:
            ready = False
            for _ in range(120):
                try:
                    with urllib.request.urlopen(f"{base_url}/config", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("Gradio server failed to start:\n" + "\n".join(log_lines[-60:]))

            client = GradioLiveClient(base_url)

            # ------------------------------------------------------------------
            # 0. Verify Initial Config Defaults (Steps = 100 & DDIM-100)
            # ------------------------------------------------------------------
            comp_by_id = client.comp_by_id
            ve_bu_dep = client.find_dep(target_value="Vẽ bù", trigger="click")
            studio_dep = client.find_dep(target_value="Sinh ảnh", trigger="click", index_in_matches=1)

            inpaint_steps_comp = comp_by_id[ve_bu_dep["inputs"][1]]
            inpaint_info_comp = comp_by_id[ve_bu_dep["outputs"][2]]
            studio_steps_comp = comp_by_id[studio_dep["inputs"][1]]
            studio_info_comp = comp_by_id[studio_dep["outputs"][2]]

            assert inpaint_steps_comp["props"]["value"] == 100, f"RePaint default Steps != 100: {inpaint_steps_comp['props']}"
            assert "DDIM-100" in inpaint_info_comp["props"]["value"], f"RePaint initial status missing DDIM-100: {inpaint_info_comp['props']['value']}"
            assert studio_steps_comp["props"]["value"] == 100, f"Studio default Steps != 100: {studio_steps_comp['props']}"
            assert "DDIM-100" in studio_info_comp["props"]["value"], f"Studio initial status missing DDIM-100: {studio_info_comp['props']['value']}"
            record("Defaults Sync (RePaint & Studio Steps=100, DDIM-100)", True, "UI sliders=100 & status=DDIM-100")

            # ------------------------------------------------------------------
            # 1. Tab 1 — So sánh 4 nguồn
            # ------------------------------------------------------------------
            cmp_rand_dep = client.find_dep(target_value="Ngẫu nhiên", trigger="click", index_in_matches=0)
            cmp_run_dep = client.find_dep(target_value="Sinh ảnh", trigger="click", index_in_matches=0)

            rand_seed_out = client.call(cmp_rand_dep, [])
            assert isinstance(rand_seed_out[0], (int, float))

            out_cmp4 = client.call(cmp_run_dep, [4, 42])
            for i, name in enumerate(("Real", "VAE", "DCGAN", "DDPM")):
                _fetch_pil(base_url, out_cmp4[i], f"Tab1-4-{name}")
            assert "Đối chứng" in out_cmp4[4] and "FID" in out_cmp4[7] and "<table" in out_cmp4[8]

            out_cmp8 = client.call(cmp_run_dep, [8, 123])
            for i, name in enumerate(("Real", "VAE", "DCGAN", "DDPM")):
                _fetch_pil(base_url, out_cmp8[i], f"Tab1-8-{name}")
            record("Tab 1 (So sánh 4 nguồn: 4 & 8 ảnh + Ngẫu nhiên)", True, "4/4 grids valid, table rendered")

            # ------------------------------------------------------------------
            # 2A. Tab 2A — RePaint (Presets, Slider Switch, Clear, Upload Race, Real/Non-Face Upload)
            # ------------------------------------------------------------------
            strip_dep = client.find_dep(api_name="_on_sample_strip_select")
            upload_dep = client.find_dep(api_name="_on_portrait_upload")
            slider_dep = client.find_dep(api_name="select_slider_pair")
            clear_dep = client.find_dep(target_value="Xóa", trigger="click")
            preset_buttons = ["Mắt", "Miệng", "Giữa", "Nửa mặt", "Che hết"]

            # Select sample 0
            strip_out = client.call(strip_dep, [], event_data={"index": 0, "value": None})
            ed_val = strip_out[0]
            assert isinstance(ed_val, dict) and ed_val.get("background") is not None

            # Test all 5 presets + Vẽ bù with default Steps=100
            for preset in preset_buttons:
                p_dep = client.find_dep(target_value=preset, trigger="click")
                p_out = client.call(p_dep, [None])
                ed_preset = p_out[0]
                # Simulate browser exporting canvas PNGs via /gradio_api/upload
                bg_img = _fetch_pil(base_url, ed_preset["background"], f"Preset-{preset}-bg")
                comp_img = _fetch_pil(base_url, ed_preset["composite"], f"Preset-{preset}-comp")
                bg_fd = _upload_bytes(base_url, "background.png", _pil_to_png_bytes(bg_img))
                comp_fd = _upload_bytes(base_url, "composite.png", _pil_to_png_bytes(comp_img))
                browser_ed = {"background": bg_fd, "layers": [], "composite": comp_fd}

                res = client.call(ve_bu_dep, [browser_ed, 100, 1.0, 3, 42, 1, "Ảnh gốc ↔ Vẽ bù", None, None])
                _fetch_pil(base_url, res[0][0], f"RePaint-{preset}-slider0")
                _fetch_pil(base_url, res[0][1], f"RePaint-{preset}-slider1")
                assert len(res[1]) == 3, f"Expected 3 gallery items for {preset}, got {len(res[1])}"
                assert "DDIM-100" in res[2], f"Expected DDIM-100 in status for {preset}, got {res[2]}"
            record("Tab 2A (RePaint Presets: Mắt/Miệng/Giữa/Nửa mặt/Che hết @ DDIM-100)", True, "All 5 presets PASS")

            # Slider mode toggle
            pair_masked = client.call(slider_dep, ["Đã che ↔ Vẽ bù", None])[0]
            _fetch_pil(base_url, pair_masked[0], "Slider-Masked-0")
            _fetch_pil(base_url, pair_masked[1], "Slider-Masked-1")
            pair_orig = client.call(slider_dep, ["Ảnh gốc ↔ Vẽ bù", None])[0]
            _fetch_pil(base_url, pair_orig[0], "Slider-Orig-0")
            _fetch_pil(base_url, pair_orig[1], "Slider-Orig-1")
            record("Tab 2A (Chuyển đổi ImageSlider Ảnh gốc ↔ Vẽ bù / Đã che ↔ Vẽ bù)", True)

            # Stress-test duplicate SHA256 concurrent /gradio_api/upload + immediate Vẽ bù (Steps=50 & Steps=100)
            p_eye_out = client.call(client.find_dep(target_value="Mắt", trigger="click"), [None])[0]
            bg_bytes = _pil_to_png_bytes(_fetch_pil(base_url, p_eye_out["background"], "Race-bg"))
            comp_bytes = _pil_to_png_bytes(_fetch_pil(base_url, p_eye_out["composite"], "Race-comp"))
            for step_val in (50, 100, 50, 100):
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [
                        pool.submit(_upload_bytes, base_url, "background.png", bg_bytes),
                        pool.submit(_upload_bytes, base_url, "composite.png", comp_bytes),
                        pool.submit(_upload_bytes, base_url, "background.png", bg_bytes),
                        pool.submit(_upload_bytes, base_url, "composite.png", comp_bytes),
                    ]
                    fds = [f.result() for f in futs]
                ed_race = {"background": fds[0], "layers": [], "composite": fds[1]}
                res_step = client.call(ve_bu_dep, [ed_race, step_val, 1.0, 3, 42, 1, "Ảnh gốc ↔ Vẽ bù", None, None])
                _fetch_pil(base_url, res_step[0][1], f"Race-Steps-{step_val}")
                assert f"DDIM-{step_val}" in res_step[2], f"Expected DDIM-{step_val}, got {res_step[2]}"
            record("Tab 2A (Windows Concurrent Duplicate Upload Race + Steps 50↔100)", True, "4x concurrent re-upload cycles PASS")

            # Click Xóa -> Vẽ bù (empty mask graceful handling)
            clr_out = client.call(clear_dep, [None])
            res_empty = client.call(ve_bu_dep, [clr_out[0], 100, 1.0, 3, 42, 1, "Ảnh gốc ↔ Vẽ bù", None, None])
            assert "Chưa có vùng che (0%)" in res_empty[2], f"Expected empty mask status, got {res_empty[2]}"
            record("Tab 2A (Nút Xóa -> Vẽ bù khi mask trống)", True, "Graceful 0% status without error")

            # Upload real CelebA portrait (178x218) via UploadButton -> auto-crop -> brush stroke -> Vẽ bù
            real_portrait_path = PROJECT_ROOT / "data" / "celeba" / "test" / "182641.jpg"
            with Image.open(real_portrait_path) as im_real:
                real_png_bytes = _pil_to_png_bytes(im_real.convert("RGB"))
            real_fd = _upload_bytes(base_url, "portrait_178x218.png", real_png_bytes)
            up_out = client.call(upload_dep, [real_fd])
            assert isinstance(up_out[3], str) and ("2-Eye Align" in up_out[3] or "Haar Calibrated" in up_out[3]), f"Unexpected align status: {up_out[3]}"

            aligned_bg_fd = up_out[0]["background"]
            aligned_pil = _fetch_pil(base_url, aligned_bg_fd, "Aligned-Portrait")
            brush_layer = Image.new("RGBA", aligned_pil.size, (0, 0, 0, 0))
            ImageDraw.Draw(brush_layer).rectangle([90, 110, 230, 180], fill=(17, 24, 39, 255))
            comp_with_brush = Image.alpha_composite(aligned_pil.convert("RGBA"), brush_layer)
            layer_fd = _upload_bytes(base_url, "layer_0.png", _pil_to_png_bytes(brush_layer))
            comp_brush_fd = _upload_bytes(base_url, "composite.png", _pil_to_png_bytes(comp_with_brush))
            res_up_real = client.call(
                ve_bu_dep,
                [{"background": aligned_bg_fd, "layers": [layer_fd], "composite": comp_brush_fd}, 100, 1.0, 3, 42, 1, "Ảnh gốc ↔ Vẽ bù", None, None],
            )
            _fetch_pil(base_url, res_up_real[0][1], "Upload-Real-Inpaint")
            assert "DDIM-100" in res_up_real[2] and "Che " in res_up_real[2]
            record("Tab 2A (UploadButton ảnh chân dung 178×218 + tô cọ tay + Vẽ bù)", True, "Aligned & inpainted cleanly")

            # Upload non-face image (300x200) via UploadButton -> CenterCrop fallback -> brush stroke -> Vẽ bù
            blank_nonface = Image.new("RGB", (300, 200), (160, 175, 190))
            ImageDraw.Draw(blank_nonface).rectangle([40, 40, 260, 160], fill=(100, 120, 140))
            nonface_fd = _upload_bytes(base_url, "nonface.png", _pil_to_png_bytes(blank_nonface))
            nf_out = client.call(upload_dep, [nonface_fd])
            assert "CenterCrop" in nf_out[3], f"Expected CenterCrop fallback, got {nf_out[3]}"
            nf_bg_fd = nf_out[0]["background"]
            nf_comp_fd = _upload_bytes(
                base_url,
                "composite.png",
                _pil_to_png_bytes(Image.alpha_composite(_fetch_pil(base_url, nf_bg_fd, "NF-bg").convert("RGBA"), brush_layer)),
            )
            res_nf = client.call(
                ve_bu_dep,
                [{"background": nf_bg_fd, "layers": [layer_fd], "composite": nf_comp_fd}, 100, 1.0, 3, 42, 1, "Ảnh gốc ↔ Vẽ bù", None, None],
            )
            _fetch_pil(base_url, res_nf[0][1], "Upload-NonFace-Inpaint")
            record("Tab 2A (Upload ảnh không có khuôn mặt -> CenterCrop + Vẽ bù)", True)

            # ------------------------------------------------------------------
            # 2B. Tab 2B — Quá trình khử nhiễu (DDIM-100 EMA, DDIM-50 No-EMA ODE, DDPM-500)
            # ------------------------------------------------------------------
            sampler_radio_dep = client.find_dep(target_value="DDIM", trigger="change")
            _ = client.call(sampler_radio_dep, ["DDPM-500"])
            _ = client.call(sampler_radio_dep, ["DDIM"])

            st1 = client.call(studio_dep, ["DDIM", 100, 1.0, True, 42, 2])
            _fetch_pil(base_url, st1[0], "Studio-DDIM100-grid")
            _fetch_pil(base_url, st1[1], "Studio-DDIM100-traj")
            assert "DDIM-100" in st1[2] and "EMA Bật" in st1[2]

            st2 = client.call(studio_dep, ["DDIM", 50, 0.0, False, 42, 1])
            _fetch_pil(base_url, st2[0], "Studio-DDIM50-NoEMA-grid")
            _fetch_pil(base_url, st2[1], "Studio-DDIM50-NoEMA-traj")
            assert "DDIM-50" in st2[2] and "EMA Tắt" in st2[2]

            st3 = client.call(studio_dep, ["DDPM-500", 100, 1.0, True, 42, 1])
            _fetch_pil(base_url, st3[0], "Studio-DDPM500-grid")
            _fetch_pil(base_url, st3[1], "Studio-DDPM500-traj")
            assert "DDPM-500" in st3[2]
            record("Tab 2B (Quá trình khử nhiễu: DDIM-100 EMA, DDIM-50 ODE No-EMA, DDPM-500)", True)

            # ------------------------------------------------------------------
            # 3. Tab 3 — VAE (Sinh mẫu, Tái tạo + Thuộc tính + Đặt lại, Nội suy SLERP)
            # ------------------------------------------------------------------
            vae_gen_dep = client.find_dep(target_value="Sinh mẫu VAE", trigger="click")
            vae_sel_dep = client.find_dep(api_name="reconstruct_selected")
            vae_attr_dep = client.find_dep(api_name="compare", trigger="release")
            vae_reset_dep = client.find_dep(target_value="Đặt lại thuộc tính", trigger="click")
            vae_walk_dep = client.find_dep(target_value="Tạo dải 7 ảnh", trigger="click")

            vg = client.call(vae_gen_dep, [4, 42])
            _fetch_pil(base_url, vg[0], "VAE-Gen")
            assert "FID" in vg[1]

            vsel = client.call(vae_sel_dep, [0, 0, 0], event_data={"index": 2, "value": None})
            assert len(vsel[1]) == 3
            for idx_g, gitem in enumerate(vsel[1]):
                _fetch_pil(base_url, gitem["image"], f"VAE-Sel-{idx_g}")

            vattr = client.call(vae_attr_dep, [None, 1.5, 1.2, -1.0])
            assert len(vattr[0]) == 3
            for idx_g, gitem in enumerate(vattr[0]):
                _fetch_pil(base_url, gitem["image"], f"VAE-Edit-{idx_g}")

            vrst = client.call(vae_reset_dep, [None])
            assert vrst[0] == 0 and vrst[1] == 0 and vrst[2] == 0 and len(vrst[3]) == 3

            vwalk = client.call(vae_walk_dep, [42, 123])
            _fetch_pil(base_url, vwalk[0], "VAE-SLERP")
            record("Tab 3 (VAE: Sinh mẫu, Chọn ảnh, Thuộc tính, Đặt lại, SLERP 7 ảnh)", True)

            # ------------------------------------------------------------------
            # 4. Tab 4 — DCGAN Studio (Sinh mẫu, Truncation, Nội suy, Epoch)
            # ------------------------------------------------------------------
            dc_mode_dep = client.find_dep(target_value="Sinh mẫu", trigger="change")
            dc_gen_dep = client.find_dep(target_value="Sinh mẫu DCGAN", trigger="click")
            dc_trunc_dep = client.find_dep(target_value="Sinh 8 ảnh", trigger="click")
            dc_walk_dep = client.find_dep(target_value="Nội suy A → B", trigger="click")
            dc_prog_dep = client.find_dep(target_value="So sánh 15 → 20 → 25", trigger="click")

            for m_name in ("Sinh mẫu", "Truncation", "Nội suy", "Epoch"):
                _ = client.call(dc_mode_dep, [m_name])

            dg = client.call(dc_gen_dep, [4, 42])
            _fetch_pil(base_url, dg[0], "DCGAN-Gen")

            for psi_val in (0.6, 1.0, 1.2):
                dt = client.call(dc_trunc_dep, [psi_val, 42])
                _fetch_pil(base_url, dt[0], f"DCGAN-Trunc-{psi_val}")
                assert f"ψ = {psi_val:.1f}" in dt[1]

            for meth in ("slerp", "linear"):
                dw = client.call(dc_walk_dep, [7, 123, 8, meth])
                _fetch_pil(base_url, dw[0], f"DCGAN-Walk-{meth}")

            dp = client.call(dc_prog_dep, [42, 2])
            _fetch_pil(base_url, dp[0], "DCGAN-Epoch")
            assert "epoch 15" in dp[1] and "epoch 25" in dp[1]
            record("Tab 4 (DCGAN Studio: Sinh mẫu, Truncation 0.6/1.0/1.2, SLERP/LERP, Epoch 15→20→25)", True)

            # ------------------------------------------------------------------
            # 5. Tab 5 — Đánh giá mù (Isolated Temp CSV)
            # ------------------------------------------------------------------
            he_start_dep = client.find_dep(target_value="Bắt đầu / Phiên mới", trigger="click")
            he_real_dep = client.find_dep(target_value="Ảnh Thật", trigger="click")
            he_fake_dep = client.find_dep(target_value="AI Sinh", trigger="click")
            he_next_dep = client.find_dep(target_value="Tiếp theo →", trigger="click")
            he_refresh_dep = client.find_dep(target_value="Làm mới kết quả", trigger="click")

            s20 = client.call(he_start_dep, ["e2e_tester", 20])
            _fetch_pil(base_url, s20[1], "Blind-20-Img1")
            assert "Ảnh 1 / 20" in s20[2]

            _ = client.call(he_real_dep, [None])
            n1 = client.call(he_next_dep, [None, 4])
            _fetch_pil(base_url, n1[1], "Blind-20-Img2")
            assert "Ảnh 2 / 20" in n1[2]

            _ = client.call(he_fake_dep, [None])
            n2 = client.call(he_next_dep, [None, 2])
            assert "Tổng số phiếu: <strong>2</strong>" in n2[5]

            ref = client.call(he_refresh_dep, [])
            assert "Tổng số phiếu: <strong>2</strong>" in ref[0]

            s40 = client.call(he_start_dep, ["e2e_tester_40", 40])
            _fetch_pil(base_url, s40[1], "Blind-40-Img1")
            assert "Ảnh 1 / 40" in s40[2]
            assert tmp_csv.is_file() and len(tmp_csv.read_text(encoding="utf-8").splitlines()) == 3
            record("Tab 5 (Đánh giá mù: phiên 20 & 40 ảnh, 2 phiếu mẫu, bảng tổng hợp, CSV tạm cô lập)", True)

        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_thread.join(timeout=2)

    # Check server logs for any traceback / error
    full_log = "\n".join(log_lines)
    bad_markers = [m for m in ("Traceback", "ComponentProcessingError", "UnidentifiedImageError") if m in full_log]
    assert not bad_markers, f"Server log contained unexpected errors ({bad_markers}):\n{full_log[-3000:]}"
    record("Server Log Cleanliness (0 Traceback / 0 ComponentProcessingError)", True, f"{len(log_lines)} log lines scanned")

    # Verify real votes CSV untouched
    votes_after = _file_digest(REAL_VOTES_CSV)
    assert votes_before == votes_after, f"Real votes CSV modified! before={votes_before}, after={votes_after}"
    record("Votes CSV Safety (sha256 & line count unchanged)", True, f"lines={votes_after[1]}, sha256={votes_after[2]}")

    print(f"\n[+] HOÀN TẤT E2E: {len(results)}/{len(results)} CHECKS PASS.")


if __name__ == "__main__":
    main()
