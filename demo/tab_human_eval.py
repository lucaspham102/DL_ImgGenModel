"""
demo/tab_human_eval.py - Tab 5: Đánh giá mù bằng mắt người (Blind Human Evaluation)
phục vụ chấm trực tiếp trên điện thoại qua QR khi thuyết trình.

- Bộ 40 ảnh cố định (seed=42) lưu trong outputs/human_eval_pack/ kèm manifest.json:
  10 Real (CelebA Test) + 10 VAE + 10 DCGAN + 10 DDPM (DDIM-100, eta=1.0, EMA).
- Ghi phiếu an toàn đa người dùng bằng threading.Lock vào outputs/logs/human_eval_votes.csv.
- Accordion kết quả real-time tính Fooling Rate (%) và Mean MOS ± 95% CI cho từng nguồn.

Tạo pack từ CLI:
    py -3.14 -m demo.tab_human_eval --build-pack
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import random
import threading
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image
from scipy import stats
import torch

from demo.model_loader import PROJECT_ROOT, ModelLoader, get_model_loader, tensor_to_pil

PACK_DIR = PROJECT_ROOT / "outputs" / "human_eval_pack"
MANIFEST_PATH = PACK_DIR / "manifest.json"
VOTES_CSV_PATH = Path(
    os.environ.get("HUMAN_EVAL_VOTES_CSV")
    or (PROJECT_ROOT / "outputs" / "logs" / "human_eval_votes.csv")
)
SOURCE_ORDER = ["Real", "VAE", "DCGAN", "DDPM"]
_CSV_LOCK = threading.Lock()
_PACK_CACHE: Optional[Tuple[List[Dict[str, Any]], Dict[str, Image.Image]]] = None


def build_human_eval_pack(
    loader: Optional[ModelLoader] = None,
    seed: int = 42,
    per_source: int = 10,
    upscale: int = 256,
    overwrite: bool = False,
) -> Path:
    """
    Sinh cố định 40 ảnh (10 Real, 10 VAE, 10 DCGAN, 10 DDPM DDIM-100 η=1.0 EMA),
    xáo trộn tên mù item_01.png .. item_40.png và ghi outputs/human_eval_pack/manifest.json.
    """
    global _PACK_CACHE
    if MANIFEST_PATH.is_file() and not overwrite:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        items = manifest.get("items") or []
        if len(items) == per_source * 4 and all((PACK_DIR / it["filename"]).is_file() for it in items):
            return MANIFEST_PATH

    loader = loader or get_model_loader()
    os.makedirs(PACK_DIR, exist_ok=True)
    for old_png in PACK_DIR.glob("*.png"):
        old_png.unlink()

    with torch.inference_mode():
        real_batch = loader.get_real_celeba_batch(per_source, seed=seed)

        vae = loader.get_vae()
        gen_v = torch.Generator(device=loader.device).manual_seed(seed)
        vae_batch = vae.decode(torch.randn(per_source, vae.latent_dim, generator=gen_v, device=loader.device)).cpu()

        dcgan = loader.get_dcgan()
        gen_g = torch.Generator(device=loader.device).manual_seed(seed)
        dcgan_batch = dcgan.generator(torch.randn(per_source, dcgan.nz, generator=gen_g, device=loader.device)).cpu()

        ddpm = loader.get_ddpm(use_ema=True)
        ddpm_batch, _ = ddpm.sample_with_trajectory(
            num_samples=per_source,
            device=loader.device,
            sampler="ddim",
            sample_steps=100,
            eta=1.0,
            seed=seed,
        )
        ddpm_batch = ddpm_batch.cpu()

    raw_pool: List[Tuple[str, int, torch.Tensor]] = []
    for src, batch in (
        ("Real", real_batch),
        ("VAE", vae_batch),
        ("DCGAN", dcgan_batch),
        ("DDPM", ddpm_batch),
    ):
        for idx in range(per_source):
            raw_pool.append((src, idx, batch[idx]))

    rng = random.Random(seed)
    rng.shuffle(raw_pool)

    items_meta: List[Dict[str, Any]] = []
    for pos, (src, src_idx, tensor) in enumerate(raw_pool, start=1):
        img_id = f"item_{pos:02d}"
        filename = f"{img_id}.png"
        pil_img = tensor_to_pil(tensor, upscale=upscale)
        pil_img.save(PACK_DIR / filename, format="PNG")
        items_meta.append(
            {
                "img_id": img_id,
                "filename": filename,
                "true_model": src,
                "source_index": src_idx,
            }
        )

    manifest_data = {
        "seed": seed,
        "per_source": per_source,
        "total_images": len(items_meta),
        "upscale": upscale,
        "ddpm_config": "DDIM-100, eta=1.0, EMA",
        "items": items_meta,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)

    _PACK_CACHE = None
    return MANIFEST_PATH


def load_human_eval_pack(loader: Optional[ModelLoader] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Image.Image]]:
    """Nạp và cache bộ 40 ảnh PIL + metadata ánh xạ img_id -> true_model."""
    global _PACK_CACHE
    if _PACK_CACHE is not None:
        return _PACK_CACHE

    if not MANIFEST_PATH.is_file():
        build_human_eval_pack(loader=loader, seed=42)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    items = manifest.get("items") or []
    images_by_id: Dict[str, Image.Image] = {}
    for item in items:
        img_path = PACK_DIR / item["filename"]
        with Image.open(img_path) as im:
            images_by_id[item["img_id"]] = im.convert("RGB")

    _PACK_CACHE = (items, images_by_id)
    return _PACK_CACHE


def append_vote_csv(
    rater_id: str,
    img_id: str,
    true_model: str,
    guessed_real: bool,
    mos_score: int,
    csv_path: Path = VOTES_CSV_PATH,
) -> None:
    """Ghi 1 phiếu đánh giá mù vào CSV với thread-lock an toàn cho nhiều người chấm song song."""
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    clean_rater = (rater_id or "anonymous").strip()[:40] or "anonymous"
    row = [ts, clean_rater, img_id, true_model, int(bool(guessed_real)), int(mos_score)]

    with _CSV_LOCK:
        os.makedirs(csv_path.parent, exist_ok=True)
        need_header = (not csv_path.is_file()) or (csv_path.stat().st_size == 0)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if need_header:
                writer.writerow(["timestamp", "rater_id", "img_id", "true_model", "guessed_real", "mos_score"])
            writer.writerow(row)


def compute_human_eval_stats(csv_path: Path = VOTES_CSV_PATH) -> Dict[str, Any]:
    """Đọc toàn bộ phiếu CSV và tính Fooling Rate (%) cùng Mean MOS ± 95% CI cho từng nguồn."""
    grouped: Dict[str, Dict[str, List[float]]] = {
        src: {"guessed_real": [], "mos": []} for src in SOURCE_ORDER
    }
    raters = set()
    total_votes = 0

    if csv_path.is_file():
        with _CSV_LOCK:
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    src = row.get("true_model", "")
                    if src not in grouped:
                        continue
                    try:
                        gr_val = int(row["guessed_real"])
                        mos_val = float(row["mos_score"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    grouped[src]["guessed_real"].append(gr_val)
                    grouped[src]["mos"].append(mos_val)
                    raters.add(row.get("rater_id", ""))
                    total_votes += 1

    per_source: Dict[str, Dict[str, Any]] = {}
    for src in SOURCE_ORDER:
        g_list = grouped[src]["guessed_real"]
        m_list = grouped[src]["mos"]
        n = len(m_list)
        if n == 0:
            per_source[src] = {
                "n": 0,
                "fooling_rate_pct": None,
                "mos_mean": None,
                "mos_ci95": None,
            }
            continue
        fool_pct = 100.0 * float(np.mean(g_list))
        mos_arr = np.asarray(m_list, dtype=np.float64)
        mos_mean = float(mos_arr.mean())
        if n >= 2:
            sd = float(mos_arr.std(ddof=1))
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            ci95 = t_crit * sd / math.sqrt(n)
        else:
            ci95 = None
        per_source[src] = {
            "n": n,
            "fooling_rate_pct": fool_pct,
            "mos_mean": mos_mean,
            "mos_ci95": ci95,
        }

    return {
        "total_votes": total_votes,
        "unique_raters": len([r for r in raters if r]),
        "sources": per_source,
    }


def render_results_html(csv_path: Path = VOTES_CSV_PATH) -> str:
    """Dựng bảng kết quả real-time chuẩn monochrome mobile-first."""
    summary = compute_human_eval_stats(csv_path)
    total_votes = summary["total_votes"]
    unique_raters = summary["unique_raters"]

    label_map = {
        "Real": "Real (CelebA)",
        "VAE": "VAE (z=128)",
        "DCGAN": "DCGAN (Ep 25)",
        "DDPM": "DDPM (DDIM-100)",
    }

    rows_html = []
    for src in SOURCE_ORDER:
        st = summary["sources"][src]
        n = st["n"]
        if n == 0:
            fool_str = "—"
            mos_str = "—"
        else:
            fool_str = f"{st['fooling_rate_pct']:.1f}%"
            if st["mos_ci95"] is not None:
                mos_str = f"{st['mos_mean']:.2f} ± {st['mos_ci95']:.2f}"
            else:
                mos_str = f"{st['mos_mean']:.2f} ± —"

        rows_html.append(
            f"<tr>"
            f"<td>{html.escape(label_map[src])}</td>"
            f"<td>{n}</td>"
            f"<td>{fool_str}</td>"
            f"<td>{mos_str}</td>"
            f"</tr>"
        )

    return (
        f'<div class="card-sub" style="margin:0 0 8px 0;">'
        f"Tổng số phiếu: <strong>{total_votes}</strong> · Người chấm: <strong>{unique_raters}</strong>"
        f"</div>"
        '<table class="bench-table eval-table">'
        "<thead><tr>"
        "<th>Nguồn ảnh</th>"
        "<th>Phiếu</th>"
        "<th>Chọn Ảnh Thật (%)</th>"
        "<th>MOS ± 95% CI</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        '<div class="card-sub">'
        "Với Real (CelebA), cột (%) là tỷ lệ nhận đúng ảnh thật; với VAE/DCGAN/DDPM là "
        "<strong>Fooling Rate</strong> (tỷ lệ đánh lừa người xem là ảnh thật). MOS chấm từ 1–5."
        "</div>"
    )


def _new_session_state(nickname: str, items: List[Dict[str, Any]], session_size: int = 20) -> Dict[str, Any]:
    target = int(session_size)
    if 0 < target < len(items):
        by_src: Dict[str, List[str]] = {src: [] for src in SOURCE_ORDER}
        for it in items:
            src = it.get("true_model")
            if src in by_src:
                by_src[src].append(it["img_id"])
        per_src = max(1, target // len(SOURCE_ORDER))
        order: List[str] = []
        for src in SOURCE_ORDER:
            pool = by_src[src]
            k = min(per_src, len(pool))
            order.extend(random.sample(pool, k))
    else:
        order = [it["img_id"] for it in items]

    random.shuffle(order)
    clean_nick = (nickname or "").strip()[:40] or f"guest_{random.randint(1000, 9999)}"
    return {
        "rater_id": clean_nick,
        "order": order,
        "total": len(order),
        "idx": 0,
        "selected_guess": None,
    }


def _choice_badge(selected_guess: Optional[bool]) -> str:
    if selected_guess is True:
        return '<div class="card-sub">Lựa chọn hiện tại: <strong>Ảnh Thật</strong></div>'
    if selected_guess is False:
        return '<div class="card-sub">Lựa chọn hiện tại: <strong>AI Sinh</strong></div>'
    return '<div class="card-sub">Hãy chọn <strong>Ảnh Thật</strong> hoặc <strong>AI Sinh</strong> rồi bấm <strong>Tiếp theo</strong>.</div>'


def _progress_html(state: Dict[str, Any]) -> str:
    idx = int(state["idx"])
    total = int(state.get("total", len(state.get("order") or [])))
    rater = html.escape(state["rater_id"])
    if idx >= total:
        return (
            f'<div class="card-title" style="margin-bottom:4px;">Hoàn thành {total}/{total} ảnh · {rater}</div>'
            '<div class="card-sub">Cảm ơn bạn đã tham gia đánh giá mù! Bạn có thể bấm "Bắt đầu / Phiên mới" để làm lượt khác.</div>'
        )
    return (
        f'<div class="card-title" style="margin-bottom:4px;">Ảnh {idx + 1} / {total} · Người chấm: {rater}</div>'
        '<div class="card-sub">Nhận xét nhanh: khuôn mặt này là ảnh chụp thật hay do AI sinh ra?</div>'
    )


def build_human_eval_tab(loader: ModelLoader) -> None:
    """Dựng Tab 5: Đánh giá mù bằng mắt người (mặc định Mini Human Eval 20 ảnh cân bằng 5/nguồn)."""
    items, images_by_id = load_human_eval_pack(loader=loader)
    item_by_id = {it["img_id"]: it for it in items}

    init_state = _new_session_state("", items, session_size=20)
    init_img = images_by_id[init_state["order"][0]]

    session_state = gr.State(value=init_state)

    with gr.Row(equal_height=False, elem_classes=["control-bar"]):
        nickname_box = gr.Textbox(
            value="",
            placeholder="Nhập nickname ngắn (vd: Minh, Lan...)",
            label="Nickname",
            max_lines=1,
            scale=2,
            min_width=160,
        )
        mode_radio = gr.Radio(
            choices=[("Nhanh (20 ảnh · ~60–90s)", 20), ("Đầy đủ (40 ảnh)", 40)],
            value=20,
            label="Số ảnh mỗi phiên",
            show_label=True,
            container=True,
            scale=2,
        )
        start_btn = gr.Button("Bắt đầu / Phiên mới", variant="secondary", scale=1, min_width=140,
                              elem_classes=["secondary-btn"])

    with gr.Column(elem_classes=["mono-card"]):
        progress_html = gr.HTML(value=_progress_html(init_state))
        eval_image = gr.Image(
            value=init_img,
            type="pil",
            show_label=False,
            buttons=[],
            container=False,
            interactive=False,
            height=280,
            elem_classes=["clean-img", "eval-face"],
        )

        with gr.Row():
            btn_real = gr.Button("Ảnh Thật", variant="secondary", scale=1, min_width=120,
                                 elem_classes=["secondary-btn"])
            btn_fake = gr.Button("AI Sinh", variant="secondary", scale=1, min_width=120,
                                 elem_classes=["secondary-btn"])

        choice_html = gr.HTML(value=_choice_badge(None))

        mos_radio = gr.Radio(
            choices=[1, 2, 3, 4, 5],
            value=3,
            label="MOS (1–5: Độ tự nhiên & cân đối khuôn mặt)",
            show_label=True,
            container=True,
        )
        next_btn = gr.Button("Tiếp theo →", variant="primary")

    with gr.Accordion("📊 Kết quả tổng hợp (Dành cho nhóm thuyết trình)", open=False):
        refresh_btn = gr.Button("Làm mới kết quả", variant="secondary", size="sm",
                                elem_classes=["secondary-btn"])
        results_html = gr.HTML(value=render_results_html())

    def _on_start_session(nick: str, session_size: int):
        st = _new_session_state(nick, items, session_size=int(session_size or 20))
        first_img = images_by_id[st["order"][0]]
        return (
            st,
            first_img,
            _progress_html(st),
            _choice_badge(None),
            gr.update(value=3),
            gr.update(interactive=True),
        )

    def _on_pick_guess(guess_is_real: bool, st: Dict[str, Any]):
        total = int(st.get("total", len(st.get("order") or [])))
        if st["idx"] >= total:
            return st, _choice_badge(st["selected_guess"])
        new_st = dict(st)
        new_st["selected_guess"] = bool(guess_is_real)
        return new_st, _choice_badge(new_st["selected_guess"])

    def _on_next(st: Dict[str, Any], mos_val: Any):
        idx = int(st["idx"])
        total = int(st.get("total", len(st.get("order") or [])))
        if idx >= total:
            gr.Info(f"Phiên đánh giá đã hoàn thành {total}/{total} ảnh.")
            return (
                st,
                gr.skip(),
                _progress_html(st),
                _choice_badge(None),
                gr.skip(),
                render_results_html(),
                gr.update(interactive=False),
            )

        if st.get("selected_guess") is None:
            gr.Warning("Vui lòng chọn 'Ảnh Thật' hoặc 'AI Sinh' trước khi bấm Tiếp theo.")
            return (
                st,
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
            )

        img_id = st["order"][idx]
        true_model = item_by_id[img_id]["true_model"]
        mos_int = max(1, min(5, int(mos_val or 3)))
        append_vote_csv(
            rater_id=st["rater_id"],
            img_id=img_id,
            true_model=true_model,
            guessed_real=bool(st["selected_guess"]),
            mos_score=mos_int,
        )

        next_idx = idx + 1
        new_st = dict(st)
        new_st["idx"] = next_idx
        new_st["selected_guess"] = None

        if next_idx < total:
            next_img = images_by_id[new_st["order"][next_idx]]
            next_btn_upd = gr.update(interactive=True)
        else:
            next_img = images_by_id[img_id]
            next_btn_upd = gr.update(interactive=False)

        return (
            new_st,
            next_img,
            _progress_html(new_st),
            _choice_badge(None),
            gr.update(value=3),
            render_results_html(),
            next_btn_upd,
        )

    start_btn.click(
        fn=_on_start_session,
        inputs=[nickname_box, mode_radio],
        outputs=[session_state, eval_image, progress_html, choice_html, mos_radio, next_btn],
        queue=False,
    )
    mode_radio.change(
        fn=_on_start_session,
        inputs=[nickname_box, mode_radio],
        outputs=[session_state, eval_image, progress_html, choice_html, mos_radio, next_btn],
        queue=False,
    )
    btn_real.click(
        fn=lambda st: _on_pick_guess(True, st),
        inputs=[session_state],
        outputs=[session_state, choice_html],
        queue=False,
    )
    btn_fake.click(
        fn=lambda st: _on_pick_guess(False, st),
        inputs=[session_state],
        outputs=[session_state, choice_html],
        queue=False,
    )
    next_btn.click(
        fn=_on_next,
        inputs=[session_state, mos_radio],
        outputs=[session_state, eval_image, progress_html, choice_html, mos_radio, results_html, next_btn],
        queue=False,
    )
    refresh_btn.click(
        fn=lambda: render_results_html(),
        inputs=None,
        outputs=[results_html],
        queue=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo bộ 40 ảnh Blind Human Evaluation (seed=42)")
    parser.add_argument("--build-pack", action="store_true", help="Tạo lại bộ 40 ảnh và manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = build_human_eval_pack(seed=args.seed, overwrite=bool(args.build_pack))
    print(f"[+] Đã sẵn sàng bộ 40 ảnh Blind Eval tại: {out}")
