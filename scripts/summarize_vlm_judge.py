"""
scripts/summarize_vlm_judge.py - Mở khóa đáp án (manifest.json), đối chiếu với
outputs/logs/vlm_judge_raw.json, tính CLIP-IQA cho 40 ảnh blind pack và tổng hợp thống kê
(Fooling Rate, Mean MOS ± 95% CI, phân bố điểm 1-5, và phân tích lệch pha metric máy vs mắt người).

Chạy:
    py -3.14 scripts/summarize_vlm_judge.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from scipy import stats
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_perceptual_metrics import (
    NEG_PROMPT,
    POS_PROMPT,
    _extract_projected_tensor,
    _load_clip_backend,
    compute_clip_iqa,
    encode_clip_texts,
)

SOURCE_ORDER = ["Real", "VAE", "DCGAN", "DDPM"]


@torch.no_grad()
def _score_pack_clip_iqa(pack_dir: Path, items_meta: List[Dict[str, Any]]) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, model, processor = _load_clip_backend("openai/clip-vit-large-patch14-336", device)
    text_embeds = encode_clip_texts(model, processor, [POS_PROMPT, NEG_PROMPT], device)

    pil_imgs = []
    for it in items_meta:
        with Image.open(pack_dir / it["filename"]) as im:
            pil_imgs.append(im.convert("RGB"))

    inputs = processor(images=pil_imgs, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    if hasattr(model, "vision_model") and hasattr(model, "visual_projection"):
        vis_out = model.vision_model(pixel_values=pixel_values)
        img_embeds = model.visual_projection(vis_out.pooler_output).float().cpu()
    else:
        img_embeds = _extract_projected_tensor(model.get_image_features(pixel_values=pixel_values)).float().cpu()

    iqa_scores, _ = compute_clip_iqa(img_embeds, text_embeds)
    return {it["img_id"]: round(float(sc), 4) for it, sc in zip(items_meta, iqa_scores)}


def main() -> None:
    raw_path = PROJECT_ROOT / "outputs/logs/vlm_judge_raw.json"
    manifest_path = PROJECT_ROOT / "outputs/human_eval_pack/manifest.json"
    pack_dir = PROJECT_ROOT / "outputs/human_eval_pack"

    with open(raw_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    manifest_by_id = {it["img_id"]: it for it in manifest["items"]}
    raw_by_id = {r["img_id"]: r for r in raw_data["records"]}
    assert set(manifest_by_id.keys()) == set(raw_by_id.keys()), "img_id mismatch between raw and manifest!"

    clip_iqa_by_id = _score_pack_clip_iqa(pack_dir, manifest["items"])

    grouped: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SOURCE_ORDER}
    all_joined: List[Dict[str, Any]] = []

    for img_id in sorted(manifest_by_id.keys()):
        meta = manifest_by_id[img_id]
        rec = raw_by_id[img_id]
        src = meta["true_model"]
        ciqa = clip_iqa_by_id[img_id]
        mos = int(rec["mos_score"])
        mos_norm = (mos - 1.0) / 4.0
        merged = {
            "img_id": img_id,
            "filename": meta["filename"],
            "true_model": src,
            "source_index": meta.get("source_index"),
            "guessed_real": bool(rec["guessed_real"]),
            "mos_score": mos,
            "clip_iqa": ciqa,
            "disagreement_clip_minus_mos_norm": round(ciqa - mos_norm, 4),
            "anatomy_note": rec["anatomy_note"],
        }
        grouped[src].append(merged)
        all_joined.append(merged)

    groups_summary: Dict[str, Any] = {}
    for src in SOURCE_ORDER:
        rows = grouped[src]
        n = len(rows)
        guesses = [1 if r["guessed_real"] else 0 for r in rows]
        mos_arr = np.asarray([r["mos_score"] for r in rows], dtype=np.float64)
        iqa_arr = np.asarray([r["clip_iqa"] for r in rows], dtype=np.float64)
        mos_mean = float(mos_arr.mean())
        mos_std = float(mos_arr.std(ddof=1)) if n >= 2 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n >= 2 else 0.0
        mos_ci95 = t_crit * mos_std / math.sqrt(n) if n >= 2 else 0.0
        dist = {str(k): int(sum(1 for r in rows if r["mos_score"] == k)) for k in range(1, 6)}

        groups_summary[src] = {
            "n": n,
            "guessed_real_count": int(sum(guesses)),
            "fooling_rate_pct": round(100.0 * float(np.mean(guesses)), 1),
            "mos_mean": round(mos_mean, 2),
            "mos_std": round(mos_std, 2),
            "mos_ci95": round(mos_ci95, 2),
            "mos_distribution": dist,
            "clip_iqa_mean": round(float(iqa_arr.mean()), 4),
            "clip_iqa_std": round(float(iqa_arr.std(ddof=1)), 4),
            "items": rows,
        }

    all_iqa = np.asarray([r["clip_iqa"] for r in all_joined], dtype=np.float64)
    all_mos = np.asarray([r["mos_score"] for r in all_joined], dtype=np.float64)
    sp_res = stats.spearmanr(all_iqa, all_mos)

    sorted_pos = sorted(all_joined, key=lambda r: r["disagreement_clip_minus_mos_norm"], reverse=True)
    sorted_neg = sorted(all_joined, key=lambda r: r["disagreement_clip_minus_mos_norm"])

    summary_out = {
        "protocol": raw_data.get("protocol", "strict_blind_vlm_judge"),
        "num_images": len(all_joined),
        "clip_model": "openai/clip-vit-large-patch14-336",
        "spearman_clip_iqa_vs_vlm_mos": {
            "rho": round(float(sp_res.statistic), 4),
            "p_value": float(sp_res.pvalue),
        },
        "groups": groups_summary,
        "disagreement_candidates": {
            "high_clip_iqa_low_vlm_mos": sorted_pos[:5],
            "low_clip_iqa_high_vlm_mos": sorted_neg[:5],
        },
    }

    out_path = PROJECT_ROOT / "outputs/eval_vlm_judge_summary.json"
    os.makedirs(out_path.parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)

    print("\n=== TỔNG HỢP VLM-AS-A-JUDGE (CHẤM MÙ 40 ẢNH) ===")
    print(f"Spearman (CLIP-IQA vs VLM MOS, N=40): rho={sp_res.statistic:.4f}, p={sp_res.pvalue:.4g}\n")
    for src in SOURCE_ORDER:
        g = groups_summary[src]
        print(
            f"[{src:5s}] n={g['n']} | GuessedReal={g['guessed_real_count']}/10 ({g['fooling_rate_pct']:5.1f}%) | "
            f"MOS={g['mos_mean']:.2f} ± {g['mos_ci95']:.2f} | Dist(1..5)={g['mos_distribution']} | "
            f"Subset CLIP-IQA={g['clip_iqa_mean']:.4f}"
        )
    print("\n--- ANATOMY NOTES THEO TỪNG MÔ HÌNH ---")
    for src in SOURCE_ORDER:
        print(f"\n[{src}]")
        for it in groups_summary[src]["items"]:
            print(
                f"  {it['img_id']} | real={str(it['guessed_real']):5s} | MOS={it['mos_score']} | "
                f"IQA={it['clip_iqa']:.4f} | {it['anatomy_note']}"
            )
    print(f"\n[+] Đã lưu: {out_path}")


if __name__ == "__main__":
    main()
