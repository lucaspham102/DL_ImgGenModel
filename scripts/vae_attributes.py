"""Chạy từ thư mục dự án bằng python scripts/vae_attributes.py."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image, ImageDraw, ImageFont
from data.dataloader import build_transform
from demo.model_loader import ModelLoader, tensor_to_pil
from models.vae.attribute_editor import ATTRS, OUTPUT, WEIGHTS, edit, load_directions


@torch.inference_mode()
def extract(loader):
    base = ROOT / "data/celeba"
    folder = base / "img_align_celeba"
    if (folder / folder.name).is_dir():
        folder = folder / folder.name
    with (base / "list_eval_partition.csv").open() as f:
        train = [r["image_id"] for r in csv.DictReader(f) if r["partition"] == "0"]
    names = sorted(train)
    wanted = set(names)
    if not names or len(wanted) != len(names):
        raise ValueError("Danh sách Train trống hoặc có ID trùng")
    with (base / "list_attr_celeba.csv").open() as f:
        labels = {r["image_id"]: [int(r[k]) for k in ATTRS]
                  for r in csv.DictReader(f) if r["image_id"] in wanted}
    transform = build_transform("celeba", 64, rgb=True, is_train=False)
    vae = loader.get_vae().eval()
    def read_image(name):
        with Image.open(folder / name) as im:
            return transform(im.convert("RGB"))

    vectors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = pool.map(read_image, names[:64])
        for start in range(0, len(names), 64):
            batch = torch.stack(list(pending))
            pending = pool.map(read_image, names[start+64:start+128])
            mu, _ = vae.encode(batch.to(loader.device))
            vectors.append(mu.cpu())
            done = start + len(batch)
            if start % 2560 == 0 or done == len(names):
                print(f"Train: {done}/{len(names)}", flush=True)
    z = torch.cat(vectors)
    y = torch.tensor([labels[n] for n in names])
    result = {}
    for i, attr in enumerate(ATTRS):
        pos = y[:, i] == 1
        print(attr, int(pos.sum()), "positive")
        result[attr] = z[pos].mean(0) - z[~pos].mean(0)
        if not torch.isfinite(result[attr]).all():
            raise ValueError(attr)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    temp = WEIGHTS.with_suffix(".tmp")
    torch.save(result, temp)
    temp.replace(WEIGHTS)


def report(loader):
    samples = {s["id"]: s for s in loader.get_celeba_test_samples()}
    directions = load_directions()
    canvas = Image.new("RGB", (1600, 900), "#f6f8fc")
    pen = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color="#162941", bold=False, anchor="lm"):
        for family in ("arialbd.ttf" if bold else "arial.ttf",
                       "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(family, size)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("Cần font Arial hoặc DejaVu Sans để xuất hình")
        pen.text((x, y), text, font=font, fill=color, anchor=anchor)

    teal = "#006e69"
    label(54, 43, "VAE   /   CELEBA     •     64 × 64 PX     /     128 CHIỀU", 21, teal, True)
    label(52, 100, "Chỉnh sửa từng thuộc tính khuôn mặt", 47, bold=True)
    for j, title in enumerate(["Ảnh gốc", "α = −2", "α = −1", "0 · Tái tạo", "α = +1", "α = +2"]):
        label(335 + 222*j, 174, title, 25, teal if j == 3 else "#405570", True, "mm")
    rows = [("Nụ cười", "182646.jpg"), ("Kính mắt", "182644.jpg"), ("Tóc vàng", "182641.jpg")]
    for i, (title, name) in enumerate(rows):
        if name not in samples:
            raise FileNotFoundError(f"Cần ảnh CelebA Test {name} trong data/celeba/test")
        x = samples[name]["tensor"].to(loader.device)
        coeff = torch.arange(-2, 3)[:, None] * torch.eye(3)[i]
        images = edit(loader.get_vae(), x, directions, coeff)
        y = 206 + i*208
        label(52, y+78, title, 28, bold=True)
        label(52, y+116, name, 18, "#56677b")
        for j, image in enumerate([x, *images]):
            left = 239 + j*222
            if j == 3:
                pen.rectangle((left-4, y-4, left+195, y+195), outline=teal, width=3)
            canvas.paste(tensor_to_pil(image, 192), (left, y))
    label(52, 859, "Mỗi hàng chỉ thay đổi một hệ số. Khi |α| lớn, độ sáng và các nét khác trên khuôn mặt cũng có thể thay đổi.", 23)
    canvas.save(OUTPUT / "VAE_CelebA.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    loader = ModelLoader()
    if not args.report_only:
        extract(loader)
    report(loader)
