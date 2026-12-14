"""
scripts/calibrate_celeba_align.py - Hiệu chuẩn thực nghiệm tọa độ khuôn mặt & 2 mắt
trên 100 ảnh đầu tập CelebA Test sau đúng pipeline CenterCrop(148) -> Resize(256x256).

Chạy:
    py -3.14 scripts/calibrate_celeba_align.py
"""

from __future__ import annotations

import glob
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_ROOT / "data" / "celeba" / "test"


def check_available_detectors() -> Dict[str, str]:
    """Kiểm tra các bộ detector nhẹ đã cài sẵn trong môi trường Python hiện tại."""
    status: Dict[str, str] = {}
    status["cv2"] = cv2.__version__
    for xml_name in (
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_eye.xml",
        "haarcascade_eye_tree_eyeglasses.xml",
    ):
        xml_path = os.path.join(cv2.data.haarcascades, xml_name)
        status[xml_name] = "OK" if os.path.isfile(xml_path) else "MISSING"

    onnx_files = list(PROJECT_ROOT.rglob("*.onnx"))
    status["cv2.FaceDetectorYN"] = (
        f"API ready, onnx={len(onnx_files)}" if hasattr(cv2, "FaceDetectorYN") else "UNAVAILABLE"
    )
    for pkg in ("mediapipe", "dlib"):
        try:
            __import__(pkg)
            status[pkg] = "INSTALLED"
        except Exception:
            status[pkg] = "not installed"
    return status


def _find_best_eye_pair(
    roi_gray: np.ndarray,
    roi_x1: int,
    roi_y1: int,
    fx: int,
    fy: int,
    fw: int,
    fh: int,
    eye_det: cv2.CascadeClassifier,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Tìm cặp mắt trái/phải hợp lệ trong nửa trên bbox khuôn mặt."""
    min_ew = max(10, int(round(fw * 0.12)))
    max_ew = max(min_ew + 4, int(round(fw * 0.48)))
    eyes = eye_det.detectMultiScale(
        roi_gray,
        scaleFactor=1.06,
        minNeighbors=5,
        minSize=(min_ew, min_ew),
        maxSize=(max_ew, max_ew),
    )
    if len(eyes) < 2:
        return None

    fcx = fx + 0.5 * fw
    cands = []
    for ex, ey, ew, eh in eyes:
        ecx = roi_x1 + ex + 0.5 * ew
        ecy = roi_y1 + ey + 0.5 * eh
        cands.append((ecx, ecy, float(ew)))

    lefts = [c for c in cands if c[0] < fcx - 0.04 * fw]
    rights = [c for c in cands if c[0] > fcx + 0.04 * fw]

    best_pair = None
    best_score = -1e9
    for lx, ly, lw in lefts:
        for rx, ry, rw in rights:
            dx = rx - lx
            dy = ry - ly
            dist = math.hypot(dx, dy)
            angle = abs(math.degrees(math.atan2(dy, dx)))
            if angle > 25.0 or not (0.24 * fw <= dist <= 0.66 * fw):
                continue
            size_ratio = min(lw, rw) / max(lw, rw)
            if size_ratio < 0.55:
                continue
            mid_x_rel = (0.5 * (lx + rx) - fx) / fw
            mid_y_rel = (0.5 * (ly + ry) - fy) / fh
            if not (0.32 <= mid_x_rel <= 0.68 and 0.18 <= mid_y_rel <= 0.52):
                continue
            score = (
                size_ratio * 2.0
                - abs(mid_x_rel - 0.50) * 3.0
                - abs(mid_y_rel - 0.37) * 2.0
                - abs(dist / fw - 0.41) * 2.0
            )
            if score > best_score:
                best_score = score
                best_pair = ((lx, ly), (rx, ry))
    return best_pair


def main() -> None:
    print("[*] Kiểm tra các detector có sẵn trong môi trường:")
    for k, v in check_available_detectors().items():
        print(f"    - {k}: {v}")

    paths = sorted(glob.glob(str(TEST_DIR / "*.jpg")))[:100]
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh CelebA Test tại {TEST_DIR}")
    print(f"\n[*] Đang hiệu chuẩn trên {len(paths)} ảnh đầu CelebA Test (CenterCrop(148) -> Resize(256))...")

    face_def = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    face_alt2 = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml"))
    eye_def = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml"))
    eye_glass = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_eye_tree_eyeglasses.xml"))

    tf = transforms.Compose([
        transforms.CenterCrop(148),
        transforms.Resize(256, antialias=True),
    ])

    face_stats: Dict[str, List[Tuple[float, float, float]]] = {"default": [], "alt2": []}
    eye_stats: Dict[str, List[Tuple[float, float, float]]] = {"eye": [], "eye_glass": []}

    for path in paths:
        with Image.open(path) as im:
            sq = tf(im.convert("RGB"))
        arr = np.asarray(sq, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        H, W = gray.shape

        best_default_box: Optional[Tuple[int, int, int, int]] = None
        for tag, det in (("default", face_def), ("alt2", face_alt2)):
            faces = det.detectMultiScale(gray_eq, scaleFactor=1.08, minNeighbors=5, minSize=(40, 40))
            if len(faces) > 0:
                fx, fy, fw, fh = max((tuple(int(v) for v in b) for b in faces), key=lambda b: b[2] * b[3])
                face_stats[tag].append(((fx + 0.5 * fw) / W, (fy + 0.5 * fh) / H, fw / W))
                if tag == "default":
                    best_default_box = (fx, fy, fw, fh)

        if best_default_box is not None:
            fx, fy, fw, fh = best_default_box
            roi_y1 = max(0, int(round(fy + 0.08 * fh)))
            roi_y2 = min(H, int(round(fy + 0.62 * fh)))
            roi_x1 = max(0, int(round(fx)))
            roi_x2 = min(W, int(round(fx + fw)))
            roi_eq = gray_eq[roi_y1:roi_y2, roi_x1:roi_x2]

            for etag, edet in (("eye", eye_def), ("eye_glass", eye_glass)):
                pair = _find_best_eye_pair(roi_eq, roi_x1, roi_y1, fx, fy, fw, fh, edet)
                if pair is not None:
                    (lx, ly), (rx, ry) = pair
                    mid_x = 0.5 * (lx + rx) / W
                    mid_y = 0.5 * (ly + ry) / H
                    iod = math.hypot(rx - lx, ry - ly) / W
                    eye_stats[etag].append((mid_x, mid_y, iod))

    print("\n[+] Kết quả đo bbox khuôn mặt (tỷ lệ [0, 1] trên khung 256×256):")
    for tag, rows in face_stats.items():
        arr_f = np.array(rows, dtype=np.float64)
        mean_f = arr_f.mean(axis=0)
        med_f = np.median(arr_f, axis=0)
        std_f = arr_f.std(axis=0)
        print(
            f"    - {tag:7s}: {len(arr_f):3d}/100 | "
            f"mean=({mean_f[0]:.4f}, {mean_f[1]:.4f}, {mean_f[2]:.4f}) | "
            f"median=({med_f[0]:.4f}, {med_f[1]:.4f}, {med_f[2]:.4f}) | "
            f"std=({std_f[0]:.4f}, {std_f[1]:.4f}, {std_f[2]:.4f})"
        )

    print("\n[+] Kết quả đo trung điểm 2 mắt & khoảng cách mắt IOD (tỷ lệ [0, 1]):")
    for etag, rows in eye_stats.items():
        arr_e = np.array(rows, dtype=np.float64)
        mean_e = arr_e.mean(axis=0)
        med_e = np.median(arr_e, axis=0)
        std_e = arr_e.std(axis=0)
        print(
            f"    - {etag:9s}: {len(arr_e):3d}/{len(face_stats['default'])} | "
            f"mean=({mean_e[0]:.4f}, {mean_e[1]:.4f}, {mean_e[2]:.4f}) | "
            f"median=({med_e[0]:.4f}, {med_e[1]:.4f}, {med_e[2]:.4f}) | "
            f"std=({std_e[0]:.4f}, {std_e[1]:.4f}, {std_e[2]:.4f})"
        )

    def_mean = np.array(face_stats["default"]).mean(axis=0)
    alt2_mean = np.array(face_stats["alt2"]).mean(axis=0)
    eye_mean = np.array(eye_stats["eye"]).mean(axis=0)
    print("\n[+] Hằng số khuyến nghị (cx=0.500 theo đối xứng RandomHorizontalFlip):")
    print(f"    CELEBA_EYE_MID_X = 0.500")
    print(f"    CELEBA_EYE_MID_Y = {eye_mean[1]:.4f}")
    print(f"    CELEBA_IOD_RATIO = {eye_mean[2]:.4f}")
    print(f"    CELEBA_FACE_CALIB['alt2']    = (0.500, {alt2_mean[1]:.4f}, {alt2_mean[2]:.4f})")
    print(f"    CELEBA_FACE_CALIB['default'] = (0.500, {def_mean[1]:.4f}, {def_mean[2]:.4f})")


if __name__ == "__main__":
    main()
