"""
scripts/make_qr.py - Sinh ảnh QR Code độ phân giải cao có viền trắng rõ ràng để gắn vào slide.

Ví dụ:
    py -3.14 scripts/make_qr.py --url "https://xxxx.trycloudflare.com" --out outputs/demo_qr.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tạo mã QR Code chất lượng cao cho link demo công khai")
    parser.add_argument("--url", type=str, required=True, help="URL HTTPS công khai (Cloudflare Tunnel hoặc Gradio Share)")
    parser.add_argument("--out", type=str, default="outputs/demo_qr.png", help="Đường dẫn file ảnh QR đầu ra")
    parser.add_argument("--box-size", type=int, default=14, help="Kích thước mỗi ô QR tính theo pixel (mặc định 14)")
    parser.add_argument("--border", type=int, default=4, help="Độ dày viền trắng xung quanh (mặc định 4)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    url = args.url.strip()
    if not url:
        raise ValueError("--url không được để trống")

    try:
        import qrcode
    except ImportError as exc:
        print(
            "[!] Chưa cài gói 'qrcode[pil]'. Cài bằng lệnh:\n"
            '    py -3.14 -m pip install "qrcode[pil]"',
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=max(4, int(args.box_size)),
        border=max(2, int(args.border)),
    )
    qr.add_data(url)
    qr.make(fit=True)

    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    print(f"[+] Đã lưu QR Code ({img.width}x{img.height} px) cho '{url}' tại: {out_path}")


if __name__ == "__main__":
    main()
