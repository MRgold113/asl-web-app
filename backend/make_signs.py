"""Tạo ảnh ký hiệu chuẩn public/signs/A.png ... Z.png (tuần 11-12).

Lấy một ảnh mẫu (ảnh ở giữa mỗi thư mục lớp) từ asl_alphabet_train.
Mở thư mục public/signs để xem lại, thay ảnh nào chưa đẹp bằng ảnh khác cùng tên.

Chạy:  python make_signs.py
"""
import sys
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
HERE = Path(__file__).resolve().parent


def find_src():
    for p in (HERE / "data" / "asl_alphabet_train", HERE / "asl_alphabet_train",
              HERE.parent / "data" / "asl_alphabet_train", HERE.parent / "asl_alphabet_train"):
        if p.is_dir():
            return p
    sys.exit("[LỖI] Không thấy thư mục asl_alphabet_train, hãy truyền đường dẫn: python make_signs.py DUONG_DAN")


def main():
    src = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else find_src()
    out = HERE / "public" / "signs"
    out.mkdir(parents=True, exist_ok=True)

    wanted = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "space"]  # lớp nothing không có ký hiệu
    done = 0
    for name in wanted:
        folder = src / name
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in EXTS) if folder.is_dir() else []
        if not files:
            print(f"[BỎ QUA] không có ảnh cho lớp {name}")
            continue
        with Image.open(files[len(files) // 2]) as img:
            img.convert("RGB").save(out / f"{name}.png")
        done += 1
    print(f"[DONE] Đã tạo {done} ảnh trong {out}")


if __name__ == "__main__":
    main()
