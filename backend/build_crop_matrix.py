"""Tạo data_matrix_crop: ảnh đã cắt vùng bàn tay và lọc nền (tuần 9-10).

Cùng định dạng với data_matrix: X.npy (n, 160, 160, 3) uint8, y.npy, labels.json, meta.json.
Ảnh không tìm thấy tay (ví dụ lớp nothing) dùng ảnh gốc resize 160x160 như preprocess.

Chạy thử nhanh (vài chục giây):
    python build_crop_matrix.py --per-class 20 --out data_matrix_crop_test
Chạy thật (khoảng vài chục phút):
    python build_crop_matrix.py
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from hand_processor import CROP_SIZE, crop_hand, detect_points

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "asl_alphabet_train").exists() or (HERE.parent / "data").exists() else HERE


def find_src():
    for p in (ROOT / "data" / "asl_alphabet_train", ROOT / "asl_alphabet_train",
              HERE / "data" / "asl_alphabet_train", HERE / "asl_alphabet_train"):
        if p.is_dir():
            return p
    raise SystemExit("[LỖI] Không thấy thư mục asl_alphabet_train, hãy truyền --src")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=str, default=None, help="Thư mục asl_alphabet_train")
    p.add_argument("--out", type=str, default=None, help="Thư mục xuất, mặc định data_matrix_crop")
    p.add_argument("--per-class", type=int, default=0, help="Chỉ lấy N ảnh mỗi lớp để chạy thử")
    args = p.parse_args()

    src = Path(args.src).expanduser() if args.src else find_src()
    out = Path(args.out).expanduser() if args.out else ROOT / "data_matrix_crop"
    if (out / "X.npy").exists():
        raise SystemExit(f"[LỖI] {out}/X.npy đã có, hãy xoá hoặc dùng --out khác")
    out.mkdir(parents=True, exist_ok=True)

    classes = sorted(d.name for d in src.iterdir() if d.is_dir())
    files = []
    for label, name in enumerate(classes):
        items = [f for f in sorted((src / name).iterdir()) if f.suffix.lower() in EXTS]
        if args.per_class:
            items = items[:args.per_class]
        files.extend((f, label) for f in items)
    n = len(files)
    print(f"[INFO] Nguồn: {src}")
    print(f"[INFO] {n} ảnh, {len(classes)} lớp")

    X = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype=np.uint8,
                                  shape=(n, CROP_SIZE, CROP_SIZE, 3))
    y = np.zeros(n, dtype=np.int32)
    no_hand = Counter()
    bad = 0
    count = 0

    for i, (f, label) in enumerate(files, 1):
        try:
            with Image.open(f) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            points = detect_points(rgb)
            if points is not None:
                arr = crop_hand(rgb, points)
            else:
                no_hand[classes[label]] += 1
                arr = np.asarray(Image.fromarray(rgb).resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR))
            X[count] = arr
            y[count] = label
            count += 1
        except Exception as e:
            bad += 1
            print(f"[BỎ QUA] {f}: {e}")
        if i % 2000 == 0:
            print(f"  {i}/{n}")

    if count != n:
        raise SystemExit(f"[LỖI] Chỉ xử lý được {count}/{n} ảnh ({bad} lỗi), không lưu để tránh lệch nhãn")

    X.flush()
    np.save(out / "y.npy", y)
    (out / "labels.json").write_text(json.dumps(classes, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(
        {"count": count, "img_size": CROP_SIZE, "num_classes": len(classes),
         "no_hand_fallback": sum(no_hand.values())}, indent=2), encoding="utf-8")

    total = sum(no_hand.values())
    print(f"[DONE] {count} ảnh, lưu tại {out}")
    print(f"[DONE] Không thấy tay, dùng ảnh gốc: {total} ảnh ({total / n:.1%})")
    print("[DONE] Các lớp bị thiếu tay nhiều nhất:", no_hand.most_common(8))


if __name__ == "__main__":
    main()
