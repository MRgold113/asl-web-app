import io
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from PIL import Image
from hand_processor import process_hand
from matrix_to_image import convert_matrix_to_image

BASE = Path(__file__).parent
# Tìm model trong saved_model (do train.py tạo) và saved_models (các lần train cũ),
# ở cả thư mục này lẫn thư mục cha.
ROOTS = [BASE / "saved_model", BASE / "saved_models",
         BASE.parent / "saved_model", BASE.parent / "saved_models"]
PORT = int(os.environ.get("FLASK_PORT", 5001))

app = Flask(__name__)
_cache = {}


def find_runs():
    runs = {}
    for root in ROOTS:
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if (p.is_dir() and not p.name.startswith("_")
                    and (p / "saved_model.pb").exists() and (p / "labels.json").exists()):
                runs.setdefault(p.name, p)
    return runs


def default_name(runs):
    wanted = os.environ.get("DEFAULT_MODEL")
    if wanted in runs:
        return wanted
    if "cnn_v1" in runs:
        return "cnn_v1"
    return sorted(runs)[-1] if runs else None


def uses_hand(name):
    """Model train trên ảnh đã cắt tay thì ảnh dự đoán cũng phải cắt tay.
    Mặc định nhận ra qua tên thư mục có chữ 'crop' (ví dụ cnn_v2_crop).
    Đặt USE_HAND=1 hoặc USE_HAND=0 để ép bật hoặc tắt cho mọi model."""
    forced = os.environ.get("USE_HAND")
    if forced in ("0", "1"):
        return forced == "1"
    return "crop" in name.lower()


def load_run(name, run_dir):
    if name not in _cache:
        loaded = tf.saved_model.load(str(run_dir))
        infer = loaded.signatures["serving_default"]
        labels = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
        spec = infer.structured_input_signature[1]
        input_name = list(spec.keys())[0]
        size = int(spec[input_name].shape[1])
        _cache[name] = (loaded, infer, labels, input_name, size)
    return _cache[name]


@app.get("/models")
def models():
    runs = find_runs()
    first = default_name(runs)
    return jsonify(([first] if first else []) + [n for n in sorted(runs) if n != first])


@app.post("/predict")
def predict():
    runs = find_runs()
    name = request.form.get("model") or default_name(runs)
    if not name or name not in runs:
        return jsonify(error="Model không tồn tại"), 400

    file = request.files.get("image")
    if file is None:
        return jsonify(error="Thiếu ảnh"), 400

    _, infer, labels, input_name, size = load_run(name, runs[name])

    try:
        original = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception:
        return jsonify(error="File không phải ảnh hợp lệ"), 400

    # MediaPipe: tìm tay, vẽ khung xương, cắt vùng tay
    crop_rgb = None
    try:
        display_image = original.copy()
        display_image.thumbnail((1280, 1280))
        hand, crop_rgb = process_hand(np.array(display_image))
    except Exception:
        app.logger.exception("Lỗi xử lý bàn tay")
        hand = {
            "detected": False,
            "message": "Không xử lý được hình bàn tay. Xem terminal Python.",
        }

    # Chọn ảnh đưa vào model: ảnh đã cắt tay (model crop) hoặc ảnh gốc resize
    input_mode = "full"
    if uses_hand(name) and crop_rgb is not None:
        img = Image.fromarray(crop_rgb)
        if img.size != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
        input_mode = "crop"
    else:
        img = original.resize((size, size), Image.BILINEAR)

    arr = np.expand_dims(np.array(img, dtype="float32"), 0)  # 0-255, model tự chuẩn hoá
    out = infer(**{input_name: tf.constant(arr)})
    probs = list(out.values())[0].numpy()[0]

    top3 = np.argsort(probs)[::-1][:3]
    return jsonify(
        model=name,
        input_mode=input_mode,
        prediction=labels[top3[0]],
        confidence=float(probs[top3[0]]),
        top3=[{"label": labels[i], "confidence": float(probs[i])} for i in top3],
        hand=hand,
    )


@app.post("/matrix-to-image")
def matrix_to_image():
    file = request.files.get("matrix")

    if file is None or not file.filename:
        return jsonify(error="Bạn chưa chọn file ma trận."), 400

    max_bytes = 5 * 1024 * 1024
    raw = file.read(max_bytes + 1)

    if len(raw) > max_bytes:
        return jsonify(error="File tối đa 5 MB."), 400

    try:
        result = convert_matrix_to_image(raw, file.filename)
        return jsonify(result)
    except ValueError as error:
        return jsonify(error=str(error)), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT)
