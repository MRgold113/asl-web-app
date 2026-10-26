import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from PIL import Image

SAVE_ROOT = Path(__file__).parent / "saved_models"
app = Flask(__name__)
_cache = {}


def list_runs():
    return sorted(
        p.name for p in SAVE_ROOT.glob("asl_model_*")
        if (p / "saved_model.pb").exists() and (p / "labels.json").exists()
    )


def load_run(name):
    if name not in _cache:
        run_dir = SAVE_ROOT / name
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
    return jsonify(list_runs())


@app.post("/predict")
def predict():
    runs = list_runs()
    name = request.form.get("model") or (runs[-1] if runs else None)
    if not name or name not in runs:
        return jsonify(error="Model không tồn tại"), 400

    file = request.files.get("image")
    if file is None:
        return jsonify(error="Thiếu ảnh"), 400

    _, infer, labels, input_name, size = load_run(name)
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB").resize((size, size), Image.BILINEAR)
    except Exception:
        return jsonify(error="File không phải ảnh hợp lệ"), 400

    arr = np.expand_dims(np.array(img, dtype="float32"), 0)  # 0-255, model tự chuẩn hoá
    out = infer(**{input_name: tf.constant(arr)})
    probs = list(out.values())[0].numpy()[0]

    top3 = np.argsort(probs)[::-1][:3]
    return jsonify(
        model=name,
        prediction=labels[top3[0]],
        confidence=float(probs[top3[0]]),
        top3=[{"label": labels[i], "confidence": float(probs[i])} for i in top3],
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)