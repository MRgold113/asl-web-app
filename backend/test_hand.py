from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "assets" / "hand_landmarker.task"
IMAGE_PATH = ROOT / "assets" / "test_hand.jpg"
OUTPUT_PATH = ROOT / "assets" / "test_hand_result.jpg"

# Đọc ảnh bằng OpenCV
image = cv2.imdecode(
    np.fromfile(str(IMAGE_PATH), dtype=np.uint8),
    cv2.IMREAD_COLOR,
)
if image is None:
    raise ValueError("Không đọc được ảnh test_hand.jpg")

# MediaPipe dùng RGB, còn OpenCV đọc ảnh thành BGR
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

with vision.HandLandmarker.create_from_options(options) as detector:
    result = detector.detect(mp_image)

if not result.hand_landmarks:
    print("Chưa phát hiện được bàn tay. Thử ảnh khác rõ hơn.")
else:
    height, width = image.shape[:2]
    landmarks = result.hand_landmarks[0]
    original = image.copy()

    points = [
        (
            max(0, min(width - 1, int(p.x * width))),
            max(0, min(height - 1, int(p.y * height))),
        )
        for p in landmarks
    ]

    # Các đường nối giữa 21 khớp
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17),
        (17, 18), (18, 19), (19, 20),
    ]

    skeleton = np.zeros_like(image)

    for start, end in connections:
        for canvas in (image, skeleton):
            cv2.line(
                canvas, points[start], points[end],
                (255, 255, 255), 2
            )

    for point in points:
        for canvas in (image, skeleton):
            cv2.circle(canvas, point, 2, (0, 255, 0), -1)

    # Khung vuông bao quanh các điểm, thêm lề 20%
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    side = max(2, int(np.ceil(
        max(max(xs) - min(xs), max(ys) - min(ys)) * 1.4
    )))
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    left = int(np.floor(cx - side / 2))
    top = int(np.floor(cy - side / 2))

    # Đệm đen nếu khung vượt ra ngoài ảnh
    crop = np.zeros((side, side, 3), dtype=original.dtype)
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(width, left + side), min(height, top + side)

    crop[y1 - top:y2 - top, x1 - left:x2 - left] = (
        original[y1:y2, x1:x2]
    )
    crop = cv2.resize(crop, (160, 160))

    outputs = {
        "test_hand_result.jpg": image,
        "test_hand_skeleton.jpg": skeleton,
        "test_hand_crop.jpg": crop,
    }

    for filename, output in outputs.items():
        path = ROOT / "assets" / filename
        success, encoded = cv2.imencode(".jpg", output)
        if not success:
            raise RuntimeError(f"Không lưu được {filename}")
        encoded.tofile(str(path))
        print(f"Đã lưu: {path}")

    print(f"Phát hiện bàn tay với {len(landmarks)} điểm!")