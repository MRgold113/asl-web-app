"""Phát hiện bàn tay bằng MediaPipe (Tasks API), cắt vùng tay, lọc nền, vẽ khung xương.

Hàm crop_hand được dùng chung cho hai nơi:
- build_crop_matrix.py: tạo data_matrix_crop để train model
- model_service.py: cắt ảnh người dùng gửi lên trước khi dự đoán
Hai nơi phải dùng đúng một hàm này để ảnh lúc train và lúc dự đoán giống hệt nhau.
"""
import base64
from pathlib import Path
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent / "assets" / "hand_landmarker.task"
CROP_SIZE = 160

_detector = None
_lock = Lock()

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17),
    (17, 18), (18, 19), (19, 20),
]


def image_url(image_bgr):
    """Chuyển ảnh OpenCV (BGR) thành dữ liệu để web hiển thị."""
    success, encoded = cv2.imencode(".jpg", image_bgr)
    if not success:
        raise RuntimeError("Không mã hóa được ảnh")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _get_detector():
    """Chỉ nạp model một lần. Phải gọi khi đang giữ _lock."""
    global _detector
    if _detector is None:
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.3,
        )
        _detector = vision.HandLandmarker.create_from_options(options)
    return _detector


def detect_points(rgb):
    """Trả về danh sách 21 điểm (x, y) theo pixel, hoặc None nếu không thấy tay."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with _lock:
        result = _get_detector().detect(mp_image)
    if not result.hand_landmarks:
        return None
    height, width = rgb.shape[:2]
    return [
        (
            max(0, min(width - 1, int(p.x * width))),
            max(0, min(height - 1, int(p.y * height))),
        )
        for p in result.hand_landmarks[0]
    ]


def crop_hand(rgb, points, size=CROP_SIZE, remove_bg=True):
    """Lọc nền bằng mặt nạ convexHull, cắt hình vuông quanh bàn tay, resize về size x size.

    Trả về ảnh RGB uint8 (size, size, 3).
    """
    height, width = rgb.shape[:2]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    extent = max(max(xs) - min(xs), max(ys) - min(ys))
    side = max(2, int(np.ceil(extent * 1.4)))  # thêm lề 20% mỗi phía

    image = rgb
    if remove_bg:
        mask = np.zeros((height, width), dtype=np.uint8)
        hull = cv2.convexHull(np.array(points, dtype=np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        k = max(3, int(0.12 * extent)) | 1  # nở mặt nạ theo cỡ bàn tay, tránh cắt mất đầu ngón
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
        image = cv2.bitwise_and(rgb, rgb, mask=mask)

    left = int(np.floor((min(xs) + max(xs)) / 2 - side / 2))
    top = int(np.floor((min(ys) + max(ys)) / 2 - side / 2))
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(width, left + side), min(height, top + side)

    crop = np.zeros((side, side, 3), dtype=np.uint8)  # đệm đen nếu khung vượt ra ngoài ảnh
    crop[y1 - top:y2 - top, x1 - left:x2 - left] = image[y1:y2, x1:x2]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def draw_skeleton(rgb, points):
    """Vẽ khung xương 21 điểm lên nền đen cùng kích thước với ảnh."""
    skeleton = np.zeros_like(rgb)
    for start, end in CONNECTIONS:
        cv2.line(skeleton, points[start], points[end], (255, 255, 255), 2)
    for point in points:
        cv2.circle(skeleton, point, 3, (0, 255, 0), -1)
    return skeleton


def process_hand(rgb):
    """Nhận ảnh RGB. Trả về (kết quả cho web, ảnh cắt RGB 160x160 hoặc None)."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    points = detect_points(rgb)
    if points is None:
        return {
            "detected": False,
            "message": "Chưa phát hiện được bàn tay trong ảnh.",
        }, None

    crop = crop_hand(rgb, points)
    skeleton = draw_skeleton(rgb, points)
    result = {
        "detected": True,
        "message": "Đã phát hiện bàn tay với 21 điểm.",
        "crop": image_url(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)),
        "skeleton": image_url(cv2.cvtColor(skeleton, cv2.COLOR_RGB2BGR)),
    }
    return result, crop