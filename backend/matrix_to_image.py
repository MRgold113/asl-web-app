"""Convert one uploaded pixel matrix to PNG without loading an ASL model."""
import base64
import io
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image



MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_SIDE = 2048
MAX_PIXELS = 4_000_000



def validate_shape(shape):
    if len(shape) == 2:
        mode = "L"
    elif len(shape) == 3 and shape[2] == 3:
        mode = "RGB"
    else:
        raise ValueError("Chỉ hỗ trợ ảnh xám (H, W) hoặc ảnh màu RGB (H, W, 3). Không hỗ trợ vector 1 chiều hay tập nhiều ảnh.")
    h, w = shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Ma trận không được rỗng.")
    if h > MAX_SIDE or w > MAX_SIDE or h * w > MAX_PIXELS:
        raise ValueError("Ảnh tối đa 2048 pixel mỗi cạnh và 4 triệu pixel.")
    return mode


def read_matrix(raw, filename):
    if not raw:
        raise ValueError("File dữ liệu rỗng.")
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("File tối đa 5 MB.")
    suffix = Path(filename).suffix.lower()
    if suffix == ".npy":
        stream = io.BytesIO(raw)
        try:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError("Phiên bản NPY chưa hỗ trợ; hãy xuất lại bằng np.save với dữ liệu số.")
            validate_shape(shape)
            if dtype.kind not in "uif":
                raise ValueError("Ma trận phải chứa số; không chấp nhận object, chuỗi, boolean hoặc số phức.")
            # Validate declared size before NumPy allocates the array.
            expected = math.prod(shape) * dtype.itemsize
            if expected != len(raw) - stream.tell():
                raise ValueError("Kích thước dữ liệu NPY không khớp phần khai báo hoặc file bị hỏng.")
            stream.seek(0)
            matrix = np.load(stream, allow_pickle=False)
        except (EOFError, OSError) as exc:
            raise ValueError("Không đọc được file NPY.") from exc
    elif suffix == ".json":
        try:
            value = json.loads(raw.decode("utf-8-sig"))
            # Accept only nested numeric arrays, not metadata objects or strings.
            stack = [(value, 0)]
            while stack:
                item, depth = stack.pop()
                if isinstance(item, list):
                    if depth >= 3:
                        raise ValueError("JSON chỉ hỗ trợ ma trận 2 chiều hoặc RGB 3 chiều.")
                    stack.extend((child, depth + 1) for child in item)
                elif isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise ValueError("JSON phải là các danh sách số lồng nhau, không chứa chữ, null hoặc boolean.")
            matrix = np.asarray(value)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("File JSON không hợp lệ. Hãy dùng UTF-8 và các danh sách số lồng nhau.") from exc
        except ValueError as exc:
            if "inhomogeneous" in str(exc):
                raise ValueError("Các hàng và các pixel phải có cùng số phần tử.") from exc
            raise
    else:
        raise ValueError("Chỉ nhận file .npy hoặc .json.")

    mode = validate_shape(matrix.shape)
    if matrix.dtype.kind not in "uif":
        raise ValueError("Ma trận chỉ được chứa giá trị số.")
    if not np.isfinite(matrix).all():
        raise ValueError("Ma trận không được chứa NaN hoặc vô cực.")
    if np.any(matrix < 0) or np.any(matrix > 255):
        raise ValueError("Giá trị pixel phải nằm trong khoảng 0 đến 255.")
    if matrix.dtype.kind == "f" and np.any(matrix != np.floor(matrix)):
        raise ValueError("Giá trị pixel phải là số nguyên từ 0 đến 255; không hỗ trợ dữ liệu chuẩn hóa 0–1.")
    return matrix.astype(np.uint8), mode


def convert_matrix_to_image(raw, filename):
    matrix, mode = read_matrix(raw, filename)
    output = io.BytesIO()
    Image.fromarray(matrix).save(output, format="PNG")
    stem = re.sub(r"[^\w-]", "_", Path(filename).stem)[:80] or "matrix"
    return {
        "image": "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii"),
        "shape": list(matrix.shape),
        "width": matrix.shape[1],
        "height": matrix.shape[0],
        "mode": "GRAY" if mode == "L" else mode,
        "filename": stem + ".png",
    }



