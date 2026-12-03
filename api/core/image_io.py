"""Decoding uploads and encoding masks for JSON responses."""

from __future__ import annotations

import base64

import cv2
import numpy as np


class ImageDecodeError(ValueError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    """Bytes (PNG/JPG/BMP/TIFF) -> HxWx3 uint8 RGB. Grayscale and RGBA are converted."""
    if not data:
        raise ImageDecodeError("Empty upload.")
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ImageDecodeError("Could not decode image; send PNG or JPEG.")
    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def decode_mask(data: bytes) -> np.ndarray:
    """Ground-truth mask upload -> HxW uint8 {0,1} (any pixel > 127 is foreground)."""
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ImageDecodeError("Could not decode mask; send a PNG.")
    return (arr > 127).astype(np.uint8)


def encode_png(image: np.ndarray) -> bytes:
    """RGB image or binary mask -> PNG bytes."""
    if image.ndim == 2:
        img = (image > 0).astype(np.uint8) * 255
    else:
        img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def png_base64(image: np.ndarray) -> str:
    return base64.b64encode(encode_png(image)).decode("ascii")


def mask_to_polygons(mask: np.ndarray, min_area: float = 10.0) -> list[list[list[int]]]:
    """Binary mask -> list of polygons, each a list of [x, y] points (Labelbox-friendly)."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).tolist() for c in contours if cv2.contourArea(c) >= min_area]


def parse_box(text: str) -> list[float]:
    """'x1,y1,x2,y2' -> [x1, y1, x2, y2] with validation."""
    try:
        vals = [float(v) for v in text.replace(" ", "").split(",")]
    except ValueError as exc:
        raise ValueError("box must be four numbers: x1,y1,x2,y2") from exc
    if len(vals) != 4:
        raise ValueError("box must be four numbers: x1,y1,x2,y2")
    x1, y1, x2, y2 = vals
    if x2 <= x1 or y2 <= y1:
        raise ValueError("box must satisfy x2 > x1 and y2 > y1")
    return vals


def clip_box(box: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = box
    return [max(0.0, min(x1, width - 1)), max(0.0, min(y1, height - 1)),
            max(0.0, min(x2, width)), max(0.0, min(y2, height))]
