from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DecodedImage:
    bgr: np.ndarray
    rgb: np.ndarray


def decode_image_bytes(image_bytes: bytes) -> DecodedImage:
    np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Unable to decode image bytes')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return DecodedImage(bgr=bgr, rgb=rgb)


def crop_with_bbox(image: np.ndarray, bbox: list[float]) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(0, min(w, int(x2)))
    y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Invalid bbox for crop')
    return image[y1:y2, x1:x2]


def expand_bbox(bbox: list[float], image_shape: tuple[int, ...], scale: float = 1.2) -> list[float]:
    if scale <= 1.0:
        return bbox

    h, w = image_shape[:2]
    x1, y1, x2, y2 = bbox

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = (x2 - x1) * scale
    bh = (y2 - y1) * scale

    nx1 = max(0.0, cx - bw / 2.0)
    ny1 = max(0.0, cy - bh / 2.0)
    nx2 = min(float(w), cx + bw / 2.0)
    ny2 = min(float(h), cy + bh / 2.0)

    return [nx1, ny1, nx2, ny2]
