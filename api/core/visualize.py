"""Overlay rendering: what the model saw and what it decided.

Blue   = prompt box (YOLO detection or user box) with confidence
Colour = mask fill, coloured by quality (green high / orange review / red low)
Yellow = uncertain pixels (probability 0.25–0.75)
White  = ground-truth contour (evaluate only)
"""

from __future__ import annotations

import cv2
import numpy as np

from api.core.explain import uncertainty_map

QUALITY_RGB = {"high": (40, 200, 80), "review": (255, 160, 0), "low": (230, 40, 40)}
BOX_RGB, UNCERTAIN_RGB, GT_RGB = (40, 120, 255), (255, 235, 0), (255, 255, 255)


def _put_label(img, text, org, color):
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = int(org[0]), max(int(org[1]), th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), font, scale, (0, 0, 0), thick, cv2.LINE_AA)


def render_overlay(image_rgb: np.ndarray, instances: list[dict], gt_mask: np.ndarray | None = None,
                   alpha: float = 0.35) -> np.ndarray:
    """instances: dicts with keys box, mask (bool HxW), logits (HxW), explanation (Explanation), label."""
    out = image_rgb.copy()
    for inst in instances:
        e = inst["explanation"]
        color = QUALITY_RGB.get(e.quality, (200, 200, 200))
        mask = inst["mask"]
        fill = out.copy()
        fill[mask] = color
        out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)
        out[uncertainty_map(inst["logits"]) & mask] = UNCERTAIN_RGB
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 2)

        x1, y1, x2, y2 = (int(v) for v in inst["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_RGB, 2)
        det = f"det {e.detection_confidence:.2f} | " if e.detection_confidence is not None else ""
        _put_label(out, f"{inst.get('label', '')} {det}IoU* {e.predicted_iou:.2f} | {e.quality}".strip(),
                   (x1, y1 - 4), color)

    if gt_mask is not None:
        contours, _ = cv2.findContours(gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, GT_RGB, 2)
    return out
