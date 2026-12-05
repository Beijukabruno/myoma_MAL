"""Audit downloaded detection datasets (Roboflow YOLO exports) before combining them.

For every source it answers:
- How many files are there vs. distinct original images (Roboflow augmented copies collapsed)?
- Which originals are the Mendeley UF images we already have (by filename UID and by pixels)?
- Are images duplicated across sources (perceptual hash, flip-aware)?
- What do the labels look like (classes, boxes per image, box size, near-full-image boxes)?
- For Mendeley-derived images: do their boxes agree with the Mendeley ground truth?
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
UID_RE = re.compile(r"1-2-826-0-1-3680043-2-461-\d+-\d+")


def original_name(filename: str) -> tuple[str, bool]:
    """Roboflow file name -> (original image key, is_mendeley_uid)."""
    stem = re.sub(r"\.rf\.[0-9a-f]+\.\w+$", "", filename)
    stem = re.sub(r"_(jpg|jpeg|png|bmp)$", "", stem, flags=re.I)
    m = UID_RE.search(stem)
    if m:
        return m.group(0).replace("-", "."), True
    return re.sub(r"^(Uterine-fibroid-dataset_|Uterine-fibroid_v1i_yolov8_)", "", stem), False


def read_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:                       # boxes only; polygons (>5 values) handled below
            out.append((int(parts[0]), *map(float, parts[1:])))
        elif len(parts) > 5 and len(parts) % 2 == 1:
            xs, ys = np.array(parts[1::2], float), np.array(parts[2::2], float)
            out.append((int(parts[0]), (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2,
                        xs.max() - xs.min(), ys.max() - ys.min()))
    return out


def index_export(source: str, root: Path) -> pd.DataFrame:
    """One row per box (or per image if it has no boxes) of a Roboflow YOLO export."""
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    rows = []
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() not in IMAGE_EXTS or "images" not in img.parts:
            continue
        split = img.parts[img.parts.index("images") - 1]
        orig, is_uid = original_name(img.name)
        h, w = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE).shape
        labels = read_labels(img.parent.parent / "labels" / (img.stem + ".txt"))
        base = dict(source=source, split=split, path=str(img), file=img.name, orig=orig, uid=is_uid,
                    width=w, height=h, n_boxes=len(labels))
        if not labels:
            rows.append({**base, "cls": None, "cls_name": None})
        for c, cx, cy, bw, bh in labels:
            rows.append({**base, "cls": c, "cls_name": names[c] if c < len(names) else str(c),
                         "cx": cx, "cy": cy, "bw": bw, "bh": bh, "rel_area": bw * bh})
    return pd.DataFrame(rows)


def dhash_array(gray: np.ndarray, size: int = 16) -> np.ndarray:
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def hashes(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(dhash, dhash of the horizontally flipped image) — flips are a common Roboflow augmentation."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return dhash_array(g), dhash_array(g[:, ::-1])


def nearest(query: np.ndarray, bank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each query hash, the closest bank hash index and its Hamming distance."""
    q, b = query.astype(np.uint8), bank.astype(np.uint8)
    dist = np.concatenate([(q[:, None, :] != b[None, i:i + 512, :]).sum(-1)
                           for i in range(0, len(b), 512)], axis=1)
    return dist.argmin(1), dist.min(1)


def chroma_fraction(path: str) -> float:
    """Share of clearly coloured pixels — high values suggest non-ultrasound photos (e.g. hysteroscopy)."""
    bgr = cv2.imread(path).astype(np.int16)
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    chroma = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3
    return float((chroma > 25).mean())


def box_iou_norm(a, b) -> float:
    """IoU of two normalised (cx, cy, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def contact_sheet(paths: list[str], out: Path, labels: dict[str, list] | None = None, ncols: int = 6,
                  tile: tuple[int, int] = (320, 240)) -> Path:
    """Grid of images (boxes drawn in red when given as normalised cx, cy, w, h)."""
    tiles = []
    for p in paths:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        for (cx, cy, bw, bh) in (labels or {}).get(p, []):
            cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                          (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 0, 255), max(2, w // 200))
        tiles.append(cv2.resize(img, tile))
    while len(tiles) % ncols:
        tiles.append(np.zeros((tile[1], tile[0], 3), np.uint8))
    rows = [np.hstack(tiles[i:i + ncols]) for i in range(0, len(tiles), ncols)]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    return out
