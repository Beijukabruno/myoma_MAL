"""Plot and image-statistics helpers used by the dataset EDA notebook."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def image_stats(image_dir: Path, files: list[str]) -> pd.DataFrame:
    """Per-image intensity, contrast, dark-area and colour-overlay statistics."""
    rows = []
    for f in files:
        bgr = cv2.imread(str(Path(image_dir) / f))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        b, g, r = (c.astype(np.int16) for c in cv2.split(bgr))
        chroma = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3
        rows.append({
            "file": f,
            "mean_intensity": float(gray.mean()),
            "std_intensity": float(gray.std()),
            "dark_fraction": float((gray < 10).mean()),        # black background outside the fan
            "colour_pixel_fraction": float((chroma > 25).mean()),  # coloured overlays / Doppler / text
            "file_kb": (Path(image_dir) / f).stat().st_size / 1024,
        })
    return pd.DataFrame(rows)


def draw_boxes(image_rgb: np.ndarray, boxes: pd.DataFrame, color=(255, 60, 60), thickness=3) -> np.ndarray:
    out = image_rgb.copy()
    for b in boxes.dropna(subset=["xmin"]).itertuples():
        cv2.rectangle(out, (int(b.xmin), int(b.ymin)), (int(b.xmax), int(b.ymax)), color, thickness)
    return out


def show_grid(image_dir: Path, ann: pd.DataFrame, image_ids: list[str], ncols: int = 4,
              titles: list[str] | None = None, crop: bool = False, pad: float = 0.25, size: float = 4.0):
    """Grid of images with their boxes; with ``crop=True`` shows the padded box region only."""
    n = len(image_ids)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * 0.75 * nrows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for k, (ax, iid) in enumerate(zip(np.atleast_1d(axes).ravel(), image_ids)):
        rows = ann[ann.image_id == iid]
        img = cv2.cvtColor(cv2.imread(str(Path(image_dir) / rows.file.iloc[0])), cv2.COLOR_BGR2RGB)
        if crop and rows.xmin.notna().any():
            b = rows.dropna(subset=["xmin"]).iloc[0]
            pw, ph = (b.xmax - b.xmin) * pad, (b.ymax - b.ymin) * pad
            x1, y1 = int(max(0, b.xmin - pw)), int(max(0, b.ymin - ph))
            x2, y2 = int(min(img.shape[1], b.xmax + pw)), int(min(img.shape[0], b.ymax + ph))
            img = img[y1:y2, x1:x2]
        else:
            img = draw_boxes(img, rows)
        ax.imshow(img)
        ax.set_title(titles[k] if titles else iid[-18:], fontsize=9)
    plt.tight_layout()
    return fig


def center_heatmap(ann: pd.DataFrame, bins: int = 20, ax=None):
    ax = ax or plt.gca()
    a = ann.dropna(subset=["cx"])
    h = ax.hist2d(a.cx, a.cy, bins=bins, range=[[0, 1], [0, 1]], cmap="magma")
    ax.invert_yaxis()
    ax.set(xlabel="box centre x (relative)", ylabel="box centre y (relative)", title="Box centre density")
    plt.colorbar(h[3], ax=ax)
    return ax
