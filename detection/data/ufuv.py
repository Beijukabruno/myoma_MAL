"""UFUV (LGRNet, MICCAI 2024) uterine fibroid ultrasound videos → detection boxes.

Source: https://huggingface.co/datasets/huihuixu/uterine_fibroid_ultrasound_video_segmentation
Layout after unzipping UFUV.zip:  uterine/{train,test}/{images,masks}/IM_XXXX/NNNNN.png
Masks are binary (0/255); each connected component becomes one fibroid box.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

UFUV_REPO = "huihuixu/uterine_fibroid_ultrasound_video_segmentation"
UFUV_ZIP = "UFUV.zip"
UFUV_REVISION = "be0dbc22d98474bd6d4c3d9614498eeb43e52987"   # Hub commit audited on 2026-12-05
UFUV_ZIP_SHA256 = "57dd9ba39c640efea04460e3a0014da972fde55d8715ec883eb89bdd253f7bdf"
MIN_COMPONENT_FRAC = 0.002            # drop mask fragments smaller than 0.2 % of the frame


def mask_to_boxes(mask: np.ndarray, min_frac: float = MIN_COMPONENT_FRAC) -> list[tuple[int, int, int, int]]:
    """Binary mask -> [(xmin, ymin, xmax, ymax)] one per connected component."""
    m = (mask > 127).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if area >= min_frac * m.size:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return boxes


def index_frames(root: str | Path, step: int = 5) -> pd.DataFrame:
    """Every ``step``-th frame of every video, with its boxes. One row per box."""
    root = Path(root)
    rows = []
    for release_split in ("train", "test"):
        for vdir in sorted((root / release_split / "images").iterdir()):
            frames = sorted(vdir.iterdir())
            for k, frame in enumerate(frames):
                if k % step:
                    continue
                mask = cv2.imread(str(root / release_split / "masks" / vdir.name / frame.name), cv2.IMREAD_GRAYSCALE)
                h, w = mask.shape
                image_id = f"ufuv_{vdir.name}_{frame.stem}"
                base = {"image_id": image_id, "file": f"{image_id}{frame.suffix}", "source": "ufuv",
                        "video": vdir.name, "frame": frame.name, "release_split": release_split,
                        "src_path": f"uterine/{release_split}/images/{vdir.name}/{frame.name}",
                        "width": w, "height": h}
                boxes = mask_to_boxes(mask)
                if not boxes:
                    rows.append({**base, "xmin": np.nan, "ymin": np.nan, "xmax": np.nan, "ymax": np.nan})
                for x1, y1, x2, y2 in boxes:
                    rows.append({**base, "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2})
    return pd.DataFrame(rows)


def video_split(boxes: pd.DataFrame, val_videos: int = 13, seed: int = 42) -> pd.Series:
    """Keep the release test videos as test; move ``val_videos`` train videos to val (whole videos)."""
    vids = boxes[["video", "release_split"]].drop_duplicates()
    train_vids = vids[vids.release_split == "train"].video.to_numpy()
    rng = np.random.default_rng(seed)
    val = set(rng.choice(train_vids, size=val_videos, replace=False))
    split = {v: ("test" if r == "test" else "val" if v in val else "train")
             for v, r in zip(vids.video, vids.release_split)}
    return boxes.video.map(split).rename("split")
