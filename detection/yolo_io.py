"""Read YOLO-format splits and collect Ultralytics predictions in the format detection.metrics expects."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def split_images(data_yaml: str | Path, split: str) -> list[Path]:
    """Image paths for a split, whether the YAML points to a folder or to an image-list .txt."""
    data_yaml = Path(data_yaml)
    cfg = yaml.safe_load(data_yaml.read_text())
    root = (data_yaml.parent / cfg.get("path", ".")).resolve()
    entry = root / cfg[split]
    if entry.suffix == ".txt":
        lines = [l.strip() for l in entry.read_text().splitlines() if l.strip()]
        return [(entry.parent / l).resolve() if l.startswith("./") else Path(l) for l in lines]
    return sorted(p for p in entry.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_ground_truth(image_paths: list[Path]) -> tuple[dict, dict]:
    """(gts, sizes): gts[image_id] = (N,4) xyxy pixels; sizes[image_id] = (w, h)."""
    gts, sizes = {}, {}
    for p in image_paths:
        w, h = Image.open(p).size
        boxes = []
        lp = label_path(p)
        if lp.exists():
            for line in lp.read_text().split("\n"):
                if line.strip():
                    _, cx, cy, bw, bh = map(float, line.split()[:5])
                    boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        gts[p.stem] = np.array(boxes, float).reshape(-1, 4)
        sizes[p.stem] = (w, h)
    return gts, sizes


def predict(model, image_paths: list[Path], imgsz: int = 640, conf: float = 0.001, iou: float = 0.6,
            batch: int = 16, device=None) -> tuple[dict, dict]:
    """(preds, speed_ms). Low ``conf`` keeps the full score range for PR/FROC curves."""
    preds, speeds = {}, []
    for i in range(0, len(image_paths), batch):
        chunk = [str(p) for p in image_paths[i:i + batch]]
        for p, r in zip(chunk, model.predict(chunk, imgsz=imgsz, conf=conf, iou=iou, verbose=False,
                                             device=device, max_det=50)):
            preds[Path(p).stem] = (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
            speeds.append(r.speed)
    speed = {k: float(np.mean([s[k] for s in speeds])) for k in speeds[0]} if speeds else {}
    return preds, speed
