"""Write an Ultralytics-ready dataset: images/, labels/, data.yaml (+ alternative split YAMLs)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


def yolo_line(row, class_id: int = 0) -> str:
    cx = (row.xmin + row.xmax) / 2 / row.width
    cy = (row.ymin + row.ymax) / 2 / row.height
    w = (row.xmax - row.xmin) / row.width
    h = (row.ymax - row.ymin) / row.height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def export_yolo(boxes: pd.DataFrame, images: pd.DataFrame, image_dir: str | Path, out_dir: str | Path,
                class_names: list[str], split_col: str = "split",
                extra_splits: dict[str, str] | None = None) -> Path:
    """Export to ``out_dir`` using ``split_col`` for the folder layout.

    ``extra_splits`` maps a YAML name to another split column; those are written as image-list
    files (splits/<name>_{train,val,test}.txt) plus ``data_<name>.yaml`` so the same images can
    be trained with a different split without duplicating files.
    Background images get an empty label file (Ultralytics treats them as negatives).
    """
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    lines = {iid: [yolo_line(r) for r in g.dropna(subset=["xmin"]).itertuples()]
             for iid, g in boxes.groupby("image_id")}
    for img in images.itertuples():
        split = getattr(img, split_col)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(image_dir) / img.file, out / "images" / split / img.file)
        (out / "labels" / split / f"{Path(img.file).stem}.txt").write_text("\n".join(lines.get(img.image_id, [])))

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(class_names))
    (out / "data.yaml").write_text(
        f"# Patient-level split (no patient or near-duplicate image spans two splits)\n"
        f"# No 'path:' key: Ultralytics then resolves paths relative to this file\n"
        f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")

    # List files live at the dataset root: Ultralytics resolves './' relative to the list file.
    for name, col in (extra_splits or {}).items():
        for split in ("train", "val", "test"):
            subset = images[images[col] == split]
            paths = [f"./images/{getattr(r, split_col)}/{r.file}" for r in subset.itertuples()]
            (out / f"split_{name}_{split}.txt").write_text("\n".join(paths) + "\n")
        (out / f"data_{name}.yaml").write_text(
            f"# Alternative split '{name}' over the same image files\n"
            f"train: split_{name}_train.txt\nval: split_{name}_val.txt\n"
            f"test: split_{name}_test.txt\nnames:\n{names}\n")
    return out
