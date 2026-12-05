"""Build fibroid detection dataset v2 = Mendeley UF + UFUV (see detection/sources/AUDIT.md).

    python -m detection.prepare_dataset_v2

Inputs (git-ignored, see detection/README.md):
  data/uf_mendeley/annotations.csv + data/external/uf_mendeley_v2/raw/JPEGImages   (v1 build)
  data/external/ufuv/uterine/                                                       (UFUV.zip extracted)
Outputs:
  data/fibroid_v2/{annotations,images,ufuv_frames}.csv, summary.json                (tracked)
  data/external/fibroid_v2/yolo/   complete local dataset; uploaded without UFUV images
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from detection.data import ufuv
from detection.data.dataset_card_v2 import write_card
from detection.data.voc import add_box_features
from detection.data.yolo_export import yolo_line

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def mendeley_boxes(tables: Path) -> pd.DataFrame:
    a = pd.read_csv(tables / "annotations.csv")
    a = a.assign(source="mendeley", group=a.group_id, label=a.label.fillna("fibroid"))
    a.loc[a.xmin.isna(), "label"] = None
    return a[["image_id", "file", "source", "split", "group", "patient_id", "width", "height", "label",
              "xmin", "ymin", "xmax", "ymax"]]


def ufuv_boxes(root: Path, step: int, val_videos: int, seed: int) -> pd.DataFrame:
    b = ufuv.index_frames(root, step=step)
    b["split"] = ufuv.video_split(b, val_videos=val_videos, seed=seed)
    b = b.assign(group=b.video, patient_id=None, label="fibroid")
    b.loc[b.xmin.isna(), "label"] = None
    return b


def write_split_lists(out: Path, images: pd.DataFrame, source: str, names: str) -> None:
    for s in SPLITS:
        sub = images[(images.source == source) & (images.split == s)]
        (out / f"split_{source}_{s}.txt").write_text("".join(f"./images/{s}/{f}\n" for f in sub.file))
    (out / f"data_{source}.yaml").write_text(
        f"# Only the {source} part of dataset v2 (same files, image lists)\n"
        f"train: split_{source}_train.txt\nval: split_{source}_val.txt\ntest: split_{source}_test.txt\n"
        f"names:\n{names}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mendeley-tables", type=Path, default=ROOT / "data/uf_mendeley")
    ap.add_argument("--mendeley-images", type=Path, default=ROOT / "data/external/uf_mendeley_v2/raw/JPEGImages")
    ap.add_argument("--ufuv-root", type=Path, default=ROOT / "data/external/ufuv/uterine")
    ap.add_argument("--tables", type=Path, default=ROOT / "data/fibroid_v2")
    ap.add_argument("--out", type=Path, default=ROOT / "data/external/fibroid_v2/yolo")
    ap.add_argument("--ufuv-step", type=int, default=5, help="keep every n-th video frame")
    ap.add_argument("--ufuv-val-videos", type=int, default=13)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset-repo", default="Beijuka/uterine-fibroid-ultrasound-detection-v2")
    a = ap.parse_args(argv)

    m = mendeley_boxes(a.mendeley_tables)
    u = ufuv_boxes(a.ufuv_root, a.ufuv_step, a.ufuv_val_videos, a.seed)
    boxes = add_box_features(pd.concat([m, u.drop(columns=["video", "frame", "release_split", "src_path"])],
                                       ignore_index=True))
    images = (boxes.groupby("image_id")
              .agg(file=("file", "first"), source=("source", "first"), split=("split", "first"),
                   group=("group", "first"), width=("width", "first"), height=("height", "first"),
                   n_boxes=("xmin", "count"))
              .reset_index())
    frames = (u.drop_duplicates("image_id")[["image_id", "file", "video", "frame", "release_split", "src_path"]]
              .merge(images[["image_id", "split"]], on="image_id"))

    # Leakage guard: a group (Mendeley patient/duplicate group, UFUV video) must sit in exactly one split.
    assert (images.groupby("group").split.nunique() == 1).all(), "group spans several splits"

    # Tracked tables
    a.tables.mkdir(parents=True, exist_ok=True)
    boxes.to_csv(a.tables / "annotations.csv", index=False)
    images.to_csv(a.tables / "images.csv", index=False)
    frames[["image_id", "file", "split", "video", "frame", "src_path"]].to_csv(a.tables / "ufuv_frames.csv", index=False)

    # Local YOLO dataset (complete, including UFUV frames copied from the extracted archive)
    out = a.out
    if out.exists():
        shutil.rmtree(out)
    lines = {i: [yolo_line(r) for r in g.dropna(subset=["xmin"]).itertuples()] for i, g in boxes.groupby("image_id")}
    src_of = dict(zip(frames.image_id, frames.src_path))
    for img in images.itertuples():
        (out / "images" / img.split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / img.split).mkdir(parents=True, exist_ok=True)
        src = (a.mendeley_images / img.file) if img.source == "mendeley" else (a.ufuv_root.parent / src_of[img.image_id])
        shutil.copy2(src, out / "images" / img.split / img.file)
        (out / "labels" / img.split / f"{Path(img.file).stem}.txt").write_text("\n".join(lines.get(img.image_id, [])))

    names = "  0: fibroid"
    (out / "data.yaml").write_text(
        "# Dataset v2 = Mendeley UF + UFUV. Run build_ufuv.py first if images/*/ufuv_* are missing.\n"
        f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    for source in ("mendeley", "ufuv"):
        write_split_lists(out, images, source, names)
    boxes.to_csv(out / "annotations.csv", index=False)
    frames[["image_id", "file", "split", "video", "frame", "src_path"]].to_csv(out / "ufuv_frames.csv", index=False)
    template = (Path(__file__).parent / "data" / "build_ufuv_template.py").read_text()
    (out / "build_ufuv.py").write_text(template.replace("{repo}", ufuv.UFUV_REPO)
                                       .replace("{revision}", ufuv.UFUV_REVISION)
                                       .replace("{sha256}", ufuv.UFUV_ZIP_SHA256)
                                       .replace("{{", "{").replace("}}", "}"))
    stats = write_card(out, boxes, images, a.dataset_repo, a.ufuv_step)
    (a.tables / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
