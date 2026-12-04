"""Build the cleaned, pseudonymised, YOLO-ready version of the Mendeley UF dataset.

    python -m detection.prepare_uf_mendeley            # from the repo root

Inputs  (git-ignored):  data/external/uf_mendeley_v2/raw/{JPEGImages,Annotations}
                        data/external/uf_mendeley_v2/authors_code/.../ImageSets/Main/*.txt
Outputs (tracked):      data/uf_mendeley/{annotations,images,near_duplicates}.csv
        (private):      data/private/uf_mendeley_patient_map.csv
        (git-ignored):  data/external/uf_mendeley_v2/yolo/   <- upload this folder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from detection.data.dataset_card import write_dataset_card
from detection.data.voc import (dhash, grouped_split, hash_to_hex, image_table, near_duplicate_pairs,
                                parse_voc_dir, pseudonymise, read_voc_imagesets, union_groups)
from detection.data.yolo_export import export_yolo

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = {"肌瘤": "fibroid"}           # 肌瘤 = myoma / fibroid
DUPLICATE_MAX_HAMMING = 20              # calibrated in notebooks/04_detector/01_uf_mendeley_eda


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=ROOT / "data/external/uf_mendeley_v2/raw", type=Path)
    ap.add_argument("--authors-splits", type=Path, default=ROOT / "data/external/uf_mendeley_v2/authors_code/"
                    "YOLOv3&Efficientnet Code/VOCdevkit/VOC2007/ImageSets/Main")
    ap.add_argument("--tables", default=ROOT / "data/uf_mendeley", type=Path)
    ap.add_argument("--private", default=ROOT / "data/private", type=Path)
    ap.add_argument("--out", default=ROOT / "data/external/uf_mendeley_v2/yolo", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    img_dir, ann_dir = args.raw / "JPEGImages", args.raw / "Annotations"
    boxes = parse_voc_dir(ann_dir, img_dir)
    boxes["label_original"] = boxes["label"]
    boxes["label"] = boxes["label"].map(CLASS_MAP)

    # 1. Privacy: patient names in <folder> -> random IDs
    boxes, private_map = pseudonymise(boxes, "source_folder", prefix="P", seed=args.seed)
    args.private.mkdir(parents=True, exist_ok=True)
    private_map.to_csv(args.private / "uf_mendeley_patient_map.csv", index=False)

    # 2. Near-duplicates + patient -> leakage groups
    images = image_table(boxes)
    hashes = {r.image_id: dhash(img_dir / r.file) for r in images.itertuples()}
    dups = near_duplicate_pairs(hashes, DUPLICATE_MAX_HAMMING)
    links = list(zip(dups.image_a, dups.image_b))
    by_patient = images.groupby("patient_id").image_id.apply(list)
    links += [(ids[0], other) for ids in by_patient for other in ids[1:]]
    rep = union_groups(images.image_id.tolist(), links)
    group_names = {g: f"G{i + 1:04d}" for i, g in enumerate(sorted(set(rep.values())))}
    images["group_id"] = images.image_id.map(rep).map(group_names)
    images["dhash"] = images.image_id.map(lambda i: hash_to_hex(hashes[i]))

    # 3. Splits: ours (grouped, stratified) and the authors' original one
    images["split"] = grouped_split(images, "group_id", "stratum", seed=args.seed)
    authors = read_voc_imagesets(args.authors_splits) if args.authors_splits.exists() else pd.Series(dtype=str)
    images["split_authors"] = images.image_id.map(authors)

    # 4. Tables (no names anywhere)
    args.tables.mkdir(parents=True, exist_ok=True)
    box_cols = ["image_id", "file", "width", "height", "patient_id", "label", "label_original",
                "xmin", "ymin", "xmax", "ymax", "box_w", "box_h", "box_area", "rel_area", "aspect",
                "cx", "cy", "size_bucket"]
    boxes = boxes.merge(images[["image_id", "group_id", "split", "split_authors"]], on="image_id")
    boxes[box_cols + ["group_id", "split", "split_authors"]].to_csv(args.tables / "annotations.csv", index=False)
    images.to_csv(args.tables / "images.csv", index=False)
    dups.to_csv(args.tables / "near_duplicates.csv", index=False)

    # 5. YOLO export + dataset card
    out = export_yolo(boxes, images, img_dir, args.out, class_names=["fibroid"],
                      extra_splits={"authors": "split_authors"} if authors.size else None)
    boxes[box_cols + ["group_id", "split", "split_authors"]].to_csv(out / "annotations.csv", index=False)
    stats = write_dataset_card(out, boxes, images, dups)
    (args.tables / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
