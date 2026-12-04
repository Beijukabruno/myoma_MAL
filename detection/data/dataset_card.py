"""README.md (Hugging Face dataset card) for the exported YOLO dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SOURCE = {
    "title": "uterine fibroid ultrasound images",
    "author": "Tiantian Yang",
    "doi": "10.17632/n2zcmcypgb.2",
    "url": "https://data.mendeley.com/datasets/n2zcmcypgb/2",
    "license": "CC BY 4.0",
    "published": "2023-03-03",
}


def dataset_stats(boxes: pd.DataFrame, images: pd.DataFrame, dups: pd.DataFrame) -> dict:
    with_box = boxes.dropna(subset=["xmin"])
    per_split = images.groupby("split").agg(images=("image_id", "count"), boxes=("n_boxes", "sum"),
                                            background=("n_boxes", lambda s: int((s == 0).sum())),
                                            patients=("patient_id", "nunique"))
    return {
        "images": int(len(images)),
        "boxes": int(len(with_box)),
        "background_images": int((images.n_boxes == 0).sum()),
        "patients": int(images.patient_id.nunique()),
        "leakage_groups": int(images.group_id.nunique()),
        "near_duplicate_pairs": int(len(dups)),
        "exact_duplicate_pairs": int((dups.hamming == 0).sum()),
        "size_buckets": with_box.size_bucket.value_counts().to_dict(),
        "splits": {k: {c: int(v) for c, v in row.items()} for k, row in per_split.iterrows()},
        "authors_split": images.split_authors.value_counts().to_dict(),
    }


def write_dataset_card(out: Path, boxes: pd.DataFrame, images: pd.DataFrame, dups: pd.DataFrame) -> dict:
    s = dataset_stats(boxes, images, dups)
    split_rows = "\n".join(f"| {k} | {v['images']} | {v['boxes']} | {v['background']} | {v['patients']} |"
                           for k, v in sorted(s["splits"].items(), key=lambda kv: ["train", "val", "test"].index(kv[0])))
    card = f"""---
license: cc-by-4.0
task_categories:
- object-detection
tags:
- medical
- ultrasound
- uterine-fibroid
- yolo
pretty_name: Uterine Fibroid Ultrasound Detection (YOLO format)
size_categories:
- n<1K
---

# Uterine Fibroid Ultrasound — YOLO detection dataset

A cleaned, pseudonymised, YOLO-format re-packaging of
**"{SOURCE['title']}"** by {SOURCE['author']} (Mendeley Data, {SOURCE['published']},
DOI [{SOURCE['doi']}](https://doi.org/{SOURCE['doi']})), licensed **{SOURCE['license']}**.

- **Task:** single-class detection (`0: fibroid`; original label `肌瘤`, "myoma")
- **Images:** {s['images']} ultrasound JPEGs ({s['background_images']} with no fibroid box)
- **Boxes:** {s['boxes']}
- **Patients:** {s['patients']} (pseudonymous IDs)

## Splits

`data.yaml` uses a **patient-level** split: no patient and no near-duplicate image appears in
more than one split ({s['leakage_groups']} leakage groups), stratified by box size and background.

| split | images | boxes | background | patients |
|---|---|---|---|---|
{split_rows}

`data_authors.yaml` reproduces the original authors' train/val/test lists for comparison.
That split is image-level, so the same patient can appear in train and test.

## Use

```python
from huggingface_hub import snapshot_download
from ultralytics import YOLO

root = snapshot_download("Beijuka/uterine-fibroid-ultrasound-yolo", repo_type="dataset",
                         local_dir="uf-fibroid")   # local_dir: real files, needed for data_authors.yaml
YOLO("yolo26s.pt").train(data=f"{{root}}/data.yaml", epochs=150, imgsz=640)
```

## Files

```text
data.yaml                     patient-level split (default)
data_authors.yaml             original authors' split
split_authors_*.txt           image lists for data_authors.yaml
images/{{train,val,test}}/      JPEG images (original file names = DICOM-style UIDs)
labels/{{train,val,test}}/      YOLO txt labels (empty file = background image)
annotations.csv               every box with size, position, split and patient/group IDs
```

## Changes from the source

1. Converted Pascal VOC XML to YOLO txt; class `肌瘤` renamed `fibroid`.
2. **Removed patient names**: the source XML `<folder>`/`<path>` fields contain patient names.
   They are replaced by random IDs (`P0001`…); the mapping is not published.
3. Detected {s['near_duplicate_pairs']} near-duplicate image pairs
   ({s['exact_duplicate_pairs']} exact) with a perceptual hash and kept each group in one split.
4. Images are unchanged (no re-encoding).

## Known limitations

- Images contain **burned-in sonographer calipers and measurement text** on many fibroids, which a
  detector can use as a shortcut. Evaluate on caliper-free scans before clinical use.
- Images carry burned-in header text (machine settings, dates, hospital name, study numbers)
  exactly as in the public source.
- Single hospital (Quanzhou No.1 Hospital, per image headers), several ultrasound machines.

## Citation

```bibtex
@dataset{{yang2023uterine,
  author    = {{Yang, Tiantian}},
  title     = {{uterine fibroid ultrasound images}},
  year      = {{2023}},
  publisher = {{Mendeley Data}},
  version   = {{2}},
  doi       = {{{SOURCE['doi']}}}
}}
```
"""
    (Path(out) / "README.md").write_text(card, encoding="utf-8")
    return s
