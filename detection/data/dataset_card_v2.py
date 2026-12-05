"""README.md (Hugging Face dataset card) for detection dataset v2 (Mendeley UF + UFUV)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SPLITS = ["train", "val", "test"]


def stats(boxes: pd.DataFrame, images: pd.DataFrame) -> dict:
    with_box = boxes.dropna(subset=["xmin"])
    out = {"images": int(len(images)), "boxes": int(len(with_box)),
           "background_images": int((images.n_boxes == 0).sum()), "by_source": {}}
    for src, g in images.groupby("source"):
        b = with_box[with_box.source == src]
        out["by_source"][src] = {
            "images": int(len(g)), "boxes": int(len(b)), "groups": int(g.group.nunique()),
            "background": int((g.n_boxes == 0).sum()),
            "median_box_area_pct": round(float(100 * b.rel_area.median()), 2),
            "size_buckets": b.size_bucket.value_counts().to_dict(),
            "splits": {s: {"images": int((g.split == s).sum()), "boxes": int((b.split == s).sum()),
                           "groups": int(g[g.split == s].group.nunique())} for s in SPLITS},
        }
    return out


def write_card(out: Path, boxes: pd.DataFrame, images: pd.DataFrame, repo: str, ufuv_step: int) -> dict:
    s = stats(boxes, images)
    m, u = s["by_source"]["mendeley"], s["by_source"]["ufuv"]
    rows = "\n".join(
        f"| {sp} | {m['splits'][sp]['images']} | {m['splits'][sp]['boxes']} | {m['splits'][sp]['groups']} | "
        f"{u['splits'][sp]['images']} | {u['splits'][sp]['boxes']} | {u['splits'][sp]['groups']} | "
        f"{m['splits'][sp]['images'] + u['splits'][sp]['images']} |" for sp in SPLITS)
    card = f"""---
license: other
license_name: mixed-cc-by-4.0-and-mit
task_categories:
- object-detection
tags:
- medical
- ultrasound
- uterine-fibroid
- myoma
- yolo
pretty_name: Uterine Fibroid Ultrasound Detection v2 (Mendeley UF + UFUV)
size_categories:
- 1K<n<10K
---

# Uterine fibroid ultrasound detection — dataset v2

Single-class (`0: fibroid`) YOLO detection dataset combining the two openly available, documented
uterine-fibroid ultrasound sources that passed our source audit:

| Source | Images | Boxes | Independent units | Probe / look | Licence |
|---|---|---|---|---|---|
| **Mendeley UF** — Yang (2023), DOI [10.17632/n2zcmcypgb.2](https://doi.org/10.17632/n2zcmcypgb.2) | {m['images']} | {m['boxes']} | {m['groups']} patient groups | transabdominal; burned-in calipers and header text | CC BY 4.0 |
| **UFUV** — Xu et al., MICCAI 2024 ([HF](https://huggingface.co/datasets/huihuixu/uterine_fibroid_ultrasound_video_segmentation)) | {u['images']} frames | {u['boxes']} | {u['groups']} videos | transvaginal; cropped scan sector, no calipers | MIT |
| **Total** | **{s['images']}** | **{s['boxes']}** | | | |

Median box size: Mendeley {m['median_box_area_pct']} % of the image, UFUV {u['median_box_area_pct']} %.

## ⚠ Build step: UFUV images are not stored here

UFUV frames are **not redistributed**. This repo holds their **labels** (`labels/*/ufuv_*.txt`,
boxes derived from the authors' segmentation masks) and `build_ufuv.py`, which downloads the original
archive from the authors' Hugging Face repo (pinned revision, SHA-256 verified) and copies the
{u['images']} selected frames into `images/`:

```bash
pip install huggingface_hub
python build_ufuv.py
```

```python
from huggingface_hub import snapshot_download
import subprocess, sys
root = snapshot_download("{repo}", repo_type="dataset", local_dir="fibroid-v2")
subprocess.run([sys.executable, f"{{root}}/build_ufuv.py"], check=True)
# then: YOLO("yolo26s.pt").train(data=f"{{root}}/data.yaml", ...)
```

Without the build step, train only on `data_mendeley.yaml`.

## Splits (no patient or video in more than one split)

| split | Mendeley images | boxes | patient groups | UFUV frames | boxes | videos | total images |
|---|---|---|---|---|---|---|---|
{rows}

- **Mendeley:** patient-level split from dataset v1 (patients + near-duplicate images grouped), stratified by box size.
- **UFUV:** the authors' 17 test videos stay test; {u['splits']['val']['groups']} training videos (seeded) are moved to val.
  Every {ufuv_step}th frame is used (10 per video), so 100 videos do not outweigh 788 patients.

| file | content |
|---|---|
| `data.yaml` | full v2 (after `build_ufuv.py`) |
| `data_mendeley.yaml` / `data_ufuv.yaml` | one source only — use for per-source evaluation |
| `annotations.csv` | every box with `source`, `split`, `group`, size features |
| `ufuv_frames.csv` | which UFUV frame each `ufuv_*` file is |

## How the sources were chosen

Nine public "uterine fibroid" candidates were audited (provenance, annotation quality, novelty,
modality, licence, privacy). Findings, in short:

- Five Roboflow Universe projects (School Project, DMZPK, Capstone, Nynzzes V3, Project80) are
  **re-uploads of the Mendeley images** — 870 of their 1,428 distinct images — mostly with re-drawn,
  looser or image-level boxes. School Project's boxes cover ~74 % of the image.
- SIAT (Roboflow) is animated hysteroscopy video, not ultrasound.
- Ishak (Roboflow) shows patient names, ages and scan dates on screen captures; excluded.
- Research datasets from Quzhou (MAF-Net) and Shunde are available only on request.

Full audit: `detection/sources/AUDIT.md` in [Beijukabruno/myoma_MAL](https://github.com/Beijukabruno/myoma_MAL).

## Known limitations

- Two hospitals' worth of data; neither matches every scanner in clinical use.
- Mendeley boxes sit on burned-in calipers (shortcut risk); UFUV has none — report results per source.
- UFUV frames from one video are correlated: its effective sample size is {u['groups']} videos.
- UFUV boxes are derived from masks (one box per connected component ≥ 0.2 % of the frame).
- Background images: {s['background_images']} (all Mendeley).

## Citation

```bibtex
@dataset{{yang2023uterine,
  author = {{Yang, Tiantian}}, title = {{uterine fibroid ultrasound images}}, year = {{2023}},
  publisher = {{Mendeley Data}}, version = {{2}}, doi = {{10.17632/n2zcmcypgb.2}}
}}
@inproceedings{{xu2024lgrnet,
  title = {{LGRNet: Local-Global Reciprocal Network for Uterine Fibroid Segmentation in Ultrasound Videos}},
  author = {{Xu, Huihui and Yang, Yijun and Aviles-Rivero, Angelica I and Yang, Guang and Qin, Jing and Zhu, Lei}},
  booktitle = {{MICCAI}}, year = {{2024}}
}}
```
"""
    (Path(out) / "README.md").write_text(card, encoding="utf-8")
    return s
