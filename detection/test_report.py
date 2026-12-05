"""Full Markdown breakdown of a training run's test results (also used as the HF model card).

    python -m detection.test_report results/detector/<run>      # writes <run>/REPORT.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASET_REPO = "Beijuka/uterine-fibroid-ultrasound-yolo"


def _f(v, nd=3):
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _ci(r, key):
    c = (r.get("bootstrap_95ci") or {}).get(key)
    return f"{c['estimate']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]" if c else "–"


def build_report(s: dict, images: dict[str, str] | None = None, model_card: bool = False) -> str:
    v, t = s["val"], s["test"]
    images = images or {}
    dataset = s.get("dataset", DATASET_REPO)
    sets = [("val", v), ("test", t)]
    parts = []
    if model_card:
        parts.append(f"""---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags: [yolo, ultrasound, uterine-fibroid, medical]
datasets: [{dataset}]
---
""")
    parts.append(f"""# Fibroid detector — {s['run']}

YOLO detector for uterine fibroids in ultrasound, trained on
[{dataset}](https://huggingface.co/datasets/{dataset})
({s.get("dataset_note", "source: Yang 2023, Mendeley Data, DOI 10.17632/n2zcmcypgb.2, CC BY 4.0")}).

> Research use only. Test images come from the same hospital as training and carry burned-in
> sonographer calipers, so these scores are optimistic for caliper-free scans.

## Setup

{_table(["setting", "value"], [
    ["base model", s["model"]], ["split", s["data_yaml"]], ["image size", s["imgsz"]],
    ["epochs (run / requested)", f"{s['epochs_run']} / {s['epochs_requested']}"],
    ["training time (min)", s["train_minutes"]], ["seed", s["seed"]],
    ["operating confidence (best F1 on val)", s["operating_conf"]],
    ["ultralytics / torch", f"{s['environment']['ultralytics']} / {s['environment']['torch']}"],
    ["hardware", s["environment"].get("gpu") or "CPU"],
])}

## Headline results

Threshold-free metrics use all detections; operating-point metrics use the confidence chosen on
**validation** and applied unchanged to **test**.

{_table(["metric", "val", "test"], [
    ["images / GT boxes", f"{v['n_images']} / {v['n_gt']}", f"{t['n_images']} / {t['n_gt']}"],
    ["AP50", v["AP50"], t["AP50"]], ["AP75", v["AP75"], t["AP75"]], ["AP50-95", v["AP50_95"], t["AP50_95"]],
    ["AP50 (95 % CI)", _ci(v, "AP50"), _ci(t, "AP50")],
    ["AP75 (95 % CI)", _ci(v, "AP75"), _ci(t, "AP75")],
    ["AP50-95 (95 % CI)", _ci(v, "AP50_95"), _ci(t, "AP50_95")],
    ["precision", v["operating_point"]["precision"], t["operating_point"]["precision"]],
    ["recall (sensitivity)", v["operating_point"]["recall"], t["operating_point"]["recall"]],
    ["F1", v["operating_point"]["F1"], t["operating_point"]["F1"]],
    ["false positives / image", v["operating_point"]["FP_per_image"], t["operating_point"]["FP_per_image"]],
    ["FROC CPM", v["froc"]["CPM"], t["froc"]["CPM"]],
    ["image-level AUROC", v["image_level"]["AUROC"], t["image_level"]["AUROC"]],
    ["mean IoU of found fibroids", v["localisation"]["iou_mean"], t["localisation"]["iou_mean"]],
    ["calibration error (ECE)", v["calibration"]["ECE"], t["calibration"]["ECE"]],
])}
""")
    if images.get("curves"):
        parts.append(f"![Test curves]({images['curves']})\n")

    op = t["operating_point"]
    parts.append(f"""## Test set in detail

### Detection counts at confidence {op['conf']:.3f}

{_table(["", "count"], [["true positives (fibroids found)", op["TP"]], ["false negatives (missed)", op["FN"]],
                       ["false positives (extra boxes)", op["FP"]], ["images", t["n_images"]]])}

### AP at each IoU threshold

{_table(["IoU", "AP"], [[k, val] for k, val in t["AP_per_iou"].items()])}

Duplicate annotations in the dataset agree at IoU 0.92–0.95, so thresholds above ~0.9 exceed label precision.
""")
    coco = t.get("coco")
    if isinstance(coco, dict):
        parts.append(f"""### COCO metrics (pycocotools)

{_table(["metric", "value"], [[k, val] for k, val in coco.items()])}
""")
    fr = {k: val for k, val in t["froc"].items() if k.startswith("sens@")}
    parts.append(f"""### FROC — sensitivity vs false positives per image

{_table(["FP / image", "sensitivity"], [[k.replace("sens@", "").replace("FP", ""), val] for k, val in fr.items()])}

CPM (mean of the above): **{t['froc']['CPM']:.3f}**

### Image level ("is there a fibroid?")

{_table(["metric", "value"], [[k, t["image_level"][k]] for k in
        ("positives", "negatives", "AUROC", "sensitivity", "specificity", "TP", "FN", "FP", "TN")])}

Specificity rests on only {t['image_level']['negatives']} background image(s); treat it as indicative.

### Localisation of found fibroids

{_table(["metric", "value"], [[k, t["localisation"][k]] for k in
        ("matched_gt", "iou_mean", "iou_median", "iou_ge_0.5", "iou_ge_0.75", "centre_error_rel_mean")])}

### Calibration

ECE **{t['calibration']['ECE']:.3f}** (0 = confidences match observed accuracy).

{_table(["confidence bin", "detections", "mean confidence", "fraction correct"],
        [[f"{b['lo']:.1f}–{b['hi']:.1f}", b["count"], b["confidence"], b["accuracy"]] for b in t["calibration"]["bins"]])}
""")
    for name, rows in t.get("breakdowns", {}).items():
        parts.append(f"""### By {name}

{_table(["group", "images", "GT boxes", "AP50", "precision", "recall", "F1", "FP / image"],
        [[r["group"], r["images"], r["gt_boxes"], r["AP50"], r["precision"], r["recall"], r["F1"], r["FP_per_image"]]
         for r in rows])}
""")
    ul = s.get("ultralytics_val", {})
    if ul:
        parts.append(f"""## Ultralytics validator (reference)

Ultralytics uses its own interpolation and up to 300 detections per image, so its mAP differs slightly
from the COCO-definition numbers above.

{_table(["metric", "val", "test"], [[k, ul["val"].get(k), ul["test"].get(k)]
        for k in ("precision", "recall", "mAP50", "mAP75", "mAP50-95")])}
""")
    sp = s.get("inference_speed_ms", {}).get("test", {})
    parts.append(f"""## Speed

{_table(["stage", "ms / image"], [[k, val] for k, val in sp.items()])}

Hardware: {s['environment'].get('gpu') or 'CPU'}.
""")
    for title, key in (("Training curves", "training"), ("Confusion matrix (Ultralytics)", "confusion"),
                       ("PR curve (Ultralytics)", "pr")):
        if images.get(key):
            parts.append(f"### {title}\n\n![{title}]({images[key]})\n")
    parts.append(f"""## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("<this-repo>", "model.pt"))
results = model("ultrasound.png", imgsz={s['imgsz']}, conf={s['operating_conf']:.3f})
```

In the Myoma MAL API: `MAL_DETECTOR_WEIGHTS=hf://<this-repo>/model.pt` (imgsz and confidence are read
from `deploy.json`).
""")
    return "\n".join(parts)


def write_report(run_dir: Path, model_card: bool = False) -> Path:
    run_dir = Path(run_dir)
    s = json.loads((run_dir / "metrics.json").read_text())
    images = {k: f for k, f in (("curves", "test_curves.png"), ("training", "training_curves.png"),
                                ("confusion", "confusion_matrix_normalized.png"), ("pr", "BoxPR_curve.png"))
              if (run_dir / f).exists()}
    out = run_dir / ("README.md" if model_card else "REPORT.md")
    text = build_report(s, images, model_card)
    extra = run_dir / "extra_report.md"          # optional run-specific sections (e.g. per-source, baselines)
    if extra.exists():
        text += "\n" + extra.read_text(encoding="utf-8")
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    print(write_report(ap.parse_args().run_dir))
