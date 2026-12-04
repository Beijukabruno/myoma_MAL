"""Evaluate the deployed MAL pipeline (detector → SAM → explainability) through its HTTP API.

    python -m detection.evaluate_api                                   # test split, http://localhost:8000
    python -m detection.evaluate_api --split val --model sam_vit_b --out results/pipeline/val_sam_vit_b

For every image of a YOLO split it calls
- ``POST /detect`` at confidence 0.001 → threshold-free detection metrics (AP, FROC, ...)
- ``POST /label`` with the API defaults → what a user actually gets: boxes, SAM masks, explanations

and reports detection metrics, pipeline-level outcomes (found / missed / false boxes), whether the
explainability quality levels separate correct from wrong detections, mask-vs-box agreement and latency.
The Mendeley dataset has boxes only, so mask accuracy cannot be scored against ground-truth masks here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from detection import metrics as M
from detection import yolo_io

ROOT = Path(__file__).resolve().parents[1]


def post(api: str, path: str, image: Path, params: dict) -> dict:
    with open(image, "rb") as f:
        r = requests.post(f"{api}{path}", params=params, files={"image": (image.name, f, "image/jpeg")}, timeout=300)
    r.raise_for_status()
    return r.json()


def run(api: str, data_yaml: Path, split: str, model: str | None, limit: int | None = None):
    info = requests.get(f"{api}/models", timeout=60).json()
    paths = yolo_io.split_images(data_yaml, split)[:limit]
    gts, sizes = yolo_io.load_ground_truth(paths)
    preds, rows, latency = {}, [], []
    label_params = {"model": model} if model else {}
    for k, p in enumerate(paths, 1):
        det = post(api, "/detect", p, {"confidence": 0.001, "max_detections": 50})
        preds[p.stem] = (np.array([d["box"] for d in det["detections"]], float).reshape(-1, 4),
                         np.array([d["confidence"] for d in det["detections"]], float))
        t0 = time.perf_counter()
        lab = post(api, "/label", p, label_params)
        latency.append({"image_id": p.stem, "wall_ms": (time.perf_counter() - t0) * 1000, **lab["timings_ms"]})
        g = gts[p.stem]
        for inst in lab["instances"]:
            e = inst["explanation"]
            box = np.array(inst["box"], float)
            ious = M.iou_matrix(box[None], g)[0] if len(g) else np.zeros(0)
            mask_box = e["mask_bbox"]
            rows.append({"image_id": p.stem, "box": inst["box"], "gt_iou": float(ious.max()) if len(ious) else 0.0,
                         "correct": bool(len(ious) and ious.max() >= 0.5),
                         "mask_bbox_vs_gt_iou": float(M.iou_matrix(np.array(mask_box, float)[None], g)[0].max())
                         if mask_box and len(g) else 0.0,
                         **{k2: e[k2] for k2 in ("detection_confidence", "predicted_iou", "stability_score",
                                                 "uncertain_fraction", "box_agreement", "box_fill_ratio",
                                                 "n_components", "combined_confidence", "quality")},
                         "flags": " | ".join(e["flags"])})
        if k % 20 == 0:
            print(f"  {k}/{len(paths)} images")
    return info, paths, gts, sizes, preds, pd.DataFrame(rows), pd.DataFrame(latency)


def summarise(info, paths, gts, sizes, preds, inst: pd.DataFrame, lat: pd.DataFrame) -> dict:
    conf = info["detector"]["default_confidence"]
    det_report = M.full_report(preds, gts, sizes, conf=conf, n_boot=500)
    n_gt = sum(len(g) for g in gts.values())
    # one TP per GT (duplicates count as wrong boxes)
    tp = 0
    for iid, g in gts.items():
        boxes = [r.box for r in inst[inst.image_id == iid].itertuples()]
        if len(g) and boxes:
            I = M.iou_matrix(np.array(boxes, float), g)
            tp += int((I.max(axis=0) >= 0.5).sum())
    quality = (inst.groupby(["quality", "correct"]).size().unstack(fill_value=0)
               .reindex(["high", "review", "low"]).fillna(0).astype(int)) if len(inst) else pd.DataFrame()
    return {
        "detector": info["detector"]["name"], "detector_source": info["detector"]["source"],
        "segmenter": inst.attrs.get("model") or info["default_segmenter"], "confidence": conf,
        "images": len(paths), "gt_boxes": n_gt,
        "detection": det_report,
        "pipeline": {
            "instances_returned": int(len(inst)), "fibroids_found": tp, "fibroids_missed": n_gt - tp,
            "wrong_boxes": int(len(inst) - inst.correct.sum()) if len(inst) else 0,
            "sensitivity": tp / max(n_gt, 1),
            "precision": float(inst.correct.mean()) if len(inst) else float("nan"),
            "quality_vs_correct": quality.to_dict(orient="index"),
            "correct_by_quality": inst.groupby("quality").correct.mean().to_dict() if len(inst) else {},
            "mask_bbox_vs_gt_iou_mean_correct": float(inst[inst.correct].mask_bbox_vs_gt_iou.mean()) if len(inst) else float("nan"),
            "predicted_iou_mean": float(inst.predicted_iou.mean()) if len(inst) else float("nan"),
            "stability_mean": float(inst.stability_score.mean()) if len(inst) else float("nan"),
            "explain_auroc_combined_confidence": M.auroc(inst.correct.to_numpy(), inst.combined_confidence.to_numpy())
            if len(inst) else float("nan"),
        },
        "latency_ms": {c: {"mean": float(lat[c].mean()), "p95": float(lat[c].quantile(0.95))}
                       for c in lat.columns if c != "image_id"},
    }


def report_md(s: dict, split: str) -> str:
    d, p, op = s["detection"], s["pipeline"], s["detection"]["operating_point"]
    q = p["quality_vs_correct"]
    qrows = "\n".join(f"| {k} | {v.get(True, 0)} | {v.get(False, 0)} | "
                      f"{(v.get(True, 0) / max(v.get(True, 0) + v.get(False, 0), 1)):.1%} |" for k, v in q.items())
    lat = s["latency_ms"]
    lrows = "\n".join(f"| {k} | {v['mean']:.0f} | {v['p95']:.0f} |" for k, v in lat.items())
    ci = d["bootstrap_95ci"]["AP50"]
    return f"""# Deployed pipeline evaluation — {split} split

**Detector:** `{s['detector']}` (`{s['detector_source']}`, confidence {s['confidence']:.3f}) ·
**Segmenter:** `{s['segmenter']}` · {s['images']} images, {s['gt_boxes']} fibroids.
Measured through the running API (`/detect`, `/label`).

## Detection (threshold-free, from `/detect` at confidence 0.001)

| metric | value |
|---|---|
| AP50 (95 % CI) | {d['AP50']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] |
| AP75 | {d['AP75']:.3f} |
| AP50-95 | {d['AP50_95']:.3f} |
| FROC CPM | {d['froc']['CPM']:.3f} |
| sensitivity @ 1 FP/image | {d['froc']['sens@1FP']:.3f} |
| precision / recall / F1 at {op['conf']:.3f} | {op['precision']:.3f} / {op['recall']:.3f} / {op['F1']:.3f} |

## What a user gets from `/label` (API defaults)

| outcome | count |
|---|---|
| fibroids found (box IoU ≥ 0.5) | {p['fibroids_found']} of {s['gt_boxes']} ({p['sensitivity']:.1%}) |
| fibroids missed | {p['fibroids_missed']} |
| boxes returned / wrong boxes | {p['instances_returned']} / {p['wrong_boxes']} |
| SAM predicted IoU (mean) | {p['predicted_iou_mean']:.3f} |
| SAM mask stability (mean) | {p['stability_mean']:.3f} |
| mask bounding box vs GT box IoU (correct instances) | {p['mask_bbox_vs_gt_iou_mean_correct']:.3f} |

## Does the quality level track correctness?

| quality | correct boxes | wrong boxes | share correct |
|---|---|---|---|
{qrows}

AUROC of `combined_confidence` for separating correct from wrong boxes:
**{p['explain_auroc_combined_confidence']:.3f}** (0.5 = no signal; needs both correct and wrong boxes).

## Latency (ms per image, this machine)

| stage | mean | p95 |
|---|---|---|
{lrows}

> No ground-truth masks exist for this dataset, so SAM mask accuracy is not scored here; the
> mask-box agreement above is a sanity check only. Use `/evaluate` with real masks for Dice/IoU.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--data", type=Path, default=ROOT / "data/external/uf_mendeley_v2/yolo/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default=None, help="segmenter id; default = API default")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    info, paths, gts, sizes, preds, inst, lat = run(a.api, a.data, a.split, a.model, a.limit)
    inst.attrs["model"] = a.model
    s = summarise(info, paths, gts, sizes, preds, inst, lat)
    out = a.out or ROOT / "results" / "pipeline" / f"{s['detector']}__{s['segmenter']}__{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    det = dict(s["detection"]); det["froc"] = {k: v for k, v in det["froc"].items() if k != "curve"}
    det["localisation"] = {k: v for k, v in det["localisation"].items() if k != "ious"}
    (out / "metrics.json").write_text(json.dumps({**s, "detection": det}, indent=2, default=float))
    inst.to_csv(out / "instances.csv", index=False)
    lat.to_csv(out / "latency.csv", index=False)
    (out / "REPORT.md").write_text(report_md(s, a.split), encoding="utf-8")
    print((out / "REPORT.md").read_text())
    print("saved to", out)


if __name__ == "__main__":
    main()
