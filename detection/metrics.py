"""Detection metrics for the fibroid detector — far beyond mAP.

Inputs are plain per-image dicts so any detector can be evaluated:

    gts   = {image_id: np.ndarray (N, 4) xyxy}                  # may be empty (background image)
    preds = {image_id: (np.ndarray (M, 4) xyxy, np.ndarray (M,) scores)}

Everything is numpy-only except :func:`coco_metrics`, which uses pycocotools for the
official COCO numbers (AP small/medium/large, AR@1/10/100).

Metric families
---------------
- AP at IoU 0.50 / 0.75 / 0.50:0.95 (COCO 101-point interpolation)
- Precision, recall, F1 at a confidence threshold; best-F1 threshold
- FROC: sensitivity at 1/8 … 8 false positives per image, and the CPM average
- Image-level "fibroid present?" AUROC, sensitivity, specificity (max score per image)
- Localisation quality of true positives: IoU distribution, centre error
- Calibration: expected calibration error (ECE) of detection confidences
- Bootstrap 95 % confidence intervals (resampling images)
- Breakdown by any image grouping (size bucket, resolution, ...)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

Boxes = np.ndarray
Preds = Mapping[str, tuple[np.ndarray, np.ndarray]]
GTs = Mapping[str, np.ndarray]

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
FROC_FP_RATES = (0.125, 0.25, 0.5, 1, 2, 4, 8)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def iou_matrix(a: Boxes, b: Boxes) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
@dataclass
class Matches:
    """Flattened, score-sorted detections over a set of images at one IoU threshold."""
    scores: np.ndarray          # (D,)
    tp: np.ndarray              # (D,) bool
    iou: np.ndarray             # (D,) IoU with the matched GT (0 if FP)
    image_ids: np.ndarray       # (D,)
    n_gt: int
    n_images: int


def match(preds: Preds, gts: GTs, iou_thr: float = 0.5, image_ids=None) -> Matches:
    """Greedy matching per image, highest score first (COCO/VOC convention)."""
    image_ids = list(gts) if image_ids is None else list(image_ids)
    S, T, I, IDS, n_gt = [], [], [], [], 0
    for iid in image_ids:
        g = np.asarray(gts.get(iid, np.zeros((0, 4))), float).reshape(-1, 4)
        p, s = preds.get(iid, (np.zeros((0, 4)), np.zeros(0)))
        p, s = np.asarray(p, float).reshape(-1, 4), np.asarray(s, float).reshape(-1)
        n_gt += len(g)
        order = np.argsort(-s)
        p, s = p[order], s[order]
        ious = iou_matrix(p, g)
        taken = np.zeros(len(g), bool)
        for k in range(len(p)):
            best, best_iou = -1, iou_thr
            for j in range(len(g)):
                if not taken[j] and ious[k, j] >= best_iou:
                    best, best_iou = j, ious[k, j]
            if best >= 0:
                taken[best] = True
            S.append(s[k]); T.append(best >= 0); I.append(ious[k, best] if best >= 0 else 0.0); IDS.append(iid)
    order = np.argsort(-np.asarray(S, float), kind="stable")
    return Matches(np.asarray(S, float)[order], np.asarray(T, bool)[order], np.asarray(I, float)[order],
                   np.asarray(IDS, object)[order], n_gt, len(image_ids))


# --------------------------------------------------------------------------- #
# Precision / recall / AP
# --------------------------------------------------------------------------- #
def pr_curve(m: Matches) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(precision, recall, score) after each detection in score order."""
    tp = np.cumsum(m.tp)
    fp = np.cumsum(~m.tp)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(m.n_gt, 1)
    return precision, recall, m.scores


def average_precision(m: Matches) -> float:
    """COCO-style 101-point interpolated AP."""
    if m.n_gt == 0:
        return float("nan")
    precision, recall, _ = pr_curve(m)
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        above = envelope[recall >= r]
        ap += above.max() if above.size else 0.0
    return ap / 101


def ap_summary(preds: Preds, gts: GTs, image_ids=None) -> dict:
    aps = {t: average_precision(match(preds, gts, t, image_ids)) for t in IOU_THRESHOLDS}
    return {"AP50": aps[0.5], "AP75": aps[0.75], "AP50_95": float(np.nanmean(list(aps.values()))),
            "AP_per_iou": {f"{t:.2f}": v for t, v in aps.items()}}


def prf_at(m: Matches, conf: float) -> dict:
    keep = m.scores >= conf
    tp, fp = int(m.tp[keep].sum()), int((~m.tp[keep]).sum())
    fn = m.n_gt - tp
    p = tp / max(tp + fp, 1)
    r = tp / max(m.n_gt, 1)
    return {"conf": conf, "TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r,
            "F1": 2 * p * r / max(p + r, 1e-9), "FP_per_image": fp / max(m.n_images, 1)}


def best_f1_threshold(m: Matches) -> dict:
    precision, recall, scores = pr_curve(m)
    if not len(scores):
        return prf_at(m, 1.0)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return prf_at(m, float(scores[int(np.argmax(f1))]))


# --------------------------------------------------------------------------- #
# FROC (lesion detection standard)
# --------------------------------------------------------------------------- #
def froc(m: Matches, fp_rates=FROC_FP_RATES) -> dict:
    """Sensitivity at given average false positives per image; CPM = mean over the rates."""
    tp = np.cumsum(m.tp)
    fp_per_img = np.cumsum(~m.tp) / max(m.n_images, 1)
    sens = tp / max(m.n_gt, 1)
    out = {}
    for rate in fp_rates:
        ok = fp_per_img <= rate
        out[f"sens@{rate}FP"] = float(sens[ok].max()) if ok.any() else 0.0
    out["CPM"] = float(np.mean([out[f"sens@{r}FP"] for r in fp_rates]))
    out["curve"] = {"fp_per_image": fp_per_img.tolist(), "sensitivity": sens.tolist()}
    return out


# --------------------------------------------------------------------------- #
# Image level
# --------------------------------------------------------------------------- #
def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true, bool)
    pos, neg = score[y_true], score[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U with tie handling
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def image_level(preds: Preds, gts: GTs, conf: float, image_ids=None) -> dict:
    """Treat the detector as a 'fibroid present?' classifier using the max score per image."""
    image_ids = list(gts) if image_ids is None else list(image_ids)
    y = np.array([len(np.asarray(gts.get(i, [])).reshape(-1, 4)) > 0 for i in image_ids])
    s = np.array([float(np.max(preds[i][1])) if i in preds and len(preds[i][1]) else 0.0 for i in image_ids])
    pred = s >= conf
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    fp, fn = int((pred & ~y).sum()), int((~pred & y).sum())
    return {"positives": int(y.sum()), "negatives": int((~y).sum()), "conf": conf,
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1) if (~y).any() else float("nan"),
            "AUROC": auroc(y, s), "TP": tp, "TN": tn, "FP": fp, "FN": fn}


# --------------------------------------------------------------------------- #
# Localisation and calibration
# --------------------------------------------------------------------------- #
def localisation(preds: Preds, gts: GTs, conf: float, image_ids=None) -> dict:
    """IoU and centre error of each GT's best-matching detection above ``conf``."""
    image_ids = list(gts) if image_ids is None else list(image_ids)
    ious, centre_err = [], []
    for iid in image_ids:
        g = np.asarray(gts.get(iid, np.zeros((0, 4))), float).reshape(-1, 4)
        p, s = preds.get(iid, (np.zeros((0, 4)), np.zeros(0)))
        p = np.asarray(p, float).reshape(-1, 4)[np.asarray(s) >= conf]
        if len(g) == 0 or len(p) == 0:
            continue
        M = iou_matrix(g, p)
        for j in range(len(g)):
            k = int(np.argmax(M[j]))
            if M[j, k] > 0:
                ious.append(M[j, k])
                gc, pc = (g[j, :2] + g[j, 2:]) / 2, (p[k, :2] + p[k, 2:]) / 2
                centre_err.append(np.linalg.norm(gc - pc) / np.linalg.norm(g[j, 2:] - g[j, :2]))
    ious = np.asarray(ious)
    return {"matched_gt": int(len(ious)), "iou_mean": float(ious.mean()) if len(ious) else float("nan"),
            "iou_median": float(np.median(ious)) if len(ious) else float("nan"),
            "iou_ge_0.5": float((ious >= 0.5).mean()) if len(ious) else float("nan"),
            "iou_ge_0.75": float((ious >= 0.75).mean()) if len(ious) else float("nan"),
            "centre_error_rel_mean": float(np.mean(centre_err)) if centre_err else float("nan"),
            "ious": ious.tolist()}


def calibration(m: Matches, n_bins: int = 10) -> dict:
    """ECE: |confidence - fraction of detections that are true positives|, weighted per bin."""
    if not len(m.scores):
        return {"ECE": float("nan"), "bins": []}
    edges = np.linspace(0, 1, n_bins + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (m.scores >= lo) & (m.scores < hi if hi < 1 else m.scores <= hi)
        if sel.any():
            conf, acc = m.scores[sel].mean(), m.tp[sel].mean()
            ece += sel.mean() * abs(conf - acc)
            bins.append({"lo": lo, "hi": hi, "count": int(sel.sum()), "confidence": float(conf), "accuracy": float(acc)})
    return {"ECE": float(ece), "bins": bins}


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #
def bootstrap_ci(metric_fn: Callable[[list], float], image_ids: list, n: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CI by resampling images with replacement. ``metric_fn(ids) -> float``."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(image_ids, object)
    vals = np.array([metric_fn(list(rng.choice(ids, len(ids), replace=True))) for _ in range(n)])
    vals = vals[~np.isnan(vals)]
    return {"estimate": float(metric_fn(list(ids))), "ci_low": float(np.percentile(vals, 100 * alpha / 2)),
            "ci_high": float(np.percentile(vals, 100 * (1 - alpha / 2))), "n_boot": int(len(vals))}


def _resample(preds: Preds, gts: GTs, ids: list) -> tuple[dict, dict, list]:
    """Rename duplicated image ids so resampled copies are matched independently."""
    P, G, out = {}, {}, []
    for k, iid in enumerate(ids):
        key = f"{iid}#{k}"
        G[key] = gts.get(iid, np.zeros((0, 4)))
        if iid in preds:
            P[key] = preds[iid]
        out.append(key)
    return P, G, out


def bootstrap_detection(preds: Preds, gts: GTs, conf: float, image_ids=None, n: int = 1000, seed: int = 0) -> dict:
    image_ids = list(gts) if image_ids is None else list(image_ids)

    def ap_at(t):
        def fn(ids):
            P, G, k = _resample(preds, gts, ids)
            return average_precision(match(P, G, t, k))
        return fn

    def f1(ids):
        P, G, k = _resample(preds, gts, ids)
        return prf_at(match(P, G, 0.5, k), conf)["F1"]

    def ap5095(ids):
        P, G, k = _resample(preds, gts, ids)
        return float(np.nanmean([average_precision(match(P, G, t, k)) for t in IOU_THRESHOLDS]))

    return {"AP50": bootstrap_ci(ap_at(0.5), image_ids, n, seed),
            "AP75": bootstrap_ci(ap_at(0.75), image_ids, n, seed),
            "AP50_95": bootstrap_ci(ap5095, image_ids, max(n // 5, 100), seed),
            f"F1@{conf:.3f}": bootstrap_ci(f1, image_ids, n, seed)}


# --------------------------------------------------------------------------- #
# COCO (pycocotools) and breakdowns
# --------------------------------------------------------------------------- #
def coco_metrics(preds: Preds, gts: GTs, sizes: Mapping[str, tuple[int, int]], image_ids=None) -> dict:
    """Official COCO metrics via pycocotools. ``sizes[image_id] = (width, height)``."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io

    image_ids = list(gts) if image_ids is None else list(image_ids)
    idx = {iid: k + 1 for k, iid in enumerate(image_ids)}
    images = [{"id": idx[i], "width": int(sizes[i][0]), "height": int(sizes[i][1])} for i in image_ids]
    anns, dets, aid = [], [], 1
    for iid in image_ids:
        for b in np.asarray(gts.get(iid, np.zeros((0, 4))), float).reshape(-1, 4):
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append({"id": aid, "image_id": idx[iid], "category_id": 1, "bbox": [b[0], b[1], w, h],
                         "area": w * h, "iscrowd": 0}); aid += 1
        if iid in preds:
            for b, s in zip(np.asarray(preds[iid][0], float).reshape(-1, 4), np.asarray(preds[iid][1]).reshape(-1)):
                dets.append({"image_id": idx[iid], "category_id": 1,
                             "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "fibroid"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets) if dets else COCO()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
    names = ["AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
             "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    return {n: float(v) for n, v in zip(names, ev.stats)}


def breakdown(preds: Preds, gts: GTs, groups: Mapping[str, str], conf: float) -> list[dict]:
    """AP50 / recall / precision per image group (e.g. size bucket or resolution)."""
    out = []
    for g in sorted(set(groups.values()), key=str):
        ids = [i for i, v in groups.items() if v == g and i in gts]
        m = match(preds, gts, 0.5, ids)
        out.append({"group": g, "images": len(ids), "gt_boxes": m.n_gt,
                    "AP50": average_precision(m), **{k: v for k, v in prf_at(m, conf).items()
                                                      if k in ("precision", "recall", "F1", "FP_per_image")}})
    return out


# --------------------------------------------------------------------------- #
# One-call report
# --------------------------------------------------------------------------- #
def full_report(preds: Preds, gts: GTs, sizes: Mapping[str, tuple[int, int]], conf: float | None = None,
                groups: Mapping[str, Mapping[str, str]] | None = None, n_boot: int = 1000,
                use_coco: bool = True) -> dict:
    """Every metric above. If ``conf`` is None, the best-F1 threshold on this set is used
    (choose it on the validation set and pass it in for the test set)."""
    m50 = match(preds, gts, 0.5)
    op = prf_at(m50, conf) if conf is not None else best_f1_threshold(m50)
    conf = op["conf"]
    report = {
        "n_images": m50.n_images, "n_gt": m50.n_gt, "n_detections": int(len(m50.scores)),
        **{k: v for k, v in ap_summary(preds, gts).items()},
        "operating_point": op,
        "best_f1": best_f1_threshold(m50),
        "froc": froc(m50),
        "image_level": image_level(preds, gts, conf),
        "localisation": localisation(preds, gts, conf),
        "calibration": calibration(m50),
        "bootstrap_95ci": bootstrap_detection(preds, gts, conf, n=n_boot) if n_boot else None,
        "breakdowns": {name: breakdown(preds, gts, g, conf) for name, g in (groups or {}).items()},
    }
    if use_coco:
        try:
            report["coco"] = coco_metrics(preds, gts, sizes)
        except ImportError:
            report["coco"] = "pycocotools not installed"
    return report
