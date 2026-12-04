"""Tables and plots for a detection.metrics report."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from detection import metrics as M


def headline_table(reports: dict[str, dict]) -> pd.DataFrame:
    """One row per evaluated set (e.g. {'val': report, 'test': report})."""
    rows = {}
    for name, r in reports.items():
        op, il, loc, ci = r["operating_point"], r["image_level"], r["localisation"], r.get("bootstrap_95ci") or {}
        coco = r.get("coco") if isinstance(r.get("coco"), dict) else {}
        fmt_ci = lambda k: (f"{ci[k]['estimate']:.3f} [{ci[k]['ci_low']:.3f}, {ci[k]['ci_high']:.3f}]"
                            if k in ci else "")
        rows[name] = {
            "images": r["n_images"], "GT boxes": r["n_gt"],
            "AP50": r["AP50"], "AP75": r["AP75"], "AP50-95": r["AP50_95"],
            "AP50 (95% CI)": fmt_ci("AP50"), "AP50-95 (95% CI)": fmt_ci("AP50_95"),
            "AP small": coco.get("AP_small"), "AP medium": coco.get("AP_medium"), "AP large": coco.get("AP_large"),
            "AR@1": coco.get("AR1"), "AR@10": coco.get("AR10"), "AR@100": coco.get("AR100"),
            "conf threshold": op["conf"], "precision": op["precision"], "recall (sensitivity)": op["recall"],
            "F1": op["F1"], "FP / image": op["FP_per_image"], "TP": op["TP"], "FP": op["FP"], "FN": op["FN"],
            "FROC CPM": r["froc"]["CPM"], **{f"FROC {k}": v for k, v in r["froc"].items() if k.startswith("sens@")},
            "image AUROC": il["AUROC"], "image sensitivity": il["sensitivity"],
            "image specificity": il["specificity"], "negatives (bg images)": il["negatives"],
            "TP mean IoU": loc["iou_mean"], "TP IoU>=0.75": loc["iou_ge_0.75"],
            "centre error (/GT diag)": loc["centre_error_rel_mean"], "ECE": r["calibration"]["ECE"],
        }
    return pd.DataFrame(rows)


def plot_training_curves(results_csv: str | Path):
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    groups = {
        "Box loss": [c for c in df.columns if "box_loss" in c],
        "Class loss": [c for c in df.columns if "cls_loss" in c],
        "DFL / other loss": [c for c in df.columns if "loss" in c and "box" not in c and "cls" not in c],
        "Precision / recall": [c for c in df.columns if c in ("metrics/precision(B)", "metrics/recall(B)")],
        "mAP": [c for c in df.columns if c.startswith("metrics/mAP")],
        "Learning rate": [c for c in df.columns if c.startswith("lr/")][:1],
    }
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    for ax, (title, cols) in zip(axes.ravel(), groups.items()):
        for c in cols:
            ax.plot(df["epoch"], df[c], label=c.replace("metrics/", ""))
        ax.set_title(title); ax.set_xlabel("epoch")
        if cols:
            ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def plot_curves(preds, gts, conf: float, title: str = ""):
    """PR curve, F1 vs confidence, FROC, IoU histogram, reliability diagram, AP vs IoU threshold."""
    m = M.match(preds, gts, 0.5)
    p, r, s = M.pr_curve(m)
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    fr = M.froc(m)
    loc = M.localisation(preds, gts, conf)
    cal = M.calibration(m)
    aps = M.ap_summary(preds, gts)["AP_per_iou"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    ax = axes[0, 0]; ax.plot(r, p); ax.set(xlabel="recall", ylabel="precision", title="PR curve @ IoU 0.5",
                                          xlim=(0, 1.01), ylim=(0, 1.01))
    ax = axes[0, 1]; ax.plot(s, f1); ax.axvline(conf, color="r", ls="--", label=f"chosen conf {conf:.3f}")
    ax.set(xlabel="confidence", ylabel="F1", title="F1 vs confidence"); ax.legend()
    ax = axes[0, 2]; ax.semilogx(np.maximum(fr["curve"]["fp_per_image"], 1e-3), fr["curve"]["sensitivity"])
    for rate in M.FROC_FP_RATES:
        ax.axvline(rate, color="grey", lw=0.5)
    ax.set(xlabel="false positives per image", ylabel="sensitivity", title=f"FROC (CPM {fr['CPM']:.3f})",
           xlim=(0.1, 10), ylim=(0, 1.01))
    ax = axes[1, 0]; ax.hist(loc["ious"], bins=20, range=(0, 1))
    ax.set(xlabel="IoU of best detection with each GT", ylabel="GT boxes", title="Localisation quality")
    ax = axes[1, 1]
    if cal["bins"]:
        b = pd.DataFrame(cal["bins"]); ax.bar((b.lo + b.hi) / 2, b.accuracy, width=0.09, alpha=0.7, label="TP rate")
    ax.plot([0, 1], [0, 1], "k--", label="perfect"); ax.legend()
    ax.set(xlabel="confidence", ylabel="fraction true positives", title=f"Calibration (ECE {cal['ECE']:.3f})")
    ax = axes[1, 2]; ax.plot([float(k) for k in aps], list(aps.values()), "o-")
    ax.set(xlabel="IoU threshold", ylabel="AP", title="AP vs IoU threshold", ylim=(0, 1.01))
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    return fig


def error_cases(preds, gts, conf: float, iou_thr: float = 0.5) -> pd.DataFrame:
    """Per-image outcome at the operating point: misses, false positives, worst IoU."""
    rows = []
    for iid, g in gts.items():
        p, s = preds.get(iid, (np.zeros((0, 4)), np.zeros(0)))
        p = np.asarray(p).reshape(-1, 4)[np.asarray(s) >= conf]
        I = M.iou_matrix(g, p)
        best = I.max(axis=1) if I.size else np.zeros(len(g))
        rows.append({"image_id": iid, "gt_boxes": len(g), "detections": len(p),
                     "missed": int((best < iou_thr).sum()) if len(g) else 0,
                     "false_pos": int((I.max(axis=0) < iou_thr).sum()) if I.size else len(p),
                     "best_iou": float(best.min()) if len(g) else np.nan})
    return pd.DataFrame(rows)


def show_cases(image_paths: dict, preds, gts, ids: list[str], conf: float, ncols: int = 4, title: str = ""):
    """Green = ground truth, red = detections above ``conf`` with scores."""
    n = len(ids)
    if n == 0:
        print(f"{title}: none"); return None
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, iid in zip(np.atleast_1d(axes).ravel(), ids):
        img = cv2.cvtColor(cv2.imread(str(image_paths[iid])), cv2.COLOR_BGR2RGB)
        for b in gts[iid]:
            cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 220, 0), 3)
        p, s = preds.get(iid, (np.zeros((0, 4)), np.zeros(0)))
        for b, sc in zip(np.asarray(p).reshape(-1, 4), s):
            if sc >= conf:
                cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (255, 40, 40), 3)
                cv2.putText(img, f"{sc:.2f}", (int(b[0]), max(int(b[1]) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (255, 40, 40), 2)
        ax.imshow(img); ax.set_title(iid[-20:], fontsize=9)
    fig.suptitle(title); plt.tight_layout()
    return fig
