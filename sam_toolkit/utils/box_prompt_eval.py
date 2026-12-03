"""Box-prompted segmentation evaluation shared by every SAM variant.

Replaces the per-model evaluation loop that was copy-pasted in the
03_sam_benchmark notebooks. Each model is plugged in through a single
`predictor` object, so the same image, box and metrics are used for all of them.

Typical use (from the repo root, with `sam_toolkit` on sys.path):

    from utils.box_prompt_eval import (
        load_box_eval_csv, evaluate_box_prompts, summarise)

    df = load_box_eval_csv("data/yolo_box_evals/lydia_local_eval.csv", model="yolov8")
    results = evaluate_box_prompts(mask_predictor, df, image_dir, mask_dir, model_name="sam_vit_b")
    print(summarise(results))
    results.to_csv("results/sam_predictions/yolov8_sam_vit_b_preds.csv", index=False)

Output columns are the same for every model:
    image_id, model, bbx_iou, iou, dice, hausdorff
"""

from __future__ import annotations

import os
from ast import literal_eval
from contextlib import nullcontext
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import directed_hausdorff

LOW_QUALITY_IOU = 0.5


# --------------------------------------------------------------------------- #
# Box helpers
# --------------------------------------------------------------------------- #
def xywh_to_xyxy(box):
    """[x, y, w, h] -> [x1, y1, x2, y2] (as produced by the YOLO JSON exports)."""
    x, y, w, h = box
    return [round(x, 3), round(y, 3), round(x + w, 3), round(y + h, 3)]


def box_iou(box_a, box_b) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    xa, ya = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    xb, yb = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_box_eval_csv(path: str, model: Optional[str] = "yolov8",
                      pred_format: str = "xywh") -> pd.DataFrame:
    """Load a data/yolo_box_evals/*.csv file and add a `bx_iou` column.

    `pred_bbox` is stored as xywh in those files and `gt` as xyxy.
    """
    df = pd.read_csv(path)
    df["pred_bbox"] = df["pred_bbox"].apply(literal_eval)
    df["gt"] = df["gt"].apply(literal_eval)
    if model is not None:
        df = df[df["model"] == model].copy()
    if pred_format == "xywh":
        df["pred_bbox"] = df["pred_bbox"].apply(xywh_to_xyxy)
    df["bx_iou"] = df.apply(lambda r: box_iou(r["pred_bbox"], r["gt"]), axis=1)
    return df


# --------------------------------------------------------------------------- #
# Mask metrics (binary masks, any non-zero pixel = foreground)
# --------------------------------------------------------------------------- #
def _binary(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = _binary(pred), _binary(gt)
    union = np.logical_or(p, g).sum()
    return float(np.logical_and(p, g).sum() / union) if union else 1.0


def mask_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = _binary(pred), _binary(gt)
    total = p.sum() + g.sum()
    return float(2 * np.logical_and(p, g).sum() / total) if total else 1.0


def mask_hausdorff(pred: np.ndarray, gt: np.ndarray) -> float:
    """Symmetric Hausdorff distance in pixels (inf if either mask is empty)."""
    p_pts = np.column_stack(np.where(_binary(pred)))
    g_pts = np.column_stack(np.where(_binary(gt)))
    if len(p_pts) == 0 or len(g_pts) == 0:
        return np.inf
    return max(directed_hausdorff(p_pts, g_pts)[0], directed_hausdorff(g_pts, p_pts)[0])


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def load_image_rgb(image_dir: str, image_id: str) -> np.ndarray:
    """Load `<image_id>.png`, falling back to `.jpg`."""
    for ext in (".png", ".jpg", ".jpeg"):
        path = os.path.join(image_dir, image_id + ext)
        img = cv2.imread(path)
        if img is not None:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raise FileNotFoundError(f"No image for {image_id!r} in {image_dir}")


def load_gt_mask(mask_dir: str, image_id: str) -> np.ndarray:
    mask = cv2.imread(os.path.join(mask_dir, image_id + ".png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"No mask for {image_id!r} in {mask_dir}")
    return (mask > 127).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def predict_best_mask(predictor, image_rgb: np.ndarray, box, use_autocast: bool = False) -> np.ndarray:
    """Run one box prompt and return the highest-scoring mask, resized to the image.

    `predictor` is any object with SAM's `set_image` / `predict(box=...)` API:
    segment_anything.SamPredictor, SAMUS SamPredictor, SAM2ImagePredictor, ...
    Set `use_autocast=True` for SAM2 on CUDA (bfloat16, as in the SAM2 examples).
    """
    if use_autocast:
        import torch
        ctx = torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        ctx = nullcontext(), nullcontext()
    with ctx[0], ctx[1]:
        predictor.set_image(image_rgb)
        masks, scores, _ = predictor.predict(box=np.asarray(box), multimask_output=True)
    mask = _binary(masks[int(np.argmax(scores))])
    h, w = image_rgb.shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def evaluate_box_prompts(predictor, df: pd.DataFrame, image_dir: str, mask_dir: str,
                         model_name: str, box_col: str = "pred_bbox",
                         use_autocast: bool = False,
                         figure_dir: Optional[str] = None) -> pd.DataFrame:
    """Segment every row of `df` with its box prompt and score against the GT mask."""
    rows = []
    for _, r in df.iterrows():
        image = load_image_rgb(image_dir, r["image_id"])
        gt = load_gt_mask(mask_dir, r["image_id"])
        pred = predict_best_mask(predictor, image, r[box_col], use_autocast)
        iou, dice, hd = mask_iou(pred, gt), mask_dice(pred, gt), mask_hausdorff(pred, gt)
        rows.append({"image_id": r["image_id"], "model": model_name,
                     "bbx_iou": r.get("bx_iou", np.nan),
                     "iou": iou, "dice": dice, "hausdorff": hd})
        if figure_dir:
            from .box_prompt_plots import save_comparison_figure
            save_comparison_figure(image, r[box_col], pred, gt,
                                   title=f"{r['image_id']} — {model_name}: IoU {iou:.2f}, HD {hd:.1f}",
                                   path=os.path.join(figure_dir, f"{model_name}_{r['image_id']}.png"))
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.Series:
    """Headline numbers used in results/mal_paper_results.xlsx."""
    return pd.Series({
        "n_images": len(results),
        "mean_bbx_iou": results["bbx_iou"].mean(),
        "mean_iou": results["iou"].mean(),
        "median_iou": results["iou"].median(),
        "mean_dice": results["dice"].mean(),
        "mean_hausdorff": results["hausdorff"].replace(np.inf, np.nan).mean(),
        "low_quality_pct": (results["iou"] < LOW_QUALITY_IOU).mean() * 100,
    })
