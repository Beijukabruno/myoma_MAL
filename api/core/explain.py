"""Explainability for each detection + segmentation.

Every mask gets interpretable signals so a reviewer can see *why* it should be trusted
or checked:

- detection_confidence  YOLO's confidence that the box contains a fibroid
- predicted_iou         the segmenter's own estimate of mask quality (SAM IoU head)
- score_margin          gap between the best and second-best candidate mask
                        (small = the model was torn between alternatives)
- stability_score       IoU of the mask thresholded at logit +1 vs -1
                        (low = the boundary moves a lot with the threshold)
- uncertain_fraction    share of the mask whose probability is between 0.25 and 0.75
- box_agreement         IoU between the prompt box and the mask's tight bounding box
- box_fill_ratio        mask area / box area
- n_components          significant disconnected mask pieces (a fibroid should be one);
                        specks < 1 % of the mask are counted in small_fragments instead
- combined_confidence   detection_confidence x predicted_iou x stability_score

These roll up into a quality level (high / review / low) plus plain-language flags.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from api.config import QualityThresholds
from api.inference.base import MaskCandidates

STABILITY_OFFSET = 1.0
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.25, 0.75


@dataclass
class CandidateInfo:
    index: int
    predicted_iou: float
    area_px: int
    selected: bool


@dataclass
class Explanation:
    detection_confidence: float | None
    predicted_iou: float
    score_margin: float
    stability_score: float
    uncertain_fraction: float
    box_agreement: float
    box_fill_ratio: float
    n_components: int
    small_fragments: int
    mask_area_px: int
    mask_bbox: list[int] | None
    combined_confidence: float
    quality: str
    flags: list[str] = field(default_factory=list)
    candidates: list[CandidateInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Individual signals
# --------------------------------------------------------------------------- #
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def stability_score(logits: np.ndarray, offset: float = STABILITY_OFFSET) -> float:
    high = (logits > offset).sum()
    low = (logits > -offset).sum()
    return float(high / low) if low else 0.0


def uncertainty_map(logits: np.ndarray) -> np.ndarray:
    p = sigmoid(logits)
    return (p > UNCERTAIN_LOW) & (p < UNCERTAIN_HIGH)


def uncertain_fraction(logits: np.ndarray) -> float:
    area = (logits > 0).sum()
    return float(uncertainty_map(logits).sum() / area) if area else 1.0


def mask_bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def box_iou(a, b) -> float:
    xa, ya, xb, yb = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


MIN_COMPONENT_FRACTION, MIN_COMPONENT_PX = 0.01, 20


def component_counts(mask: np.ndarray) -> tuple[int, int]:
    """(significant pieces, tiny specks). A piece is significant if it covers at least
    1 % of the mask and at least 20 px; specks are reported but not penalised."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return 0, 0
    cutoff = max(MIN_COMPONENT_PX, MIN_COMPONENT_FRACTION * areas.sum())
    big = int((areas >= cutoff).sum())
    return big, int(len(areas) - big)


# --------------------------------------------------------------------------- #
# Roll-up
# --------------------------------------------------------------------------- #
def quality_verdict(e: Explanation, t: QualityThresholds) -> tuple[str, list[str]]:
    flags = []
    if e.mask_area_px == 0:
        return "low", ["Empty mask: the model found nothing inside the box."]
    if e.detection_confidence is not None and e.detection_confidence < t.min_detection_confidence:
        flags.append(f"Low detection confidence ({e.detection_confidence:.2f} < {t.min_detection_confidence}).")
    if e.predicted_iou < t.min_predicted_iou:
        flags.append(f"Segmenter's predicted IoU is low ({e.predicted_iou:.2f} < {t.min_predicted_iou}).")
    if e.stability_score < t.min_stability:
        flags.append(f"Unstable boundary (stability {e.stability_score:.2f} < {t.min_stability}).")
    if e.uncertain_fraction > t.max_uncertain_fraction:
        flags.append(f"{e.uncertain_fraction:.0%} of the mask is uncertain (> {t.max_uncertain_fraction:.0%}).")
    if e.box_agreement < t.min_box_agreement:
        flags.append(f"Mask does not fill the box well (box agreement {e.box_agreement:.2f} < {t.min_box_agreement}).")
    if e.n_components > t.max_components:
        flags.append(f"Mask is split into {e.n_components} pieces.")
    if e.score_margin < 0.02 and len(e.candidates) > 1:
        flags.append("Model was undecided between candidate masks (score margin < 0.02).")

    if e.predicted_iou < 0.5 or len(flags) >= 3:
        return "low", flags
    return ("review" if flags else "high"), flags


def explain(cands: MaskCandidates, box: list[float], thresholds: QualityThresholds,
            detection_confidence: float | None = None) -> Explanation:
    idx = cands.best_index
    mask, logits = cands.masks[idx], cands.logits[idx]
    order = np.sort(cands.scores)[::-1]
    area = int(mask.sum())
    box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    bbox = mask_bbox(mask)
    pred_iou = float(cands.scores[idx])
    stab = stability_score(logits)
    n_parts, n_specks = component_counts(mask)

    e = Explanation(
        detection_confidence=detection_confidence,
        predicted_iou=round(pred_iou, 4),
        score_margin=round(float(order[0] - order[1]) if len(order) > 1 else 1.0, 4),
        stability_score=round(stab, 4),
        uncertain_fraction=round(uncertain_fraction(logits), 4),
        box_agreement=round(box_iou(bbox, box), 4) if bbox else 0.0,
        box_fill_ratio=round(area / box_area, 4),
        n_components=n_parts,
        small_fragments=n_specks,
        mask_area_px=area,
        mask_bbox=bbox,
        combined_confidence=round((detection_confidence if detection_confidence is not None else 1.0)
                                  * max(pred_iou, 0.0) * stab, 4),
        quality="",
        candidates=[CandidateInfo(index=i, predicted_iou=round(float(s), 4),
                                  area_px=int(cands.masks[i].sum()), selected=(i == idx))
                    for i, s in enumerate(cands.scores)],
    )
    e.quality, e.flags = quality_verdict(e, thresholds)
    return e
