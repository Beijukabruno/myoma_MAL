"""The MAL pipeline: detect (YOLO) -> segment (chosen SAM model) -> explain.

This layer knows nothing about HTTP; the routers call it and serialise the results.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from api.config import Settings
from api.core.explain import Explanation, box_iou, explain, mask_bbox
from api.core.image_io import clip_box
from api.core.toolkit import ensure_sam_toolkit_importable
from api.inference.base import MaskCandidates
from api.inference.detector import Detection, YoloDetector
from api.inference.registry import ModelUnavailableError, SegmenterRegistry


class NoDetectionError(RuntimeError):
    """YOLO found nothing and no box was supplied."""


@dataclass
class Instance:
    id: int
    box: list[float]
    box_source: str                 # "detector" | "user"
    model: str
    candidates: MaskCandidates
    explanation: Explanation
    label: str = "UF"

    @property
    def mask(self) -> np.ndarray:
        return self.candidates.best_mask

    @property
    def logits(self) -> np.ndarray:
        return self.candidates.logits[self.candidates.best_index]


@dataclass
class Timer:
    timings_ms: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        yield
        self.timings_ms[name] = round((time.perf_counter() - t0) * 1000, 1)

    def total(self) -> dict[str, float]:
        self.timings_ms["total"] = round(sum(v for k, v in self.timings_ms.items() if k != "total"), 1)
        return self.timings_ms


@dataclass
class LabelResult:
    model: str
    instances: list[Instance]
    timings_ms: dict[str, float]
    detections: list[Detection] = field(default_factory=list)


class MALPipeline:
    def __init__(self, detector: YoloDetector, registry: SegmenterRegistry, settings: Settings):
        self.detector = detector
        self.registry = registry
        self.settings = settings

    def resolve_model(self, model_id: str | None) -> str:
        return model_id or self.settings.default_segmenter

    # ---- stages ----------------------------------------------------------
    def detect(self, image: np.ndarray, confidence: float | None = None,
               max_detections: int | None = None) -> tuple[list[Detection], dict[str, float]]:
        timer = Timer()
        with timer.stage("detect"):
            dets = self.detector.detect(
                image,
                confidence=self.settings.detection_confidence if confidence is None else confidence,
                max_detections=max_detections or self.settings.max_detections,
            )
        return dets, timer.total()

    def segment(self, image: np.ndarray, boxes: list[list[float]], model_id: str | None = None,
                detection_confidences: Iterable[float | None] | None = None,
                box_source: str = "user", timer: Timer | None = None) -> LabelResult:
        model_id = self.resolve_model(model_id)
        timer = timer or Timer()
        h, w = image.shape[:2]
        boxes = [clip_box(b, w, h) for b in boxes]
        confs = list(detection_confidences) if detection_confidences is not None else [None] * len(boxes)

        with timer.stage("load_model"):
            segmenter = self.registry.get(model_id)
        with timer.stage("segment"):
            cands = segmenter.segment_many(image, boxes) if boxes else []
        with timer.stage("explain"):
            instances = [
                Instance(id=i, box=[round(v, 2) for v in box], box_source=box_source, model=model_id,
                         candidates=c, explanation=explain(c, box, self.settings.quality, conf))
                for i, (box, c, conf) in enumerate(zip(boxes, cands, confs))
            ]
        return LabelResult(model=model_id, instances=instances, timings_ms=timer.total())

    # ---- full MAL pipeline ----------------------------------------------
    def label(self, image: np.ndarray, model_id: str | None = None, confidence: float | None = None,
              max_detections: int | None = None) -> LabelResult:
        timer = Timer()
        with timer.stage("detect"):
            dets = self.detector.detect(
                image,
                confidence=self.settings.detection_confidence if confidence is None else confidence,
                max_detections=max_detections or self.settings.max_detections,
            )
        result = self.segment(image, [d.box for d in dets], model_id,
                              [d.confidence for d in dets], box_source="detector", timer=timer)
        for inst, det in zip(result.instances, dets):
            inst.label = det.class_name
        result.detections = dets
        return result

    def _box_or_detect(self, image: np.ndarray, box: list[float] | None,
                       timer: Timer) -> tuple[list[float], str, float | None]:
        if box is not None:
            return box, "user", None
        with timer.stage("detect"):
            dets = self.detector.detect(image, self.settings.detection_confidence, 1)
        if not dets:
            raise NoDetectionError("YOLO found no fibroid; supply a box to segment anyway.")
        return dets[0].box, "detector", dets[0].confidence

    # ---- model comparison -----------------------------------------------
    def compare(self, image: np.ndarray, box: list[float] | None, model_ids: list[str]) -> dict:
        timer = Timer()
        box, source, conf = self._box_or_detect(image, box, timer)
        entries, masks = [], {}
        for mid in model_ids:
            spec = self.registry.spec(mid)
            try:
                res = self.segment(image, [box], mid, [conf], box_source=source)
                inst = res.instances[0]
                masks[mid] = inst.mask
                entries.append({"model": mid, "status": "ok", "benchmark_iou": spec.benchmark_iou,
                                "instance": inst, "timings_ms": res.timings_ms})
            except ModelUnavailableError as exc:
                entries.append({"model": mid, "status": exc.status.value,
                                "benchmark_iou": spec.benchmark_iou, "error": exc.detail})
        agreement = {}
        ids = list(masks)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                agreement[f"{a} vs {b}"] = round(_mask_iou(masks[a], masks[b]), 4)
        ok = [e for e in entries if e["status"] == "ok"]
        best = max(ok, key=lambda e: e["instance"].explanation.combined_confidence)["model"] if ok else None
        return {"box": box, "box_source": source, "entries": entries,
                "best": best, "agreement": agreement, "timings_ms": timer.total()}

    # ---- evaluation against ground truth ---------------------------------
    def evaluate(self, image: np.ndarray, gt_mask: np.ndarray, model_id: str | None = None,
                 box: list[float] | None = None) -> dict:
        ensure_sam_toolkit_importable()
        from utils.box_prompt_eval import mask_dice, mask_hausdorff, mask_iou

        if gt_mask.shape != image.shape[:2]:
            raise ValueError(f"Mask size {gt_mask.shape[::-1]} does not match image size "
                             f"{image.shape[1::-1]}.")
        timer = Timer()
        gt_box = mask_bbox(gt_mask)
        if box is None and gt_box is not None:
            # Match detections to the ground truth (standard detection→GT matching):
            # use the YOLO box that overlaps the GT fibroid most, not simply the most confident.
            with timer.stage("detect"):
                dets = self.detector.detect(image, self.settings.detection_confidence,
                                            self.settings.max_detections)
            if not dets:
                raise NoDetectionError("YOLO found no fibroid; supply a box to evaluate anyway.")
            best = max(dets, key=lambda d: box_iou(d.box, gt_box))
            box, source, conf = best.box, "detector", best.confidence
        else:
            box, source, conf = self._box_or_detect(image, box, timer)
        res = self.segment(image, [box], model_id, [conf], box_source=source, timer=timer)
        inst = res.instances[0]
        hd = mask_hausdorff(inst.mask, gt_mask)
        metrics = {
            "iou": round(mask_iou(inst.mask, gt_mask), 4),
            "dice": round(mask_dice(inst.mask, gt_mask), 4),
            "hausdorff_px": None if not np.isfinite(hd) else round(float(hd), 2),
            "prompt_box_iou_vs_gt": round(box_iou(box, gt_box), 4) if gt_box else 0.0,
        }
        return {"model": res.model, "instance": inst, "metrics": metrics, "timings_ms": res.timings_ms}


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
