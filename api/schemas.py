"""Pydantic request/response models (these drive the Swagger docs at /docs)."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from api.inference.registry import CATALOGUE

# Dropdown of every segmenter in the catalogue for Swagger.
SegmenterId = Enum("SegmenterId", {s.id.replace(".", "_"): s.id for s in CATALOGUE}, type=str)


class ImageSize(BaseModel):
    width: int
    height: int


class DetectionOut(BaseModel):
    box: list[float] = Field(description="x1, y1, x2, y2 in pixels")
    confidence: float
    class_id: int
    class_name: str


class CandidateOut(BaseModel):
    index: int
    predicted_iou: float
    area_px: int
    selected: bool


class ExplanationOut(BaseModel):
    detection_confidence: float | None = Field(description="YOLO confidence (null for user-drawn boxes)")
    predicted_iou: float = Field(description="Segmenter's own estimate of mask IoU")
    score_margin: float = Field(description="Best minus second-best candidate score; small = ambiguous")
    stability_score: float = Field(description="Mask IoU at logit +1 vs -1; low = unstable boundary")
    uncertain_fraction: float = Field(description="Share of mask pixels with probability 0.25–0.75")
    box_agreement: float = Field(description="IoU of prompt box and the mask's bounding box")
    box_fill_ratio: float = Field(description="Mask area / box area")
    n_components: int = Field(description="Significant disconnected mask pieces (≥1 % of mask, ≥20 px)")
    small_fragments: int = Field(description="Tiny specks ignored by the quality check")
    mask_area_px: int
    mask_bbox: list[int] | None
    combined_confidence: float = Field(description="detection_confidence × predicted_iou × stability_score")
    quality: Literal["high", "review", "low"]
    flags: list[str] = Field(description="Plain-language reasons behind the quality level")
    candidates: list[CandidateOut]


class InstanceOut(BaseModel):
    id: int
    box: list[float]
    box_source: Literal["detector", "user"]
    model: str
    explanation: ExplanationOut
    polygons: list[list[list[int]]] = Field(description="Mask outline(s) as [[x, y], ...] lists")
    mask_png_base64: str | None = Field(None, description="Binary mask PNG (base64), if requested")


class Summary(BaseModel):
    n_instances: int
    quality_counts: dict[str, int]
    needs_review: bool


class LabelResponse(BaseModel):
    image_size: ImageSize
    model: str
    detector: str | None
    instances: list[InstanceOut]
    summary: Summary
    timings_ms: dict[str, float]
    overlay_png_base64: str | None = None


class DetectResponse(BaseModel):
    image_size: ImageSize
    detector: str
    detections: list[DetectionOut]
    timings_ms: dict[str, float]


class CompareEntry(BaseModel):
    model: str
    status: str
    benchmark_iou: float | None
    instance: InstanceOut | None = None
    error: str | None = None
    timings_ms: dict[str, float] = {}


class CompareResponse(BaseModel):
    image_size: ImageSize
    box: list[float]
    box_source: Literal["detector", "user"]
    results: list[CompareEntry]
    best_by_combined_confidence: str | None
    agreement_iou: dict[str, float] = Field(
        description="Pairwise mask IoU between models (high = models agree)")


class Metrics(BaseModel):
    iou: float
    dice: float
    hausdorff_px: float | None
    prompt_box_iou_vs_gt: float = Field(description="IoU of the prompt box with the GT mask's box")


class EvaluateResponse(BaseModel):
    image_size: ImageSize
    model: str
    metrics: Metrics
    instance: InstanceOut
    timings_ms: dict[str, float]
    overlay_png_base64: str | None = None


class ModelOut(BaseModel):
    id: str
    display_name: str
    family: str
    status: str
    checkpoint: str
    benchmark_iou: float | None
    supported: bool
    source: str
    notes: str
    load_seconds: float | None
    error: str | None


class DetectorOut(BaseModel):
    name: str
    source: str = Field(description="Local path or hf://<repo>/<file>")
    status: str
    imgsz: int
    default_confidence: float = Field(description="Validation-chosen threshold from deploy.json (or override)")
    classes: dict[int, str]
    load_seconds: float | None
    metadata: dict = Field(description="deploy.json of the trained run (test AP50, recall, ...)")
    error: str | None = None
    using_fallback: bool = Field(False, description="True if the configured detector failed and the fallback is serving")
    fallback_reason: str | None = None


class ModelsResponse(BaseModel):
    default_segmenter: str
    device: str
    detector: DetectorOut
    segmenters: list[ModelOut]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    device: str
    detector_loaded: bool
    detector: str = Field("", description="Name of the detector run serving requests")
    detector_using_fallback: bool = False
    loaded_segmenters: list[str]
    default_segmenter: str
    default_segmenter_status: str
