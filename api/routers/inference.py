"""Detection, segmentation, the full MAL pipeline, model comparison and evaluation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile

from api.config import Settings
from api.core.image_io import encode_png, png_base64
from api.inference.registry import ModelUnavailableError
from api.routers import deps
from api.schemas import (CompareEntry, CompareResponse, DetectionOut, DetectResponse, EvaluateResponse,
                         LabelResponse, Metrics, SegmenterId)
from api.services.pipeline import MALPipeline, NoDetectionError

router = APIRouter(tags=["inference"])

ModelQ = Query(None, description="Segmenter to use. Empty = service default (see GET /models).")
BoxQ = Query(None, description="Prompt box 'x1,y1,x2,y2' in pixels. Empty = use the top YOLO detection.",
             examples=["120,80,340,260"])
MaskQ = Query(False, description="Include each mask as a base64 PNG in the JSON.")
OverlayQ = Query(False, description="Include an explanatory overlay image (base64 PNG) in the JSON.")
ConfQ = Query(None, ge=0.0, le=1.0, description="YOLO confidence threshold (default: the detector's validation-chosen threshold).")
MaxDetQ = Query(None, ge=1, le=50, description="Maximum detections (default from settings).")


def _model_id(model: SegmenterId | None) -> str | None:
    return model.value if model else None


def _unavailable(exc: ModelUnavailableError) -> HTTPException:
    return HTTPException(409, {"model": exc.model_id, "status": exc.status.value, "detail": exc.detail})


@router.post("/detect", response_model=DetectResponse, summary="YOLOv8 fibroid detection only")
async def detect(image: UploadFile = File(..., description="Ultrasound image (PNG/JPG)"),
                 confidence: float | None = ConfQ, max_detections: int | None = MaxDetQ,
                 pipe: MALPipeline = Depends(deps.get_pipeline),
                 settings: Settings = Depends(deps.get_settings_dep)):
    img = await deps.read_upload(image, settings)
    dets, timings = pipe.detect(img, confidence, max_detections)
    return DetectResponse(image_size=deps.image_size(img), detector=pipe.detector.name,
                          detections=[DetectionOut(**d.__dict__) for d in dets], timings_ms=timings)


@router.post("/segment", response_model=LabelResponse,
             summary="Segment inside a box you provide (no detection)")
async def segment(image: UploadFile = File(...),
                  box: str = Query(..., description="Prompt box 'x1,y1,x2,y2' in pixels",
                                   examples=["120,80,340,260"]),
                  model: SegmenterId | None = ModelQ, include_mask: bool = MaskQ,
                  include_overlay: bool = OverlayQ,
                  pipe: MALPipeline = Depends(deps.get_pipeline),
                  settings: Settings = Depends(deps.get_settings_dep)):
    img = await deps.read_upload(image, settings)
    try:
        res = pipe.segment(img, [deps.parse_box_param(box)], _model_id(model))
    except ModelUnavailableError as exc:
        raise _unavailable(exc)
    return LabelResponse(
        image_size=deps.image_size(img), model=res.model, detector=None,
        instances=[deps.instance_out(i, include_mask) for i in res.instances],
        summary=deps.summary(res.instances), timings_ms=res.timings_ms,
        overlay_png_base64=png_base64(deps.overlay(img, res.instances)) if include_overlay else None)


@router.post("/label", response_model=LabelResponse,
             summary="Full MAL pipeline: YOLO boxes → SAM masks → explanations")
async def label(image: UploadFile = File(...), model: SegmenterId | None = ModelQ,
                confidence: float | None = ConfQ, max_detections: int | None = MaxDetQ,
                include_mask: bool = MaskQ, include_overlay: bool = OverlayQ,
                pipe: MALPipeline = Depends(deps.get_pipeline),
                settings: Settings = Depends(deps.get_settings_dep)):
    img = await deps.read_upload(image, settings)
    try:
        res = pipe.label(img, _model_id(model), confidence, max_detections)
    except ModelUnavailableError as exc:
        raise _unavailable(exc)
    return LabelResponse(
        image_size=deps.image_size(img), model=res.model, detector=pipe.detector.name,
        instances=[deps.instance_out(i, include_mask) for i in res.instances],
        summary=deps.summary(res.instances), timings_ms=res.timings_ms,
        overlay_png_base64=png_base64(deps.overlay(img, res.instances)) if include_overlay else None)


@router.post("/label/overlay", summary="Full pipeline, returned as an annotated PNG image",
             response_class=Response,
             responses={200: {"content": {"image/png": {}},
                              "description": "Blue = box, fill = quality colour, yellow = uncertain pixels"}})
async def label_overlay(image: UploadFile = File(...), model: SegmenterId | None = ModelQ,
                        confidence: float | None = ConfQ, max_detections: int | None = MaxDetQ,
                        pipe: MALPipeline = Depends(deps.get_pipeline),
                        settings: Settings = Depends(deps.get_settings_dep)):
    img = await deps.read_upload(image, settings)
    try:
        res = pipe.label(img, _model_id(model), confidence, max_detections)
    except ModelUnavailableError as exc:
        raise _unavailable(exc)
    s = deps.summary(res.instances)
    headers = {"X-Model": res.model, "X-Instances": str(s.n_instances),
               "X-Quality": ",".join(i.explanation.quality for i in res.instances),
               "X-Total-Ms": str(res.timings_ms.get("total"))}
    return Response(encode_png(deps.overlay(img, res.instances)), media_type="image/png", headers=headers)


@router.post("/compare", response_model=CompareResponse,
             summary="Run several segmenters on the same box and compare them")
async def compare(image: UploadFile = File(...), box: str | None = BoxQ,
                  models: list[SegmenterId] | None = Query(
                      None, description="Models to compare. Empty = every model whose checkpoint is present."),
                  include_mask: bool = MaskQ,
                  pipe: MALPipeline = Depends(deps.get_pipeline),
                  settings: Settings = Depends(deps.get_settings_dep)):
    img = await deps.read_upload(image, settings)
    ids = [m.value for m in models] if models else [
        m for m in pipe.registry.ids if pipe.registry.status(m).value in ("loaded", "available")]
    try:
        out = pipe.compare(img, deps.parse_box_param(box), ids)
    except NoDetectionError as exc:
        raise HTTPException(422, str(exc))
    entries = [CompareEntry(model=e["model"], status=e["status"], benchmark_iou=e["benchmark_iou"],
                            error=e.get("error"), timings_ms=e.get("timings_ms", {}),
                            instance=deps.instance_out(e["instance"], include_mask) if "instance" in e else None)
               for e in out["entries"]]
    return CompareResponse(image_size=deps.image_size(img), box=out["box"], box_source=out["box_source"],
                           results=entries, best_by_combined_confidence=out["best"],
                           agreement_iou=out["agreement"])


@router.post("/evaluate", response_model=EvaluateResponse,
             summary="Score a segmentation against a ground-truth mask (IoU, Dice, Hausdorff)")
async def evaluate(image: UploadFile = File(...),
                   gt_mask: UploadFile = File(..., description="Binary ground-truth mask PNG, same size"),
                   box: str | None = BoxQ, model: SegmenterId | None = ModelQ,
                   include_overlay: bool = OverlayQ,
                   pipe: MALPipeline = Depends(deps.get_pipeline),
                   settings: Settings = Depends(deps.get_settings_dep)):
    img = await deps.read_upload(image, settings)
    gt = await deps.read_upload(gt_mask, settings, kind="mask")
    try:
        out = pipe.evaluate(img, gt, _model_id(model), deps.parse_box_param(box))
    except ModelUnavailableError as exc:
        raise _unavailable(exc)
    except (NoDetectionError, ValueError) as exc:
        raise HTTPException(422, str(exc))
    inst = out["instance"]
    return EvaluateResponse(
        image_size=deps.image_size(img), model=out["model"], metrics=Metrics(**out["metrics"]),
        instance=deps.instance_out(inst, include_mask=False), timings_ms=out["timings_ms"],
        overlay_png_base64=png_base64(deps.overlay(img, [inst], gt_mask=gt)) if include_overlay else None)
