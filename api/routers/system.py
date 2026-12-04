"""Health and model catalogue endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from api import __version__
from api.inference.registry import ModelStatus, ModelUnavailableError
from api.routers.deps import get_pipeline
from api.schemas import DetectorOut, HealthResponse, ModelOut, ModelsResponse, SegmenterId
from api.services.pipeline import MALPipeline

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Service status")
def health(request: Request, pipe: MALPipeline = Depends(get_pipeline)):
    reg, default = pipe.registry, pipe.settings.default_segmenter
    default_status = reg.status(default).value
    loaded = [m for m in reg.ids if reg.status(m) is ModelStatus.LOADED]
    ok = (pipe.detector.available and not getattr(pipe.detector, "using_fallback", False)
          and default_status in ("loaded", "available"))
    return HealthResponse(status="ok" if ok else "degraded", version=__version__,
                          device=str(reg.device), detector_loaded=pipe.detector.is_loaded,
                          detector=pipe.detector.name,
                          detector_using_fallback=getattr(pipe.detector, "using_fallback", False),
                          loaded_segmenters=loaded, default_segmenter=default,
                          default_segmenter_status=default_status)


@router.get("/models", response_model=ModelsResponse,
            summary="All segmenters, their availability and benchmark IoU")
def list_models(pipe: MALPipeline = Depends(get_pipeline)):
    det = pipe.detector
    return ModelsResponse(
        default_segmenter=pipe.settings.default_segmenter,
        device=str(pipe.registry.device),
        detector=DetectorOut(name=det.name, source=det.source,
                             status="loaded" if det.is_loaded else ("available" if det.available else "unavailable"),
                             imgsz=det.imgsz, default_confidence=det.default_confidence, classes=det.class_names,
                             load_seconds=det.load_seconds, metadata=det.metadata, error=det.error,
                             using_fallback=det.using_fallback, fallback_reason=det.fallback_reason),
        segmenters=[ModelOut(**pipe.registry.describe(m)) for m in pipe.registry.ids],
    )


@router.post("/models/{model}/load", response_model=ModelOut, summary="Load a segmenter into memory")
def load_model(model: SegmenterId, pipe: MALPipeline = Depends(get_pipeline)):
    try:
        pipe.registry.get(model.value)
    except ModelUnavailableError as exc:
        raise HTTPException(409, {"model": exc.model_id, "status": exc.status.value, "detail": exc.detail})
    return ModelOut(**pipe.registry.describe(model.value))


@router.post("/models/{model}/unload", response_model=ModelOut, summary="Free a segmenter's memory")
def unload_model(model: SegmenterId, pipe: MALPipeline = Depends(get_pipeline)):
    pipe.registry.unload(model.value)
    return ModelOut(**pipe.registry.describe(model.value))
