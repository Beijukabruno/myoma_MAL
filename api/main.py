"""FastAPI application factory.

Run locally:   uvicorn api.main:app --reload
Docker:        docker compose up --build   (then open http://localhost:8000/docs)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from api import __version__
from api.config import Settings, get_settings
from api.inference.detector import YoloDetector
from api.inference.registry import ModelUnavailableError, SegmenterRegistry
from api.routers import inference, system
from api.services.pipeline import MALPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

DESCRIPTION = """
Model-assisted labelling (MAL) of uterine fibroids in ultrasound.

**Pipeline:** YOLOv8 finds fibroid boxes → a SAM-family model segments each box →
every mask is returned with explainability signals and a quality level
(`high` / `review` / `low`) so clinicians know which pre-labels to check first.

Start with **GET /models** to see which segmenters are ready, then try **POST /label/overlay**
with an ultrasound image to see the result as a picture.
"""


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_pipeline(settings: Settings) -> MALPipeline:
    device = resolve_device(settings.device)
    detector = YoloDetector(settings.detector_weights, settings.weights_dir,
                            device="0" if device.type == "cuda" else "cpu", label=settings.detector_label,
                            imgsz=settings.detector_imgsz, confidence=settings.detection_confidence,
                            fallback=settings.detector_fallback or None)
    registry = SegmenterRegistry(settings.weights_dir, device)
    return MALPipeline(detector, registry, settings)


def preload(pipe: MALPipeline, names: list[str]) -> None:
    for name in names:
        try:
            if name == "detector":
                pipe.detector.load()
            else:
                pipe.registry.get(name)
        except Exception as exc:  # keep serving; status is reported by /health and /models
            log.warning("Preload of %s skipped: %s", name, exc)


def create_app(settings: Settings | None = None, pipeline: MALPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline is None:
            app.state.pipeline = build_pipeline(settings)
            preload(app.state.pipeline, settings.preload_list)
        log.info("Ready on %s; default segmenter %s", app.state.pipeline.registry.device,
                 settings.default_segmenter)
        yield

    app = FastAPI(title="Myoma MAL API", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    app.state.settings = settings
    if pipeline is not None:
        app.state.pipeline = pipeline
    app.include_router(system.router)
    app.include_router(inference.router)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    return app


app = create_app()
