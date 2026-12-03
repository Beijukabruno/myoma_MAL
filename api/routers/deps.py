"""Shared FastAPI dependencies and response serialisers."""

from __future__ import annotations

from collections import Counter

import numpy as np
from fastapi import HTTPException, Request, UploadFile, status

from api.config import Settings
from api.core.image_io import ImageDecodeError, decode_image, decode_mask, mask_to_polygons, parse_box, png_base64
from api.core.visualize import render_overlay
from api.schemas import ExplanationOut, ImageSize, InstanceOut, Summary
from api.services.pipeline import Instance, MALPipeline


def get_pipeline(request: Request) -> MALPipeline:
    return request.app.state.pipeline


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


async def read_upload(upload: UploadFile, settings: Settings, kind: str = "image") -> np.ndarray:
    data = await upload.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"{kind} larger than {settings.max_upload_mb} MB")
    try:
        return decode_mask(data) if kind == "mask" else decode_image(data)
    except ImageDecodeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{kind}: {exc}") from exc


def parse_box_param(box: str | None) -> list[float] | None:
    if box is None or not box.strip():
        return None
    try:
        return parse_box(box)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc


def image_size(image: np.ndarray) -> ImageSize:
    return ImageSize(width=int(image.shape[1]), height=int(image.shape[0]))


def instance_out(inst: Instance, include_mask: bool) -> InstanceOut:
    return InstanceOut(
        id=inst.id, box=inst.box, box_source=inst.box_source, model=inst.model,
        explanation=ExplanationOut(**inst.explanation.to_dict()),
        polygons=mask_to_polygons(inst.mask),
        mask_png_base64=png_base64(inst.mask) if include_mask else None,
    )


def summary(instances: list[Instance]) -> Summary:
    counts = Counter(i.explanation.quality for i in instances)
    return Summary(n_instances=len(instances),
                   quality_counts={q: counts.get(q, 0) for q in ("high", "review", "low")},
                   needs_review=any(i.explanation.quality != "high" for i in instances))


def overlay(image: np.ndarray, instances: list[Instance], gt_mask: np.ndarray | None = None) -> np.ndarray:
    return render_overlay(image, [{"box": i.box, "mask": i.mask, "logits": i.logits,
                                   "explanation": i.explanation, "label": i.label} for i in instances],
                          gt_mask=gt_mask)
