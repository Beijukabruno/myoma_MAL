"""YOLO fibroid detector.

Weights can come from:
- a path relative to the weights directory, e.g. ``yolo/mixed_data_yolov8.pt`` (legacy YOLOv8)
- an absolute path
- the Hugging Face Hub: ``hf://<user>/<repo>/model.pt`` (optionally ``@<revision>``), as published by
  ``python -m detection.publish_model``

A ``deploy.json`` next to the weights (or in the same Hub repo) supplies the training image size and the
confidence threshold chosen on the validation set; explicit settings override it.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_IMGSZ = 640
DEFAULT_CONFIDENCE = 0.25


@dataclass
class Detection:
    box: list[float]          # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int
    class_name: str


def parse_hf_source(source: str) -> tuple[str, str, str | None]:
    """'hf://user/repo/path/model.pt@rev' -> ('user/repo', 'path/model.pt', 'rev')."""
    spec = source[len("hf://"):]
    revision = None
    if "@" in spec:
        spec, revision = spec.rsplit("@", 1)
    parts = spec.split("/")
    if len(parts) < 3:
        raise ValueError(f"Expected hf://<user>/<repo>/<file>, got {source!r}")
    return "/".join(parts[:2]), "/".join(parts[2:]), revision


def resolve_weights(source: str, weights_dir: Path) -> tuple[Path, dict]:
    """Return (local weights path, deploy metadata). Downloads from the Hub when needed."""
    if source.startswith("hf://"):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        repo, filename, revision = parse_hf_source(source)
        path = Path(hf_hub_download(repo, filename, revision=revision))
        try:
            meta = json.loads(Path(hf_hub_download(repo, "deploy.json", revision=revision)).read_text())
        except EntryNotFoundError:
            meta = {}
        return path, {**meta, "source": source}
    path = Path(source)
    if not path.is_absolute():
        path = Path(weights_dir) / path
    meta_file = path.parent / "deploy.json"
    meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
    return path, {**meta, "source": str(source)}


class YoloDetector:
    def __init__(self, source: str | Path, weights_dir: Path | None = None, device: str = "cpu",
                 label: str = "", imgsz: int | None = None, confidence: float | None = None,
                 fallback: str | None = None):
        self.source = str(source)
        self.fallback = fallback
        self.fallback_reason: str | None = None   # set when the fallback weights are in use
        self.weights_dir = Path(weights_dir) if weights_dir else Path(".")
        self.device = device
        self.label = label
        self._imgsz_override, self._conf_override = imgsz, confidence
        self.metadata: dict = {}
        self.weights: Path | None = None
        self.error: str | None = None
        self._model = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None
        if not self.source.startswith("hf://"):
            self.weights, self.metadata = resolve_weights(self.source, self.weights_dir)

    @property
    def using_fallback(self) -> bool:
        return self.fallback_reason is not None

    # ---- status ----------------------------------------------------------
    @property
    def name(self) -> str:
        return self.metadata.get("run") or (self.weights.name if self.weights else self.source)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def available(self) -> bool:
        if self.is_loaded:
            return True
        if self.source.startswith("hf://"):
            return self.error is None or self.fallback is not None
        return (self.weights is not None and self.weights.is_file()) or self.fallback is not None

    @property
    def imgsz(self) -> int:
        return int(self._imgsz_override or self.metadata.get("imgsz") or DEFAULT_IMGSZ)

    @property
    def default_confidence(self) -> float:
        if self._conf_override is not None:
            return float(self._conf_override)
        return float(self.metadata.get("confidence", DEFAULT_CONFIDENCE))

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._model.names) if self._model is not None else {}

    # ---- lifecycle -------------------------------------------------------
    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                self._load_from(self.source)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                self.error = reason
                if not self.fallback:
                    raise
                log.warning("Detector %s failed (%s); falling back to %s", self.source, reason, self.fallback)
                self._load_from(self.fallback)
                self.fallback_reason = reason

    def _load_from(self, source: str) -> None:
        from ultralytics import YOLO

        weights, metadata = resolve_weights(source, self.weights_dir)
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        t0 = time.perf_counter()
        model = YOLO(str(weights))
        self._model, self.weights, self.metadata = model, weights, metadata
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.error = None
        log.info("Loaded detector %s (imgsz %d, conf %.3f) in %.1fs", self.name, self.imgsz,
                 self.default_confidence, self.load_seconds)

    def detect(self, image_rgb: np.ndarray, confidence: float | None = None,
               max_detections: int = 5) -> list[Detection]:
        self.load()
        conf = self.default_confidence if confidence is None else confidence
        with self._lock:
            # Ultralytics treats numpy input as BGR.
            result = self._model.predict(image_rgb[..., ::-1], conf=conf, max_det=max_detections,
                                         imgsz=self.imgsz, device=self.device, verbose=False)[0]
        boxes = result.boxes
        dets = [
            Detection(box=[round(float(v), 2) for v in xyxy], confidence=round(float(c), 4),
                      class_id=int(k), class_name=self.label or result.names[int(k)])
            for xyxy, c, k in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                                  boxes.cls.cpu().numpy())
        ]
        return sorted(dets, key=lambda d: d.confidence, reverse=True)
