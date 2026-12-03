"""YOLOv8 fibroid detector (weights/yolo/mixed_data_yolov8.pt)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Detection:
    box: list[float]          # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int
    class_name: str


class YoloDetector:
    def __init__(self, weights: Path, device: str = "cpu", label: str = ""):
        self.weights = Path(weights)
        self.label = label
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def available(self) -> bool:
        return self.weights.is_file()

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._model.names) if self._model is not None else {}

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.available:
            raise FileNotFoundError(f"YOLO weights not found: {self.weights}")
        with self._lock:
            if self._model is None:
                from ultralytics import YOLO

                t0 = time.perf_counter()
                self._model = YOLO(str(self.weights))
                self.load_seconds = round(time.perf_counter() - t0, 2)
                log.info("Loaded YOLO %s in %.1fs", self.weights.name, self.load_seconds)

    def detect(self, image_rgb: np.ndarray, confidence: float = 0.25,
               max_detections: int = 5) -> list[Detection]:
        self.load()
        with self._lock:
            # Ultralytics treats numpy input as BGR.
            result = self._model.predict(image_rgb[..., ::-1], conf=confidence, max_det=max_detections,
                                         device=self.device, verbose=False)[0]
        boxes = result.boxes
        dets = [
            Detection(box=[round(float(v), 2) for v in xyxy], confidence=round(float(c), 4),
                      class_id=int(k), class_name=self.label or result.names[int(k)])
            for xyxy, c, k in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                                  boxes.cls.cpu().numpy())
        ]
        return sorted(dets, key=lambda d: d.confidence, reverse=True)
