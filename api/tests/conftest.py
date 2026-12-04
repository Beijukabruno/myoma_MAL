"""Test fixtures: a fake detector and fake segmenter so tests need no model weights."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from api.config import Settings
from api.inference.base import BoxPromptSegmenter
from api.inference.detector import Detection
from api.inference.registry import SegmenterRegistry
from api.main import create_app
from api.services.pipeline import MALPipeline

H, W = 200, 300
GT_BOX = [100, 50, 200, 150]


def synthetic_image() -> np.ndarray:
    img = np.full((H, W, 3), 30, np.uint8)
    cv2.ellipse(img, (150, 100), (50, 50), 0, 0, 360, (200, 200, 200), -1)
    return img


def gt_mask() -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (150, 100), (50, 50), 0, 0, 360, 1, -1)
    return m


class FakeDetector:
    name = "fake_yolo"
    source = "fake_yolo.pt"
    available = True
    is_loaded = True
    load_seconds = 0.0
    class_names = {0: "UF"}
    imgsz = 640
    default_confidence = 0.25
    metadata = {}
    error = None
    using_fallback = False
    fallback_reason = None

    def __init__(self, detections=None):
        self.detections = [Detection(GT_BOX, 0.9, 0, "UF")] if detections is None else detections

    def load(self):
        pass

    def detect(self, image, confidence=None, max_detections=5):
        conf = self.default_confidence if confidence is None else confidence
        return [d for d in self.detections if d.confidence >= conf][:max_detections]


class FakePredictor:
    """Returns an ellipse filling the box with sharp logits, plus two worse candidates."""

    def set_image(self, image):
        self.shape = image.shape[:2]

    def predict(self, box, multimask_output=True, return_logits=True):
        x1, y1, x2, y2 = box.astype(int)
        good = np.full(self.shape, -8.0, np.float32)
        m = np.zeros(self.shape, np.uint8)
        cv2.ellipse(m, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 1, -1)
        good[m > 0] = 8.0
        small = np.full(self.shape, -8.0, np.float32)
        small[y1 + 20:y2 - 20, x1 + 20:x2 - 20] = 8.0
        return np.stack([small, good, -good]), np.array([0.6, 0.95, 0.1], np.float32), None


class FakeSegmenter(BoxPromptSegmenter):
    def _build_predictor(self):
        return FakePredictor()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(weights_dir=tmp_path, default_segmenter="sam2.1_tiny", preload="")


@pytest.fixture
def pipeline(settings) -> MALPipeline:
    registry = SegmenterRegistry(settings.weights_dir, torch.device("cpu"))
    spec = registry.spec("sam2.1_tiny")
    fake = FakeSegmenter(spec, settings.weights_dir / spec.checkpoint, torch.device("cpu"))
    fake.load()
    registry.register("sam2.1_tiny", fake)
    return MALPipeline(FakeDetector(), registry, settings)


@pytest.fixture
def client(settings, pipeline) -> TestClient:
    with TestClient(create_app(settings=settings, pipeline=pipeline)) as c:
        yield c


def png_bytes(arr: np.ndarray) -> bytes:
    if arr.ndim == 2:
        arr = arr * 255
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", arr)[1].tobytes()
