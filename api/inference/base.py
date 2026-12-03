"""Common interface for every box-prompted segmenter (SAM, SAM2, SAMUS, MedSAM ...).

Each model family only implements ``_build_predictor``. Anything with the SAM predictor
API (``set_image`` + ``predict(box=..., multimask_output=True)``) works unchanged; a
family can override ``_predict_box`` if its predictor differs.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

log = logging.getLogger(__name__)


@dataclass
class MaskCandidates:
    """All masks a segmenter proposed for one box prompt.

    masks:  (K, H, W) bool at the input image resolution (logits > 0)
    scores: (K,) the model's own predicted IoU for each mask
    logits: (K, H, W) float mask logits at image resolution (stability / uncertainty)
    """

    masks: np.ndarray
    scores: np.ndarray
    logits: np.ndarray

    @property
    def best_index(self) -> int:
        return int(np.argmax(self.scores))

    @property
    def best_mask(self) -> np.ndarray:
        return self.masks[self.best_index]


class BoxPromptSegmenter(ABC):
    """Loads lazily, is thread-safe, and segments one image with one or more boxes."""

    def __init__(self, spec: Any, checkpoint: Path, device: torch.device):
        self.spec = spec
        self.checkpoint = checkpoint
        self.device = device
        self._predictor = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None

    # ---- lifecycle -------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    def load(self) -> None:
        if self._predictor is not None:
            return
        with self._lock:
            if self._predictor is None:
                t0 = time.perf_counter()
                self._predictor = self._build_predictor()
                self.load_seconds = round(time.perf_counter() - t0, 2)
                log.info("Loaded %s in %.1fs on %s", self.spec.id, self.load_seconds, self.device)

    @abstractmethod
    def _build_predictor(self):
        """Return a predictor object exposing set_image / predict."""

    # ---- inference -------------------------------------------------------
    def _inference_context(self):
        return nullcontext()

    def _predict_box(self, box: np.ndarray):
        """Return (full-resolution logits (K,H,W), predicted IoU scores (K,))."""
        logits, scores, _ = self._predictor.predict(box=box, multimask_output=True, return_logits=True)
        return logits, scores

    def segment_many(self, image_rgb: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[MaskCandidates]:
        """Embed the image once, then run every box prompt against it."""
        self.load()
        h, w = image_rgb.shape[:2]
        out: list[MaskCandidates] = []
        with self._lock, torch.inference_mode(), self._inference_context():
            self._predictor.set_image(image_rgb)
            for box in boxes:
                logits, scores = self._predict_box(np.asarray(box, dtype=np.float32))
                out.append(self._to_candidates(logits, scores, h, w))
        return out

    def segment(self, image_rgb: np.ndarray, box: Sequence[float]) -> MaskCandidates:
        return self.segment_many(image_rgb, [box])[0]

    @staticmethod
    def _to_numpy(x) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            x = x.detach().float().cpu().numpy()
        return np.asarray(x)

    def _to_candidates(self, logits, scores, h: int, w: int) -> MaskCandidates:
        logits = self._to_numpy(logits).astype(np.float32)
        scores = self._to_numpy(scores).astype(np.float32).reshape(-1)
        if logits.ndim == 4:  # (1, K, H, W)
            logits = logits[0]
        if logits.shape[1:] != (h, w):  # e.g. SAMUS predicts at a lower resolution
            logits = np.stack([cv2.resize(l, (w, h), interpolation=cv2.INTER_LINEAR) for l in logits])
        return MaskCandidates(masks=logits > 0, scores=scores, logits=logits)
