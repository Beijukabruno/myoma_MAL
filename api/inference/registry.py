"""Catalogue of every segmenter in ``sam_toolkit`` and a lazy-loading registry.

Benchmark IoU values come from ``results/sam_predictions`` (YOLOv8 boxes, Lydia-37 local
test set) so clients can make an informed model choice.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import torch

from api.inference.base import BoxPromptSegmenter
from api.inference.segmenters import FAMILY_CLASSES

log = logging.getLogger(__name__)


class ModelStatus(str, Enum):
    LOADED = "loaded"                  # in memory, ready
    AVAILABLE = "available"            # checkpoint present, loads on first request
    MISSING_CHECKPOINT = "missing_checkpoint"
    UNSUPPORTED = "unsupported"        # in sam_toolkit but cannot serve myoma box prompts
    LOAD_FAILED = "load_failed"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    family: str
    checkpoint: str                    # relative to the weights directory
    variant: str = "vit_b"
    config: str | None = None          # SAM2 hydra config
    input_size: int = 1024
    benchmark_iou: float | None = None
    supported: bool = True
    source: str = ""
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


CATALOGUE: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="sam2.1_tiny", display_name="SAM 2.1 Hiera-Tiny", family="sam2",
        checkpoint="sam2/sam2.1_hiera_tiny.pt", variant="tiny",
        config="configs/sam2.1/sam2.1_hiera_t.yaml", benchmark_iou=0.6202,
        source="https://github.com/facebookresearch/sam2",
        notes="Best benchmark IoU; default model. Fast on CPU.",
    ),
    ModelSpec(
        id="sam2.1_base_plus", display_name="SAM 2.1 Hiera-Base+", family="sam2",
        checkpoint="sam2/sam2.1_hiera_base_plus.pt", variant="base_plus",
        config="configs/sam2.1/sam2.1_hiera_b+.yaml", benchmark_iou=0.5270,
        source="https://github.com/facebookresearch/sam2",
        notes="Benchmark IoU is suspect: the notebook loop called the SAMUS predictor. Re-run needed.",
    ),
    ModelSpec(
        id="sam_vit_b", display_name="SAM ViT-B", family="sam",
        checkpoint="sam/sam_vit_b_01ec64.pth", variant="vit_b", benchmark_iou=0.6166,
        source="https://github.com/facebookresearch/segment-anything",
    ),
    ModelSpec(
        id="sam_vit_h", display_name="SAM ViT-H", family="sam",
        checkpoint="sam/sam_vit_h_4b8939.pth", variant="vit_h", benchmark_iou=0.6012,
        source="https://github.com/facebookresearch/segment-anything",
        notes="2.4 GB checkpoint; slow on CPU. Download with download_checkpoints.sh --all.",
    ),
    ModelSpec(
        id="samus", display_name="SAMUS (ultrasound SAM)", family="samus",
        checkpoint="samus/SAMUS.pth", variant="vit_b", input_size=256, benchmark_iou=0.5470,
        source="https://github.com/xianlin7/SAMUS",
        notes="Checkpoint is not publicly downloadable; copy SAMUS.pth into weights/samus/.",
    ),
    ModelSpec(
        id="medsam", display_name="MedSAM", family="medsam",
        checkpoint="medsam/medsam_vit_b.pth", variant="vit_b",
        source="https://github.com/bowang-lab/MedSAM",
        notes="Not yet benchmarked on myoma. Copy medsam_vit_b.pth into weights/medsam/.",
    ),
    ModelSpec(
        id="samed", display_name="SAMed (LoRA)", family="samed",
        checkpoint="samed/samed_lora.pth", supported=False,
        source="https://github.com/hitachinsk/SAMed",
        notes="Unsupported: the LoRA weights are for Synapse CT multi-organ (9 classes) and "
              "SAMed segments without box prompts. Marked 'Failed' in the benchmark.",
    ),
    ModelSpec(
        id="autosamus", display_name="AutoSAMUS", family="autosamus",
        checkpoint="samus/AutoSAMUS.pth", supported=False,
        source="https://github.com/xianlin7/SAMUS",
        notes="Unsupported: prompt-free variant with no myoma checkpoint; not part of the box-prompt pipeline.",
    ),
)


class ModelUnavailableError(RuntimeError):
    def __init__(self, model_id: str, status: ModelStatus, detail: str):
        super().__init__(detail)
        self.model_id, self.status, self.detail = model_id, status, detail


class SegmenterRegistry:
    """Creates segmenters on demand and keeps them cached in memory."""

    def __init__(self, weights_dir: Path, device: torch.device,
                 catalogue: tuple[ModelSpec, ...] = CATALOGUE):
        self.weights_dir = Path(weights_dir)
        self.device = device
        self._specs = {s.id: s for s in catalogue}
        self._instances: dict[str, BoxPromptSegmenter] = {}
        self._errors: dict[str, str] = {}

    # ---- catalogue -------------------------------------------------------
    @property
    def ids(self) -> list[str]:
        return list(self._specs)

    def spec(self, model_id: str) -> ModelSpec:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model '{model_id}'. Choose from: {', '.join(self._specs)}")
        return self._specs[model_id]

    def checkpoint_path(self, spec: ModelSpec) -> Path:
        return self.weights_dir / spec.checkpoint

    def status(self, model_id: str) -> ModelStatus:
        spec = self.spec(model_id)
        if not spec.supported:
            return ModelStatus.UNSUPPORTED
        if model_id in self._instances and self._instances[model_id].is_loaded:
            return ModelStatus.LOADED
        if model_id in self._errors:
            return ModelStatus.LOAD_FAILED
        if not self.checkpoint_path(spec).is_file():
            return ModelStatus.MISSING_CHECKPOINT
        return ModelStatus.AVAILABLE

    def describe(self, model_id: str) -> dict:
        spec = self.spec(model_id)
        inst = self._instances.get(model_id)
        return {
            **spec.to_dict(),
            "status": self.status(model_id).value,
            "load_seconds": inst.load_seconds if inst else None,
            "error": self._errors.get(model_id),
        }

    # ---- instances -------------------------------------------------------
    def register(self, model_id: str, segmenter: BoxPromptSegmenter) -> None:
        """Inject a ready segmenter (used by tests)."""
        self._instances[model_id] = segmenter

    def get(self, model_id: str) -> BoxPromptSegmenter:
        spec = self.spec(model_id)
        if model_id in self._instances:
            seg = self._instances[model_id]
        else:
            status = self.status(model_id)
            if status in (ModelStatus.UNSUPPORTED, ModelStatus.MISSING_CHECKPOINT):
                detail = spec.notes if status is ModelStatus.UNSUPPORTED else (
                    f"Checkpoint not found: weights/{spec.checkpoint}. {spec.notes}".strip())
                raise ModelUnavailableError(model_id, status, detail)
            seg = FAMILY_CLASSES[spec.family](spec, self.checkpoint_path(spec), self.device)
            self._instances[model_id] = seg
        try:
            seg.load()
        except Exception as exc:  # keep the service up; report via /models
            log.exception("Failed to load %s", model_id)
            self._instances.pop(model_id, None)
            self._errors[model_id] = f"{type(exc).__name__}: {exc}"
            raise ModelUnavailableError(model_id, ModelStatus.LOAD_FAILED, self._errors[model_id]) from exc
        self._errors.pop(model_id, None)
        return seg

    def unload(self, model_id: str) -> bool:
        removed = self._instances.pop(model_id, None) is not None
        self._errors.pop(model_id, None)
        if removed and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return removed
