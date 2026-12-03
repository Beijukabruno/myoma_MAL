"""One adapter per model family in ``sam_toolkit/models``.

Imports of the vendored code happen inside ``_build_predictor`` so the service starts
even when a family's checkpoint (or optional dependency) is missing.
"""

from __future__ import annotations

import torch

from api.core.toolkit import ensure_sam_toolkit_importable
from api.inference.base import BoxPromptSegmenter


class SamSegmenter(BoxPromptSegmenter):
    """Meta AI Segment Anything (ViT-B / ViT-H)."""

    def _build_predictor(self):
        ensure_sam_toolkit_importable()
        from models.segment_anything import SamPredictor, sam_model_registry

        model = sam_model_registry[self.spec.variant](checkpoint=str(self.checkpoint))
        return SamPredictor(model.to(self.device).eval())


class Sam2Segmenter(BoxPromptSegmenter):
    """Meta AI SAM 2.1 (Hiera tiny / base+)."""

    def _build_predictor(self):
        ensure_sam_toolkit_importable()
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(self.spec.config, str(self.checkpoint), device=str(self.device))
        return SAM2ImagePredictor(model)

    def _inference_context(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return super()._inference_context()


class SamusSegmenter(BoxPromptSegmenter):
    """SAMUS — SAM adapted to ultrasound (256 px input). Mirrors the benchmark notebooks."""

    def _build_predictor(self):
        ensure_sam_toolkit_importable()
        from models.segment_anything_samus import samus_model_registry
        from models.segment_anything_samus_autoprompt import SamPredictor

        model = samus_model_registry[self.spec.variant](self.spec.input_size,
                                                        checkpoint=str(self.checkpoint))
        return SamPredictor(model.to(self.device).eval())


class MedSamSegmenter(BoxPromptSegmenter):
    """MedSAM (bowang-lab) — SAM ViT-B fine-tuned on medical images."""

    def _build_predictor(self):
        ensure_sam_toolkit_importable()
        from models.medsam import SamPredictor, sam_model_registry

        model = sam_model_registry[self.spec.variant](checkpoint=str(self.checkpoint))
        return SamPredictor(model.to(self.device).eval())


FAMILY_CLASSES: dict[str, type[BoxPromptSegmenter]] = {
    "sam": SamSegmenter,
    "sam2": Sam2Segmenter,
    "samus": SamusSegmenter,
    "medsam": MedSamSegmenter,
}
