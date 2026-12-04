"""Service settings, read from environment variables prefixed with ``MAL_``.

Example: ``MAL_DEFAULT_SEGMENTER=sam_vit_b`` or ``MAL_DEVICE=cpu``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]


class QualityThresholds(BaseSettings):
    """Cut-offs used by the explainability layer to flag masks for review."""

    model_config = SettingsConfigDict(env_prefix="MAL_QC_", extra="ignore")

    min_detection_confidence: float = 0.50
    min_predicted_iou: float = 0.80
    min_stability: float = 0.85
    min_box_agreement: float = 0.60
    max_uncertain_fraction: float = 0.25
    max_components: int = 1


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MAL_", env_file=".env", extra="ignore")

    # Paths
    weights_dir: Path = REPO_ROOT / "weights"
    sam_toolkit_dir: Path = REPO_ROOT / "sam_toolkit"
    detector_weights: str = Field(
        "hf://Beijuka/uterine-fibroid-yolo/model.pt",
        description="Path under weights_dir, absolute path, or hf://<user>/<repo>/model.pt[@revision] "
                    "(a trained run published with detection.publish_model). Default: YOLO26s trained "
                    "on the Mendeley UF dataset (run yolo26s_640_data).")
    detector_fallback: str = Field(
        "yolo/mixed_data_yolov8.pt",
        description="Used if detector_weights cannot be loaded (e.g. no internet). Empty = no fallback.")
    detector_imgsz: int | None = Field(None, description="Override; default from deploy.json, else 640")
    detector_label: str = Field(
        "fibroid", description="Display name for YOLO's class (the model was trained as 'item'). Empty = keep.")

    # Runtime
    device: str = Field("auto", description="auto | cpu | cuda | cuda:0 ...")
    default_segmenter: str = "sam2.1_tiny"
    preload: str = Field(
        "detector,sam2.1_tiny",
        description="Comma-separated models to load at start-up ('detector' = YOLO).",
    )

    # Detection defaults
    detection_confidence: float | None = Field(
        None, description="Override; default is the validation-chosen threshold in deploy.json, else 0.25")
    max_detections: int = 5

    # Upload limits
    max_upload_mb: float = 20.0

    quality: QualityThresholds = Field(default_factory=QualityThresholds)

    @property
    def preload_list(self) -> list[str]:
        return [m.strip() for m in self.preload.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
