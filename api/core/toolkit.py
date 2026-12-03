"""Make the vendored ``sam_toolkit`` code importable.

The vendored model code uses absolute imports such as ``from models.segment_anything ...``
and SAM2 is a top-level ``sam2`` package, so both roots must be on ``sys.path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from api.config import get_settings

_done = False


def ensure_sam_toolkit_importable(toolkit_dir: Path | None = None) -> None:
    global _done
    if _done:
        return
    root = Path(toolkit_dir or get_settings().sam_toolkit_dir).resolve()
    for p in (root, root / "models" / "sam2"):
        if not p.is_dir():
            raise RuntimeError(f"sam_toolkit path not found: {p}")
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    _done = True
