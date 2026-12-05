"""Minimal Roboflow Universe client: project metadata and version downloads.

The API key is read from the ROBOFLOW_API_KEY environment variable or the repo's git-ignored
``.env`` file. It is never printed, logged or written to disk.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import requests

API = "https://api.roboflow.com"
ROOT = Path(__file__).resolve().parents[2]


def api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.strip().startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise RuntimeError("Set ROBOFLOW_API_KEY in the environment or in .env")
    return key


def _get(url: str, **params) -> dict:
    r = requests.get(url, params={"api_key": api_key(), **params}, timeout=120)
    if r.status_code >= 400:
        # Never include the request URL in errors: it carries the key.
        raise RuntimeError(f"Roboflow API {r.status_code}: {r.text[:300]}")
    return r.json()


def project(workspace: str, project_id: str) -> dict:
    """Project metadata including every version's splits, preprocessing and augmentation."""
    return _get(f"{API}/{workspace}/{project_id}")


def version(workspace: str, project_id: str, ver: int) -> dict:
    return _get(f"{API}/{workspace}/{project_id}/{ver}")


def download(workspace: str, project_id: str, ver: int, dest: Path, fmt: str = "yolov8") -> Path:
    """Download and unzip one version export into ``dest`` (created). Returns ``dest``."""
    info = _get(f"{API}/{workspace}/{project_id}/{ver}/{fmt}")
    link = info.get("export", {}).get("link")
    if not link:
        raise RuntimeError(f"No export link for {workspace}/{project_id}/{ver} ({fmt}); keys: {list(info)}")
    r = requests.get(link, timeout=600)
    r.raise_for_status()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for m in z.infolist():                       # guard against path traversal in the archive
            target = (dest / m.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"Unsafe path in archive: {m.filename}")
        z.extractall(dest)
    return dest
