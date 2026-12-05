"""Add the UFUV frames to this dataset (run once after downloading it).

    pip install huggingface_hub
    python build_ufuv.py            # from the dataset folder

The UFUV images are not redistributed here: this script downloads UFUV.zip from the authors'
Hugging Face repository (pinned revision, SHA-256 verified) and copies the frames listed in
ufuv_frames.csv into images/<split>/. Labels for those frames are already in labels/<split>/.

UFUV: Xu et al., "LGRNet: Local-Global Reciprocal Network for Uterine Fibroid Segmentation in
Ultrasound Videos", MICCAI 2024 — https://huggingface.co/datasets/{repo} (licence: MIT).
"""

import csv
import hashlib
import sys
import zipfile
from pathlib import Path

REPO = "{repo}"
REVISION = "{revision}"
SHA256 = "{sha256}"
HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rows = list(csv.DictReader(open(HERE / "ufuv_frames.csv")))
    missing = [r for r in rows if not (HERE / "images" / r["split"] / r["file"]).exists()]
    if not missing:
        print(f"All {{len(rows)}} UFUV frames already present.")
        return 0
    from huggingface_hub import hf_hub_download

    zpath = Path(hf_hub_download(REPO, "UFUV.zip", repo_type="dataset", revision=REVISION))
    digest = sha256(zpath)
    if digest != SHA256:
        print(f"SHA-256 mismatch: expected {{SHA256}}, got {{digest}}. Refusing to build.", file=sys.stderr)
        return 1
    with zipfile.ZipFile(zpath) as z:
        for r in missing:
            dest = HERE / "images" / r["split"] / r["file"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(r["src_path"]))
    print(f"Added {{len(missing)}} UFUV frames ({{len(rows)}} total).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
