"""Upload the exported YOLO dataset to the Hugging Face Hub (private by default).

    python -m detection.publish_hf --repo Beijuka/uterine-fibroid-ultrasound-yolo
    python -m detection.publish_hf --repo ... --public          # only after you are sure

Before uploading, every text file in the folder is checked against the private patient-name list
(data/private/uf_mendeley_patient_map.csv); the upload is refused if any name is found.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
IGNORE = ["*.cache", "**/*.cache", ".ipynb_checkpoints/*", "*.pt"]


def privacy_check(folder: Path, names_csv: Path) -> int:
    if not names_csv.exists():
        raise SystemExit(f"Refusing to upload: cannot verify privacy without {names_csv}")
    names = set(pd.read_csv(names_csv).source_value.dropna())
    checked, hits = 0, []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".csv", ".txt", ".yaml", ".md", ".json", ".xml"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            checked += 1
            hits += [(p, n) for n in names if n in text]
    if hits:
        raise SystemExit(f"Refusing to upload: patient names found, e.g. {hits[:3]}")
    return checked


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="namespace/name of the dataset repo")
    ap.add_argument("--folder", type=Path, default=ROOT / "data/external/uf_mendeley_v2/yolo")
    ap.add_argument("--names", type=Path, default=ROOT / "data/private/uf_mendeley_patient_map.csv")
    ap.add_argument("--public", action="store_true", help="create the repo as public (default private)")
    args = ap.parse_args(argv)

    n = privacy_check(args.folder, args.names)
    print(f"privacy check passed ({n} text files)")
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    info = api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(args.folder),
                             ignore_patterns=IGNORE, commit_message="Upload YOLO-format fibroid dataset")
    print("uploaded:", info)
    print(f"https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
