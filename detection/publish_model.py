"""Publish a trained detector run to a Hugging Face model repo.

    python -m detection.publish_model results/detector/<run> --repo <user>/uterine-fibroid-yolo
    python -m detection.publish_model results/detector/<run> --repo ... --public

Uploads: model.pt (best weights), deploy.json (imgsz, confidence, classes — read by the API),
README.md (full test-results breakdown), metrics.json, headline.csv, plots, and model.onnx if present.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from detection.test_report import write_report

UPLOAD = ["model.pt", "model.onnx", "deploy.json", "README.md", "REPORT.md", "metrics.json", "headline.csv",
          "per_source.csv", "baseline_comparison.csv",
          "test_errors.csv", "test_curves.png", "training_curves.png", "confusion_matrix_normalized.png",
          "BoxPR_curve.png", "BoxF1_curve.png", "results.csv"]


def deploy_config(run_dir: Path) -> dict:
    s = json.loads((run_dir / "metrics.json").read_text())
    return {"run": s["run"], "base_model": s["model"], "imgsz": s["imgsz"],
            "confidence": round(float(s["operating_conf"]), 4), "class_names": {"0": "fibroid"},
            "dataset": s.get("dataset", "Beijuka/uterine-fibroid-ultrasound-yolo"), "split": s["data_yaml"],
            "test_AP50": s["test"]["AP50"], "test_recall": s["test"]["operating_point"]["recall"],
            "test_precision": s["test"]["operating_point"]["precision"], "ultralytics": s["environment"]["ultralytics"]}


def prepare(run_dir: Path, weights: Path | None = None) -> Path:
    """Put model.pt, deploy.json and the model card into the run folder."""
    run_dir = Path(run_dir)
    if weights is not None and Path(weights) != run_dir / "model.pt":
        shutil.copy2(weights, run_dir / "model.pt")
    if not (run_dir / "model.pt").exists():
        raise SystemExit(f"No model.pt in {run_dir}; pass --weights path/to/best.pt")
    (run_dir / "deploy.json").write_text(json.dumps(deploy_config(run_dir), indent=2))
    write_report(run_dir, model_card=True)
    write_report(run_dir, model_card=False)
    return run_dir


def existing_run(api, repo: str) -> str | None:
    """Run name already published in ``repo`` (from its deploy.json), or None if the repo is new/empty."""
    import json as _json
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    try:
        path = api.hf_hub_download(repo, "deploy.json")
    except (RepositoryNotFoundError, EntryNotFoundError):
        return None
    return _json.loads(Path(path).read_text()).get("run")


def publish(run_dir: Path, repo: str, weights: Path | None = None, public: bool = False, token: str | None = None,
            allow_overwrite: bool = False) -> str:
    """Upload a run. Refuses to replace a *different* run already in ``repo`` unless ``allow_overwrite``."""
    from huggingface_hub import HfApi

    run_dir = prepare(run_dir, weights)
    api = HfApi(token=token)
    current = existing_run(api, repo)
    if current and current != run_dir.name and not allow_overwrite:
        raise SystemExit(f"{repo} already holds run '{current}'. Publish '{run_dir.name}' to a new repo "
                         f"(e.g. {repo}-v2) or pass allow_overwrite=True / --allow-overwrite.")
    api.create_repo(repo, repo_type="model", private=not public, exist_ok=True)
    files = [f for f in UPLOAD if (run_dir / f).exists()]
    for f in files:
        api.upload_file(path_or_fileobj=str(run_dir / f), path_in_repo=f, repo_id=repo,
                        commit_message=f"{run_dir.name}: {f}")
    url = f"https://huggingface.co/{repo}"
    print(f"uploaded {len(files)} files → {url}")
    return url


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", type=Path, help="best.pt if not already copied to <run>/model.pt")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--allow-overwrite", action="store_true", help="replace a different run already in the repo")
    a = ap.parse_args()
    publish(a.run_dir, a.repo, a.weights, a.public, allow_overwrite=a.allow_overwrite)
