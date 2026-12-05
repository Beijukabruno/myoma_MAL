import json

import numpy as np

from detection import metrics as M
from detection import publish_model, test_report


def _fake_run(tmp_path):
    gts = {f"i{k}": np.array([[10, 10, 50, 50]]) for k in range(6)} | {"bg": np.zeros((0, 4))}
    preds = {k: (v + 1, np.array([0.8])) for k, v in gts.items() if len(v)}
    sizes = {k: (100, 100) for k in gts}
    groups = {"size": {k: ("bg" if k == "bg" else "medium") for k in gts}}
    rep = M.full_report(preds, gts, sizes, groups=groups, n_boot=20, use_coco=False)
    summary = {"run": "yolo26s_640_data", "model": "yolo26s.pt", "data_yaml": "data.yaml", "imgsz": 640,
               "epochs_requested": 150, "epochs_run": 80, "train_minutes": 12.5, "seed": 42,
               "environment": {"ultralytics": "8.4.227", "torch": "2.5.1", "gpu": None},
               "operating_conf": 0.31, "augmentation": {}, "inference_speed_ms": {"test": {"inference": 9.0}},
               "ultralytics_val": {s: {"precision": 0.9, "recall": 0.8, "mAP50": 0.85, "mAP75": 0.6, "mAP50-95": 0.55}
                                   for s in ("val", "test")},
               "val": rep, "test": rep}
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps(summary, default=float))
    (run / "model.pt").write_bytes(b"weights")
    return run


def test_report_contains_every_section(tmp_path):
    run = _fake_run(tmp_path)
    text = test_report.write_report(run).read_text()
    for heading in ("## Setup", "## Headline results", "### Detection counts", "### AP at each IoU threshold",
                    "### FROC", "### Image level", "### Localisation", "### Calibration", "### By size",
                    "## Ultralytics validator", "## Speed", "## Use"):
        assert heading in text, heading
    assert "1.000 [" in text  # bootstrap CI rendered


def test_prepare_writes_deploy_json_and_model_card(tmp_path):
    run = publish_model.prepare(_fake_run(tmp_path))
    deploy = json.loads((run / "deploy.json").read_text())
    assert deploy["imgsz"] == 640 and deploy["confidence"] == 0.31 and deploy["class_names"] == {"0": "fibroid"}
    card = (run / "README.md").read_text()
    assert card.startswith("---\nlicense: agpl-3.0") and "library_name: ultralytics" in card


def test_extra_report_section_is_appended(tmp_path):
    run = _fake_run(tmp_path)
    (run / "extra_report.md").write_text("## Per-source results\n\n| source | AP50 |\n")
    publish_model.prepare(run)
    for f in ("REPORT.md", "README.md"):
        assert "## Per-source results" in (run / f).read_text()


def test_publish_refuses_to_overwrite_a_different_run(tmp_path, monkeypatch):
    import pytest
    run = _fake_run(tmp_path)
    monkeypatch.setattr(publish_model, "existing_run", lambda api, repo: "yolo26s_640_data")
    uploads = []

    class FakeApi:
        def __init__(self, token=None): pass
        def create_repo(self, *a, **k): uploads.append("create")
        def upload_file(self, **k): uploads.append(k["path_in_repo"])

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    with pytest.raises(SystemExit, match="already holds run"):
        publish_model.publish(run, "Beijuka/uterine-fibroid-yolo")
    assert uploads == []                                   # nothing touched
    publish_model.publish(run, "Beijuka/uterine-fibroid-yolo", allow_overwrite=True)
    assert "model.pt" in uploads
