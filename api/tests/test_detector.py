import json

import pytest

from api.inference.detector import YoloDetector, parse_hf_source, resolve_weights


def test_parse_hf_source():
    assert parse_hf_source("hf://user/repo/model.pt") == ("user/repo", "model.pt", None)
    assert parse_hf_source("hf://user/repo/sub/best.pt@v2") == ("user/repo", "sub/best.pt", "v2")
    with pytest.raises(ValueError):
        parse_hf_source("hf://user/model.pt")


def test_deploy_json_sets_imgsz_and_confidence(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "model.pt").write_bytes(b"x")
    (tmp_path / "run" / "deploy.json").write_text(json.dumps({"run": "yolo26s_800", "imgsz": 800, "confidence": 0.31}))
    path, meta = resolve_weights("run/model.pt", tmp_path)
    assert path == tmp_path / "run" / "model.pt" and meta["imgsz"] == 800
    det = YoloDetector("run/model.pt", tmp_path)
    assert (det.name, det.imgsz, det.default_confidence, det.available) == ("yolo26s_800", 800, 0.31, True)
    override = YoloDetector("run/model.pt", tmp_path, imgsz=640, confidence=0.5)
    assert (override.imgsz, override.default_confidence) == (640, 0.5)


def test_legacy_weights_without_deploy_json(tmp_path):
    det = YoloDetector("yolo/missing.pt", tmp_path)
    assert det.imgsz == 640 and det.default_confidence == 0.25 and det.available is False
