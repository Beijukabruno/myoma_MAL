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


class _FakeYOLO:
    def __init__(self, path):
        if "broken" in path:
            raise RuntimeError("corrupt weights")
        self.path = path
        self.names = {0: "fibroid"}


@pytest.fixture
def fake_ultralytics(monkeypatch):
    import sys
    import types
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))


def test_fallback_used_when_primary_fails(tmp_path, fake_ultralytics):
    (tmp_path / "yolo").mkdir()
    (tmp_path / "yolo" / "legacy.pt").write_bytes(b"x")
    (tmp_path / "broken.pt").write_bytes(b"x")
    det = YoloDetector("broken.pt", tmp_path, fallback="yolo/legacy.pt")
    det.load()
    assert det.using_fallback and "corrupt" in det.fallback_reason
    assert det.name == "legacy.pt" and det.error is None and det.available


def test_no_fallback_raises(tmp_path, fake_ultralytics):
    (tmp_path / "broken.pt").write_bytes(b"x")
    det = YoloDetector("broken.pt", tmp_path)
    with pytest.raises(RuntimeError):
        det.load()
    assert det.error and not det.using_fallback


def test_primary_used_when_it_loads(tmp_path, fake_ultralytics):
    (tmp_path / "good.pt").write_bytes(b"x")
    det = YoloDetector("good.pt", tmp_path, fallback="yolo/legacy.pt")
    det.load()
    assert not det.using_fallback and det.name == "good.pt"
