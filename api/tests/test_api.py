from api.tests.conftest import FakeDetector, gt_mask, png_bytes, synthetic_image


def _img():
    return {"image": ("us.png", png_bytes(synthetic_image()), "image/png")}


def test_health_and_models(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["default_segmenter"] == "sam2.1_tiny"
    models = {m["id"]: m for m in client.get("/models").json()["segmenters"]}
    assert models["sam2.1_tiny"]["status"] == "loaded"
    assert models["sam_vit_b"]["status"] == "missing_checkpoint"
    assert models["samed"]["status"] == "unsupported"


def test_detect(client):
    r = client.post("/detect", files=_img()).json()
    assert r["detections"][0]["confidence"] == 0.9 and r["image_size"] == {"width": 300, "height": 200}


def test_label_full_pipeline_with_explanations(client):
    r = client.post("/label", files=_img(), params={"include_mask": True, "include_overlay": True})
    assert r.status_code == 200, r.text
    body = r.json()
    inst = body["instances"][0]
    e = inst["explanation"]
    assert inst["box_source"] == "detector" and e["detection_confidence"] == 0.9
    assert e["predicted_iou"] == 0.95 and e["quality"] == "high"
    assert len(e["candidates"]) == 3 and inst["polygons"] and inst["mask_png_base64"]
    assert body["overlay_png_base64"] and body["summary"]["n_instances"] == 1
    assert {"detect", "segment", "explain", "total"} <= set(body["timings_ms"])


def test_label_overlay_png(client):
    r = client.post("/label/overlay", files=_img())
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.content[:4] == b"\x89PNG" and r.headers["x-quality"] == "high"


def test_segment_with_user_box(client):
    r = client.post("/segment", files=_img(), params={"box": "100,50,200,150"}).json()
    assert r["instances"][0]["box_source"] == "user"
    assert r["instances"][0]["explanation"]["detection_confidence"] is None


def test_segment_rejects_bad_box(client):
    assert client.post("/segment", files=_img(), params={"box": "1,2,3"}).status_code == 422
    assert client.post("/segment", files=_img(), params={"box": "50,50,10,10"}).status_code == 422


def test_unavailable_model_returns_409(client):
    r = client.post("/segment", files=_img(), params={"box": "100,50,200,150", "model": "sam_vit_b"})
    assert r.status_code == 409 and r.json()["detail"]["status"] == "missing_checkpoint"
    r = client.post("/label", files=_img(), params={"model": "samed"})
    assert r.status_code == 409 and r.json()["detail"]["status"] == "unsupported"


def test_bad_image_returns_400(client):
    r = client.post("/label", files={"image": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_evaluate_against_ground_truth(client):
    files = {**_img(), "gt_mask": ("gt.png", png_bytes(gt_mask()), "image/png")}
    r = client.post("/evaluate", files=files, params={"include_overlay": True})
    assert r.status_code == 200, r.text
    m = r.json()["metrics"]
    assert m["iou"] > 0.95 and m["dice"] > 0.97 and m["prompt_box_iou_vs_gt"] > 0.95


def test_compare_reports_each_model(client):
    r = client.post("/compare", files=_img(),
                    params={"models": ["sam2.1_tiny", "sam_vit_b", "samed"]}).json()
    status = {e["model"]: e["status"] for e in r["results"]}
    assert status == {"sam2.1_tiny": "ok", "sam_vit_b": "missing_checkpoint", "samed": "unsupported"}
    assert r["best_by_combined_confidence"] == "sam2.1_tiny"


def test_no_detection_gives_empty_label(client, pipeline):
    pipeline.detector = FakeDetector(detections=[])
    r = client.post("/label", files=_img()).json()
    assert r["instances"] == [] and r["summary"]["needs_review"] is False


def test_evaluate_matches_detection_to_ground_truth(client, pipeline):
    from api.inference.detector import Detection
    # A more confident decoy box elsewhere must not be chosen over the box covering the GT.
    pipeline.detector = FakeDetector([Detection([0, 0, 40, 40], 0.99, 0, "UF"),
                                      Detection([100, 50, 200, 150], 0.6, 0, "UF")])
    files = {**_img(), "gt_mask": ("gt.png", png_bytes(gt_mask()), "image/png")}
    r = client.post("/evaluate", files=files).json()
    assert r["instance"]["box"] == [100, 50, 200, 150] and r["metrics"]["iou"] > 0.95
