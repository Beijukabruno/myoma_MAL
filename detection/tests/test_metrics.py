import numpy as np
import pytest

from detection import metrics as M

GT = {"a": np.array([[0, 0, 10, 10]]), "b": np.array([[20, 20, 40, 40]]), "bg": np.zeros((0, 4))}


def test_perfect_detector():
    preds = {k: (v, np.full(len(v), 0.9)) for k, v in GT.items()}
    r = M.full_report(preds, GT, {k: (100, 100) for k in GT}, n_boot=50, use_coco=False)
    assert r["AP50"] == pytest.approx(1.0) and r["AP50_95"] == pytest.approx(1.0)
    assert r["operating_point"]["F1"] == 1.0 and r["operating_point"]["FP"] == 0
    assert r["froc"]["CPM"] == 1.0
    assert r["image_level"]["sensitivity"] == 1.0 and r["image_level"]["specificity"] == 1.0
    assert r["image_level"]["AUROC"] == 1.0 and r["localisation"]["iou_mean"] == pytest.approx(1.0)


def test_false_positive_and_miss():
    preds = {"a": (np.array([[0, 0, 10, 10]]), np.array([0.9])),       # TP
             "bg": (np.array([[50, 50, 60, 60]]), np.array([0.8]))}    # FP on background; "b" missed
    m = M.match(preds, GT, 0.5)
    assert m.n_gt == 2 and m.tp.tolist() == [True, False]
    op = M.prf_at(m, 0.5)
    assert (op["TP"], op["FP"], op["FN"]) == (1, 1, 1) and op["FP_per_image"] == pytest.approx(1 / 3)
    assert M.average_precision(m) == pytest.approx(51 / 101)          # precision 1 up to recall 0.5
    il = M.image_level(preds, GT, 0.5)
    assert (il["TP"], il["FN"], il["FP"], il["TN"]) == (1, 1, 1, 0)


def test_iou_threshold_and_duplicates():
    shifted = np.array([[0, 0, 10, 10], [2, 0, 12, 10]])               # duplicate of the same GT
    preds = {"a": (shifted, np.array([0.9, 0.8]))}
    m = M.match(preds, {"a": GT["a"]}, 0.5)
    assert m.tp.tolist() == [True, False]                                # second is a duplicate FP
    assert M.match(preds, {"a": GT["a"]}, 0.95).tp.tolist() == [True, False]


def test_iou_matrix_and_auroc():
    assert M.iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(50 / 150)
    assert M.auroc(np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.5, 0.1])) == 0.75


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    gts = {f"i{k}": np.array([[0, 0, 10, 10]]) for k in range(30)}
    preds = {k: (v + rng.integers(-3, 4, size=4), np.array([rng.random()])) for k, v in gts.items()}
    ci = M.bootstrap_detection(preds, gts, 0.0, n=200)["AP50"]
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]


def test_coco_matches_own_ap_when_available():
    pytest.importorskip("pycocotools")
    preds = {k: (v, np.full(len(v), 0.9)) for k, v in GT.items()}
    assert M.coco_metrics(preds, GT, {k: (100, 100) for k in GT})["AP50"] == pytest.approx(1.0)
