import numpy as np

from api.config import QualityThresholds
from api.core.explain import (box_iou, component_counts, explain, mask_bbox, stability_score,
                              uncertain_fraction)
from api.inference.base import MaskCandidates


def _cands(logits_list, scores):
    logits = np.stack(logits_list).astype(np.float32)
    return MaskCandidates(masks=logits > 0, scores=np.array(scores, np.float32), logits=logits)


def test_sharp_mask_filling_box_is_high_quality():
    lg = np.full((100, 100), -10.0)
    lg[20:80, 20:80] = 10.0
    e = explain(_cands([lg, -lg], [0.95, 0.2]), [20, 20, 80, 80], QualityThresholds(), 0.9)
    assert e.quality == "high" and e.flags == []
    assert e.stability_score == 1.0 and e.uncertain_fraction == 0.0
    assert e.box_agreement == 1.0 and e.n_components == 1
    assert e.combined_confidence == round(0.9 * 0.95 * 1.0, 4)
    assert [c.selected for c in e.candidates] == [True, False]


def test_blurry_fragmented_mask_is_flagged():
    lg = np.full((100, 100), -0.5)
    lg[10:30, 10:30] = 0.5       # weak logits -> unstable + uncertain
    lg[60:90, 60:90] = 0.5       # second piece
    e = explain(_cands([lg], [0.55]), [0, 0, 100, 100], QualityThresholds(), 0.3)
    assert e.quality == "low"
    text = " ".join(e.flags)
    for word in ("detection confidence", "predicted IoU", "Unstable", "uncertain", "pieces"):
        assert word in text


def test_empty_mask_is_low():
    e = explain(_cands([np.full((50, 50), -5.0)], [0.9]), [0, 0, 50, 50], QualityThresholds())
    assert e.quality == "low" and e.mask_bbox is None


def test_signal_helpers():
    assert stability_score(np.array([2.0, 0.5, -0.5, -2.0])) == 1 / 3
    assert uncertain_fraction(np.array([5.0, 0.2])) == 0.5
    m = np.zeros((10, 10), bool)
    m[2:5, 3:7] = True
    assert mask_bbox(m) == [3, 2, 7, 5]
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == 50 / 150


def test_tiny_specks_are_not_counted_as_pieces():
    m = np.zeros((100, 100), bool)
    m[10:90, 10:90] = True
    m[95, 95] = m[0, 0] = True          # two 1-px specks
    assert component_counts(m) == (1, 2)
