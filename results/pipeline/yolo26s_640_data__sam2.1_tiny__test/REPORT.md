# Deployed pipeline evaluation — test split

**Detector:** `yolo26s_640_data` (`hf://Beijuka/uterine-fibroid-yolo/model.pt`, confidence 0.370) ·
**Segmenter:** `sam2.1_tiny` · 134 images, 132 fibroids.
Measured through the running API (`/detect`, `/label`).

## Detection (threshold-free, from `/detect` at confidence 0.001)

| metric | value |
|---|---|
| AP50 (95 % CI) | 0.974 [0.946, 0.998] |
| AP75 | 0.684 |
| AP50-95 | 0.587 |
| FROC CPM | 0.985 |
| sensitivity @ 1 FP/image | 0.985 |
| precision / recall / F1 at 0.370 | 0.977 / 0.955 / 0.966 |

## What a user gets from `/label` (API defaults)

| outcome | count |
|---|---|
| fibroids found (box IoU ≥ 0.5) | 126 of 132 (95.5%) |
| fibroids missed | 6 |
| boxes returned / wrong boxes | 129 / 3 |
| SAM predicted IoU (mean) | 0.784 |
| SAM mask stability (mean) | 0.781 |
| mask bounding box vs GT box IoU (correct instances) | 0.686 |

## Does the quality level track correctness?

| quality | correct boxes | wrong boxes | share correct |
|---|---|---|---|
| high | 18 | 1 | 94.7% |
| review | 68 | 2 | 97.1% |
| low | 40 | 0 | 100.0% |

AUROC of `combined_confidence` for separating correct from wrong boxes:
**0.444** (0.5 = no signal; needs both correct and wrong boxes).

## Latency (ms per image, this machine)

| stage | mean | p95 |
|---|---|---|
| wall_ms | 2055 | 2506 |
| detect | 121 | 161 |
| load_model | 0 | 0 |
| segment | 1906 | 2336 |
| explain | 15 | 19 |
| total | 2042 | 2495 |

> No ground-truth masks exist for this dataset, so SAM mask accuracy is not scored here; the
> mask-box agreement above is a sanity check only. Use `/evaluate` with real masks for Dice/IoU.
