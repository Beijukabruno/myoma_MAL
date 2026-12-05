---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags: [yolo, ultrasound, uterine-fibroid, medical]
datasets: [Beijuka/uterine-fibroid-ultrasound-detection-v2]
---

# Fibroid detector — v2_yolo26s_640_data

YOLO detector for uterine fibroids in ultrasound, trained on
[Beijuka/uterine-fibroid-ultrasound-detection-v2](https://huggingface.co/datasets/Beijuka/uterine-fibroid-ultrasound-detection-v2)
(dataset v2: Mendeley UF (CC BY 4.0) + UFUV (MIT)).

> Research use only. Test images come from the same hospital as training and carry burned-in
> sonographer calipers, so these scores are optimistic for caliper-free scans.

## Setup

| setting | value |
|---|---|
| base model | yolo26s.pt |
| split | data.yaml |
| image size | 640 |
| epochs (run / requested) | 85 / 150 |
| training time (min) | 22.948 |
| seed | 42 |
| operating confidence (best F1 on val) | 0.272 |
| ultralytics / torch | 8.4.227 / 2.8.0+cu129 |
| hardware | NVIDIA RTX 2000 Ada Generation |

## Headline results

Threshold-free metrics use all detections; operating-point metrics use the confidence chosen on
**validation** and applied unchanged to **test**.

| metric | val | test |
|---|---|---|
| images / GT boxes | 262 / 345 | 304 / 390 |
| AP50 | 0.732 | 0.729 |
| AP75 | 0.386 | 0.350 |
| AP50-95 | 0.393 | 0.376 |
| AP50 (95 % CI) | 0.732 [0.682, 0.779] | 0.729 [0.681, 0.777] |
| AP75 (95 % CI) | 0.386 [0.326, 0.449] | 0.350 [0.290, 0.412] |
| AP50-95 (95 % CI) | 0.393 [0.355, 0.427] | 0.376 [0.341, 0.411] |
| precision | 0.767 | 0.709 |
| recall (sensitivity) | 0.658 | 0.649 |
| F1 | 0.708 | 0.677 |
| false positives / image | 0.263 | 0.342 |
| FROC CPM | 0.760 | 0.754 |
| image-level AUROC | 0.088 | 0.518 |
| mean IoU of found fibroids | 0.700 | 0.656 |
| calibration error (ECE) | 0.028 | 0.025 |

![Test curves](test_curves.png)

## Test set in detail

### Detection counts at confidence 0.272

|  | count |
|---|---|
| true positives (fibroids found) | 253 |
| false negatives (missed) | 137 |
| false positives (extra boxes) | 104 |
| images | 304 |

### AP at each IoU threshold

| IoU | AP |
|---|---|
| 0.50 | 0.729 |
| 0.55 | 0.665 |
| 0.60 | 0.604 |
| 0.65 | 0.538 |
| 0.70 | 0.466 |
| 0.75 | 0.350 |
| 0.80 | 0.225 |
| 0.85 | 0.121 |
| 0.90 | 0.049 |
| 0.95 | 0.013 |

Duplicate annotations in the dataset agree at IoU 0.92–0.95, so thresholds above ~0.9 exceed label precision.

### COCO metrics (pycocotools)

| metric | value |
|---|---|
| AP50_95 | 0.376 |
| AP50 | 0.729 |
| AP75 | 0.350 |
| AP_small | 0.415 |
| AP_medium | 0.537 |
| AP_large | 0.319 |
| AR1 | 0.350 |
| AR10 | 0.535 |
| AR100 | 0.560 |
| AR_small | 0.480 |
| AR_medium | 0.614 |
| AR_large | 0.548 |

### FROC — sensitivity vs false positives per image

| FP / image | sensitivity |
|---|---|
| 0.125 | 0.505 |
| 0.25 | 0.585 |
| 0.5 | 0.705 |
| 1 | 0.764 |
| 2 | 0.854 |
| 4 | 0.913 |
| 8 | 0.951 |

CPM (mean of the above): **0.754**

### Image level ("is there a fibroid?")

| metric | value |
|---|---|
| positives | 302 |
| negatives | 2 |
| AUROC | 0.518 |
| sensitivity | 0.921 |
| specificity | 0.500 |
| TP | 278 |
| FN | 24 |
| FP | 1 |
| TN | 1 |

Specificity rests on only 2 background image(s); treat it as indicative.

### Localisation of found fibroids

| metric | value |
|---|---|
| matched_gt | 328 |
| iou_mean | 0.656 |
| iou_median | 0.741 |
| iou_ge_0.5 | 0.771 |
| iou_ge_0.75 | 0.479 |
| centre_error_rel_mean | 0.130 |

### Calibration

ECE **0.025** (0 = confidences match observed accuracy).

| confidence bin | detections | mean confidence | fraction correct |
|---|---|---|---|
| 0.0–0.1 | 3688 | 0.011 | 0.023 |
| 0.1–0.2 | 145 | 0.147 | 0.145 |
| 0.2–0.3 | 84 | 0.252 | 0.369 |
| 0.3–0.4 | 87 | 0.348 | 0.471 |
| 0.4–0.5 | 46 | 0.446 | 0.587 |
| 0.5–0.6 | 35 | 0.544 | 0.657 |
| 0.6–0.7 | 32 | 0.651 | 0.844 |
| 0.7–0.8 | 91 | 0.751 | 0.967 |
| 0.8–0.9 | 36 | 0.828 | 0.972 |

### By source

| group | images | GT boxes | AP50 | precision | recall | F1 | FP / image |
|---|---|---|---|---|---|---|---|
| mendeley | 134 | 132 | 0.968 | 0.970 | 0.977 | 0.974 | 0.030 |
| ufuv | 170 | 258 | 0.490 | 0.554 | 0.481 | 0.515 | 0.588 |

### By largest box size

| group | images | GT boxes | AP50 | precision | recall | F1 | FP / image |
|---|---|---|---|---|---|---|---|
| background | 2 | 0 | – | 0.000 | 0.000 | 0.000 | 0.500 |
| large | 228 | 316 | 0.645 | 0.646 | 0.573 | 0.607 | 0.434 |
| medium | 69 | 69 | 0.963 | 0.944 | 0.971 | 0.957 | 0.058 |
| small | 5 | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

## Ultralytics validator (reference)

Ultralytics uses its own interpolation and up to 300 detections per image, so its mAP differs slightly
from the COCO-definition numbers above.

| metric | val | test |
|---|---|---|
| precision | 0.744 | 0.709 |
| recall | 0.687 | 0.630 |
| mAP50 | 0.747 | 0.726 |
| mAP75 | 0.378 | 0.365 |
| mAP50-95 | 0.396 | 0.375 |

## Speed

| stage | ms / image |
|---|---|
| preprocess | 0.904 |
| inference | 4.568 |
| postprocess | 0.424 |

Hardware: NVIDIA RTX 2000 Ada Generation.

### Training curves

![Training curves](training_curves.png)

### Confusion matrix (Ultralytics)

![Confusion matrix (Ultralytics)](confusion_matrix_normalized.png)

### PR curve (Ultralytics)

![PR curve (Ultralytics)](BoxPR_curve.png)

## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("<this-repo>", "model.pt"))
results = model("ultrasound.png", imgsz=640, conf=0.272)
```

In the Myoma MAL API: `MAL_DETECTOR_WEIGHTS=hf://<this-repo>/model.pt` (imgsz and confidence are read
from `deploy.json`).

## Per-source test results

| metric | test · mendeley | test · ufuv |
|---|---|---|
| AP50 | 0.968 | 0.490 |
| AP75 | 0.696 | 0.096 |
| AP50-95 | 0.613 | 0.183 |
| precision | 0.970 | 0.554 |
| recall (sensitivity) | 0.977 | 0.481 |
| F1 | 0.974 | 0.515 |
| FP / image | 0.030 | 0.588 |
| FROC CPM | 0.985 | 0.560 |
| TP mean IoU | 0.822 | 0.548 |

## Comparison with the v1 detector (Mendeley only)

| test set | model | AP50 | AP50-95 | precision | recall | F1 | FP / image |
|---|---|---|---|---|---|---|---|
| all | v1 (Mendeley only) | 0.461 | 0.241 | 0.887 | 0.344 | 0.495 | 0.056 |
| all | v2 (v2_yolo26s_640_data) | 0.729 | 0.376 | 0.709 | 0.649 | 0.677 | 0.342 |
| mendeley | v1 (Mendeley only) | 0.978 | 0.589 | 0.962 | 0.955 | 0.958 | 0.037 |
| mendeley | v2 (v2_yolo26s_640_data) | 0.968 | 0.613 | 0.970 | 0.977 | 0.974 | 0.030 |
| ufuv | v1 (Mendeley only) | 0.093 | 0.025 | 0.400 | 0.031 | 0.058 | 0.071 |
| ufuv | v2 (v2_yolo26s_640_data) | 0.490 | 0.183 | 0.554 | 0.481 | 0.515 | 0.588 |
