---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags: [yolo, ultrasound, uterine-fibroid, medical]
datasets: [Beijuka/uterine-fibroid-ultrasound-yolo]
---

# Fibroid detector — yolo26s_640_data

YOLO detector for uterine fibroids in ultrasound, trained on
[Beijuka/uterine-fibroid-ultrasound-yolo](https://huggingface.co/datasets/Beijuka/uterine-fibroid-ultrasound-yolo)
(source: Yang 2023, Mendeley Data, DOI 10.17632/n2zcmcypgb.2, CC BY 4.0).

> Research use only. Test images come from the same hospital as training and carry burned-in
> sonographer calipers, so these scores are optimistic for caliper-free scans.

## Setup

| setting | value |
|---|---|
| base model | yolo26s.pt |
| split | data.yaml |
| image size | 640 |
| epochs (run / requested) | 44 / 150 |
| training time (min) | 4.407 |
| seed | 42 |
| operating confidence (best F1 on val) | 0.370 |
| ultralytics / torch | 8.4.227 / 2.8.0+cu129 |
| hardware | NVIDIA RTX PRO 4000 Blackwell |

## Headline results

Threshold-free metrics use all detections; operating-point metrics use the confidence chosen on
**validation** and applied unchanged to **test**.

| metric | val | test |
|---|---|---|
| images / GT boxes | 132 / 131 | 134 / 132 |
| AP50 | 0.977 | 0.978 |
| AP75 | 0.648 | 0.689 |
| AP50-95 | 0.591 | 0.589 |
| AP50 (95 % CI) | 0.977 [0.952, 1.000] | 0.978 [0.954, 0.997] |
| AP75 (95 % CI) | 0.648 [0.542, 0.758] | 0.689 [0.589, 0.785] |
| AP50-95 (95 % CI) | 0.591 [0.549, 0.634] | 0.589 [0.557, 0.636] |
| precision | 0.985 | 0.962 |
| recall (sensitivity) | 0.977 | 0.955 |
| F1 | 0.981 | 0.958 |
| false positives / image | 0.015 | 0.037 |
| FROC CPM | 0.988 | 0.987 |
| image-level AUROC | 0.252 | 0.708 |
| mean IoU of found fibroids | 0.818 | 0.812 |
| calibration error (ECE) | 0.063 | 0.060 |

![Test curves](test_curves.png)

## Test set in detail

### Detection counts at confidence 0.370

|  | count |
|---|---|
| true positives (fibroids found) | 126 |
| false negatives (missed) | 6 |
| false positives (extra boxes) | 5 |
| images | 134 |

### AP at each IoU threshold

| IoU | AP |
|---|---|
| 0.50 | 0.978 |
| 0.55 | 0.940 |
| 0.60 | 0.888 |
| 0.65 | 0.836 |
| 0.70 | 0.804 |
| 0.75 | 0.689 |
| 0.80 | 0.485 |
| 0.85 | 0.222 |
| 0.90 | 0.050 |
| 0.95 | 0.002 |

Duplicate annotations in the dataset agree at IoU 0.92–0.95, so thresholds above ~0.9 exceed label precision.

### COCO metrics (pycocotools)

| metric | value |
|---|---|
| AP50_95 | 0.589 |
| AP50 | 0.978 |
| AP75 | 0.689 |
| AP_small | 0.457 |
| AP_medium | 0.565 |
| AP_large | 0.653 |
| AR1 | 0.654 |
| AR10 | 0.664 |
| AR100 | 0.667 |
| AR_small | 0.460 |
| AR_medium | 0.646 |
| AR_large | 0.708 |

### FROC — sensitivity vs false positives per image

| FP / image | sensitivity |
|---|---|
| 0.125 | 0.970 |
| 0.25 | 0.985 |
| 0.5 | 0.985 |
| 1 | 0.992 |
| 2 | 0.992 |
| 4 | 0.992 |
| 8 | 0.992 |

CPM (mean of the above): **0.987**

### Image level ("is there a fibroid?")

| metric | value |
|---|---|
| positives | 132 |
| negatives | 2 |
| AUROC | 0.708 |
| sensitivity | 0.955 |
| specificity | 0.000 |
| TP | 126 |
| FN | 6 |
| FP | 2 |
| TN | 0 |

Specificity rests on only 2 background image(s); treat it as indicative.

### Localisation of found fibroids

| metric | value |
|---|---|
| matched_gt | 126 |
| iou_mean | 0.812 |
| iou_median | 0.825 |
| iou_ge_0.5 | 1.000 |
| iou_ge_0.75 | 0.810 |
| centre_error_rel_mean | 0.037 |

### Calibration

ECE **0.060** (0 = confidences match observed accuracy).

| confidence bin | detections | mean confidence | fraction correct |
|---|---|---|---|
| 0.0–0.1 | 478 | 0.008 | 0.006 |
| 0.1–0.2 | 6 | 0.156 | 0.000 |
| 0.2–0.3 | 9 | 0.259 | 0.222 |
| 0.3–0.4 | 2 | 0.351 | 0.000 |
| 0.4–0.5 | 2 | 0.428 | 0.000 |
| 0.5–0.6 | 7 | 0.544 | 1.000 |
| 0.6–0.7 | 25 | 0.667 | 0.960 |
| 0.7–0.8 | 90 | 0.745 | 0.989 |
| 0.8–0.9 | 6 | 0.811 | 1.000 |

### By largest box size

| group | images | GT boxes | AP50 | precision | recall | F1 | FP / image |
|---|---|---|---|---|---|---|---|
| background | 2 | 0 | – | 0.000 | 0.000 | 0.000 | 1.000 |
| large | 59 | 59 | 0.993 | 0.949 | 0.949 | 0.949 | 0.051 |
| medium | 68 | 68 | 0.976 | 1.000 | 0.971 | 0.985 | 0.000 |
| small | 5 | 5 | 1.000 | 1.000 | 0.800 | 0.889 | 0.000 |

### By resolution

| group | images | GT boxes | AP50 | precision | recall | F1 | FP / image |
|---|---|---|---|---|---|---|---|
| 1024x768 | 126 | 124 | 0.988 | 0.960 | 0.960 | 0.960 | 0.040 |
| other | 8 | 8 | 0.871 | 1.000 | 0.875 | 0.933 | 0.000 |

## Ultralytics validator (reference)

Ultralytics uses its own interpolation and up to 300 detections per image, so its mAP differs slightly
from the COCO-definition numbers above.

| metric | val | test |
|---|---|---|
| precision | 0.985 | 0.981 |
| recall | 0.975 | 0.955 |
| mAP50 | 0.977 | 0.975 |
| mAP75 | 0.631 | 0.698 |
| mAP50-95 | 0.593 | 0.591 |

## Speed

| stage | ms / image |
|---|---|
| preprocess | 1.243 |
| inference | 2.100 |
| postprocess | 0.589 |

Hardware: NVIDIA RTX PRO 4000 Blackwell.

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
results = model("ultrasound.png", imgsz=640, conf=0.370)
```

In the Myoma MAL API: `MAL_DETECTOR_WEIGHTS=hf://<this-repo>/model.pt` (imgsz and confidence are read
from `deploy.json`).
