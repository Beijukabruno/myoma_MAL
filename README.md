# Myoma MAL

Model-assisted labelling (MAL) of uterine myomas (fibroids) in ultrasound:
YOLO detects a box → a SAM variant segments it → masks become pre-labels for clinicians.

> Interim README after the repo restructure. A full README follows.

## Repository layout

```text
myoma_MAL/
├── data/                      Annotation and evaluation CSVs (no images)
│   ├── open_uf/               Open uterine-fibroid dataset boxes
│   ├── local_myoma/           Locally labelled myoma boxes + train/test split
│   ├── mixed/                 Open + local mixed split, YOLOv8 test predictions
│   ├── yolo_box_evals/        YOLOv8/v11 boxes vs GT per dataset (SAM prompt inputs)
│   └── private/               ⚠ git-ignored — personal/patient data lives here only
├── notebooks/                 Colab notebooks, numbered in project order
│   ├── 01_yolo_detection/
│   ├── 02_mal_pipeline/
│   └── 03_sam_benchmark/
├── results/
│   ├── sam_predictions/       Per-image IoU/Dice/Hausdorff per SAM variant (Lydia-37 test set)
│   └── mal_paper_results.xlsx Summary table for the paper
├── sam_toolkit/               Vendored SAM / SAM2 / SAMUS / MedSAM / SAMed code + shared utils
│   └── utils/box_prompt_eval.py   One evaluation loop for every SAM variant
└── weights/
    ├── samed/samed_lora.pth
    └── yolo/mixed_data_yolov8.pt
```

## Personal data

Never commit patient-identifying data. Put it in `data/private/`, which is ignored by git
(see `.gitignore`).
