# Myoma MAL — model-assisted labelling of uterine fibroids in ultrasound

This repository holds the code, data tables, notebooks and results for **model-assisted labelling (MAL)**
of uterine myomas (fibroids) in ultrasound images:

1. **Detect** — a YOLO model draws a box around each fibroid.
2. **Segment** — the box is the prompt for a Segment Anything model (SAM-family), which returns a mask.
3. **Explain and review** — every mask comes with confidence and quality signals, so clinicians correct
   the uncertain pre-labels first (e.g. in Labelbox).

```mermaid
flowchart LR
    I[Ultrasound image] --> D[YOLO26s detector<br/>Beijuka/uterine-fibroid-yolo]
    D -->|boxes + confidence| S[SAM2.1-Tiny<br/>box-prompted segmentation]
    S --> E[Explainability<br/>scores · quality · flags]
    E --> O[Pre-labels: masks, polygons,<br/>overlay, JSON]
    O --> R[Clinician review]
```

---

## Current state at a glance

| Component | Status | Where |
|---|---|---|
| Detector | **YOLO26s**, test AP50 **0.978** (Mendeley UF test split) | [HF model](https://huggingface.co/Beijuka/uterine-fibroid-yolo) · [report](results/detector/yolo26s_640_data/REPORT.md) |
| Segmenter | **SAM2.1-Tiny**, best SAM variant (IoU 0.620 on Lydia-37) | [`sam_toolkit/`](sam_toolkit/) · [`results/sam_predictions/`](results/sam_predictions/) |
| Inference API | FastAPI + Docker; detector → SAM → explainability | [`api/`](api/README.md) |
| Training dataset v1 | Mendeley UF: 871 images, pseudonymised, patient-level split (public, CC BY 4.0) | [HF dataset](https://huggingface.co/datasets/Beijuka/uterine-fibroid-ultrasound-yolo) · [`detection/`](detection/README.md) |
| **Training dataset v2** | **Mendeley UF + UFUV**: 1,871 images, 2,452 boxes, split by patient / video | [HF dataset](https://huggingface.co/datasets/Beijuka/uterine-fibroid-ultrasound-detection-v2) · [audit](detection/sources/AUDIT.md) |
| End-to-end evaluation | Deployed pipeline on the test split | [report](results/pipeline/yolo26s_640_data__sam2.1_tiny__test/REPORT.md) |

---

## Quick start: run the pipeline

```bash
git clone https://github.com/Beijukabruno/myoma_MAL.git && cd myoma_MAL
api/scripts/download_checkpoints.sh     # SAM ViT-B + SAM2.1 checkpoints (≈ 850 MB) into weights/
docker compose up -d --build            # the detector is downloaded from the Hub on first start
```

Open <http://localhost:8000/docs> and try **POST /label/overlay** with an ultrasound image
(e.g. `sam_toolkit/test_images/uf_76_img.png`). Every endpoint is described in [api/README.md](api/README.md).

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/label -F image=@sam_toolkit/test_images/uf_76_img.png | python3 -m json.tool
```

---

## Repository layout

```text
myoma_MAL/
├── api/                       FastAPI service: detector → SAM → explainability (Docker)
├── detection/                 Detector workstream: dataset prep, metrics, reports, publishing, API evaluation
├── sam_toolkit/               Vendored SAM / SAM2 / SAMUS / MedSAM / SAMed code + shared utilities
│   └── utils/box_prompt_eval.py   One evaluation loop for every SAM variant
├── data/                      Annotation and evaluation tables (no images)
│   ├── uf_mendeley/           Mendeley UF dataset: cleaned, pseudonymised, patient-level split
│   ├── fibroid_v2/            Dataset v2 tables (Mendeley + UFUV boxes, splits, UFUV frame list)
│   ├── open_uf/               Same open dataset, earlier one-row-per-image CSV
│   ├── local_myoma/           Locally labelled myoma boxes + train/test split
│   ├── mixed/                 Open + local mixed split, YOLOv8 test predictions
│   ├── yolo_box_evals/        YOLOv8/v11 boxes vs ground truth per dataset (SAM prompt inputs)
│   ├── external/              git-ignored — raw downloads and the built YOLO dataset
│   └── private/               ⚠ git-ignored — patient-identifying data lives here only
├── notebooks/                 Notebooks, numbered in project order (see below)
├── results/
│   ├── detector/              One folder per detector training run (REPORT.md, metrics, plots)
│   ├── pipeline/              Deployed-API evaluations (detector + SAM)
│   ├── sam_predictions/       Per-image IoU/Dice/Hausdorff per SAM variant (Lydia-37)
│   └── mal_paper_results.xlsx Summary table for the paper
├── weights/                   Small weights (SAMed LoRA, legacy YOLOv8); large checkpoints are downloaded
└── docker-compose.yml         Runs the API
```

Each main folder has its own README: [api](api/README.md) · [detection](detection/README.md) ·
[sam_toolkit](sam_toolkit/README.md).

---

## Data

| Dataset | Images | Labels | Location |
|---|---|---|---|
| **Mendeley UF** — Yang, T. (2023), DOI [10.17632/n2zcmcypgb.2](https://doi.org/10.17632/n2zcmcypgb.2), CC BY 4.0 | 871 (788 patients) | 863 boxes, 1 class | tables in `data/uf_mendeley/`; YOLO dataset on the [Hub](https://huggingface.co/datasets/Beijuka/uterine-fibroid-ultrasound-yolo) |
| Local myoma (Lydia) | 61 train / 37 test | boxes (+ masks for the SAM benchmark) | tables in `data/local_myoma/`; images on Google Drive |
| **UFUV** — Xu et al., MICCAI 2024 ([HF](https://huggingface.co/datasets/huihuixu/uterine_fibroid_ultrasound_video_segmentation)), MIT | 1,000 frames used (100 videos) | 1,589 boxes from sonographer masks | labels in `data/fibroid_v2/`; images fetched by `build_ufuv.py` |
| Mixed (open + local) | see CSVs | boxes | `data/mixed/` |

Key facts about the Mendeley dataset (full analysis in
[`notebooks/04_detector/01_uf_mendeley_eda.ipynb`](notebooks/04_detector/01_uf_mendeley_eda.ipynb)):
- The source XML holds **patient names**; they are replaced by random IDs, and the map is kept only in
  `data/private/`.
- 69 patients have several images and 3 images are exact duplicates. The **patient-level split**
  (605 / 132 / 134) keeps each patient in one split; the authors' original split puts 12 test images'
  patients in train.
- Boxes sit on **burned-in sonographer calipers**, a shortcut a detector can learn (see limitations).

**Dataset v2 and the source audit.** Every public "uterine fibroid" detection set was audited and scored
([`detection/sources/AUDIT.md`](detection/sources/AUDIT.md)). Five Roboflow projects turned out to be
re-uploads of the Mendeley images (870 of their 1,428 distinct images) with re-drawn or image-level boxes —
including the set a 2026 paper used as an "independent" benchmark. Another is hysteroscopy, not ultrasound,
and another exposes patient names. Only **UFUV** passed: 100 transvaginal videos with sonographer masks, no
calipers, MIT licence. Dataset v2 = Mendeley + UFUV, split by patient / video
([EDA](notebooks/05_detector_v2/01_dataset_v2_eda.ipynb)).

---

## Results

### Detector — YOLO26s on the Mendeley UF test split (134 images, 132 fibroids)

| AP50 (95 % CI) | AP75 | AP50-95 | Precision | Recall | F1 | FP / image | FROC sens @ 1 FP/img |
|---|---|---|---|---|---|---|---|
| 0.978 [0.954, 0.997] | 0.689 | 0.589 | 0.962 | 0.955 | 0.958 | 0.037 | 0.992 |

Trained for 44 epochs (best at 14) in 4.4 min on an RTX PRO 4000; confidence threshold 0.37 chosen on
validation. Full breakdown: [`results/detector/yolo26s_640_data/REPORT.md`](results/detector/yolo26s_640_data/REPORT.md).

### v1 detector on caliper-free scans (UFUV test, 17 videos)

| Test set | AP50 | Recall | Note |
|---|---|---|---|
| Mendeley test | 0.978 | 0.955 | same hospital, calipers |
| **UFUV test** | **0.093** | **0.031** | transvaginal, no calipers — the v1 detector does not transfer |

This motivates dataset v2; train it with
[`notebooks/05_detector_v2/02_yolo_detector_training_v2.ipynb`](notebooks/05_detector_v2/02_yolo_detector_training_v2.ipynb),
which reports per-source results and this comparison automatically.

### SAM variants — box-prompted segmentation on Lydia-37 (YOLOv8 boxes)

| Model | Mean IoU | Notes |
|---|---|---|
| **SAM2.1 Hiera-Tiny** | **0.620** | default segmenter |
| SAM ViT-B | 0.617 | |
| SAM ViT-H | 0.601 | |
| SAMUS | 0.547 | |
| SAM2.1 Hiera-Base+ | 0.527 | suspect: the benchmark loop called the SAMUS predictor; re-run pending |
| MedSAM / SAMed | — | MedSAM not yet benchmarked; SAMed weights are CT-organ LoRA (unsupported) |

### Deployed pipeline — YOLO26s → SAM2.1-Tiny through the API (test split)

| Fibroids found | Missed | Wrong boxes | Detection AP50 | SAM predicted IoU | Latency (CPU) |
|---|---|---|---|---|---|
| 126 / 132 (95.5 %) | 6 | 3 | 0.974 | 0.784 | ≈ 2.1 s / image |

Report: [`results/pipeline/yolo26s_640_data__sam2.1_tiny__test/REPORT.md`](results/pipeline/yolo26s_640_data__sam2.1_tiny__test/REPORT.md).

### Known limitations

- **Domain shift.** The v1 YOLO26s detector was trained on one hospital's images with calipers. It found
  nothing on the caliper-free local sample `uf_76`, and only 3 % of fibroids in the UFUV test videos.
  Dataset v2 adds caliper-free data; evaluate the v2 model per source and on local data before relying on it.
  Switch back any time with `MAL_DETECTOR_WEIGHTS=yolo/mixed_data_yolov8.pt`.
- **Quality levels describe the mask, not detection correctness.** On the test split the 3 wrong boxes
  were not flagged more often than correct ones; the flag thresholds are uncalibrated starting values.
- The paper table (`results/mal_paper_results.xlsx`) labels the ViT-H score as ViT-B and differs slightly
  from `results/sam_predictions/`; reconcile before publication.

---

## Notebooks

| Folder | Notebook | Purpose |
|---|---|---|
| `01_yolo_detection` | `01_local_yolov8_training` | First YOLOv8 on local data |
| | `02_open_uf_prep_and_yolo` | Open UF data: VOC → CSV, EDA, YOLO training |
| | `03_mixed_data_yolov8_training` | YOLOv8 on open + local data (legacy API detector) |
| | `04_yolo_v8_v11_review` | YOLOv8 vs v11 review |
| `02_mal_pipeline` | `01_yolo_sam_mal_pipeline` | End-to-end YOLO → SAM pipeline |
| | `02_labelbox_prelabel_upload` | Upload masks to Labelbox as pre-labels |
| | `03_weak_supervision_sam` | SAM from YOLO boxes vs existing masks |
| | `04_open_uf_sam_yolo_experiments` | SAM (ViT-H) with YOLO boxes on open data |
| | `05_open_data_selection` | Choosing open-data images by IoU |
| `03_sam_benchmark` | `01_sam_variants_eval_local` | SAM / SAM2 / SAMUS on local data |
| | `02_sam_variants_eval_mixed` | Same on the mixed dataset |
| | `03_sam_variants_single_image_checks` | Single-image checks per variant |
| | `04_sam_box_prompt_demo` | Interactive box-prompt demo |
| | `05_sam_variants_first_checks` | First SAM2 / AutoSAMUS checks on one image (early draft of `03`) |
| | `archive/` | Original `SAM_evals.ipynb` and `mixed_data_sam_evals.py` (Colab export) kept as-is for reference |
| `04_detector` | `01_uf_mendeley_eda` | Mendeley dataset EDA, privacy and leakage audit |
| | `02_yolo_detector_training` | YOLO26 training + full evaluation on dataset v1 (Colab-ready) |
| `05_detector_v2` | `01_dataset_v2_eda` | Source audit summary + EDA of dataset v2 (Mendeley + UFUV) |
| | `02_yolo_detector_training_v2` | Training on dataset v2, per-source results, comparison with v1 |

Notebooks in `01`–`03` were written for Google Colab and read data from Google Drive.

---

## Common tasks

| Task | Command / place |
|---|---|
| Run the API | `docker compose up -d --build` → <http://localhost:8000/docs> |
| Use the legacy detector | `MAL_DETECTOR_WEIGHTS=yolo/mixed_data_yolov8.pt docker compose up -d` |
| API tests | `docker compose run --rm --no-deps mal-api pytest -q api/tests` |
| Rebuild the datasets | `python -m detection.prepare_uf_mendeley` (v1), then `python -m detection.prepare_dataset_v2` (v2) |
| Train a detector | `notebooks/05_detector_v2/02_yolo_detector_training_v2.ipynb` (GPU; dataset v2) |
| Publish a trained run | `python -m detection.publish_model results/detector/<run> --repo Beijuka/uterine-fibroid-yolo` |
| Evaluate the deployed pipeline | `python -m detection.evaluate_api --split test` |
| Detection tests | `docker build -f detection/Dockerfile -t myoma-detector .` then `docker run --rm -v "$PWD":/work -w /work myoma-detector python -m pytest -q detection/tests` |

---

## Personal data

Never commit patient-identifying data. Put it under `data/private/` (git-ignored). The raw Mendeley XML
contains patient names and must not be published; `detection/publish_hf.py` refuses to upload any file
that contains a name from the private map.

## Licences and citation

- Mendeley UF dataset: CC BY 4.0 — cite Yang, T. (2023), *uterine fibroid ultrasound images*, Mendeley Data,
  DOI 10.17632/n2zcmcypgb.2.
- UFUV: MIT — cite Xu et al., *LGRNet: Local-Global Reciprocal Network for Uterine Fibroid Segmentation in
  Ultrasound Videos*, MICCAI 2024. UFUV images are not redistributed; dataset v2 fetches them from the source.
- Ultralytics YOLO: AGPL-3.0. Vendored SAM-family code keeps its upstream licences (`sam_toolkit/models/LICENSE`).
- Outputs are pre-labels for clinician review, for research use only — not diagnoses.
