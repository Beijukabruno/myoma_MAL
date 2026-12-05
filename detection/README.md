# Detector workstream

Everything needed to turn the public **uterine fibroid ultrasound** dataset into a clean YOLO dataset,
host it, and train / evaluate a YOLO fibroid detector with a full metric suite.

```mermaid
flowchart LR
    A[Mendeley RAR archives<br/>871 images + VOC XML] -->|bsdtar| B[data/external/.../raw<br/>git-ignored]
    B --> C[prepare_uf_mendeley.py<br/>pseudonymise · dedupe · patient split]
    C --> D[data/uf_mendeley/*.csv<br/>tracked, no names]
    C --> E[data/external/.../yolo<br/>YOLO dataset + card]
    C -.-> P[data/private/<br/>name → ID map]
    E -->|publish_hf.py<br/>privacy check| H[(Hugging Face<br/>dataset repo)]
    D --> N1[01_uf_mendeley_eda.ipynb]
    H --> N2[02_yolo_detector_training.ipynb<br/>Colab / GPU / local]
    E --> N2
    N2 --> R[results/detector/&lt;run&gt;/metrics.json]
```

## Dataset v2 — Mendeley UF + UFUV (current)

A source audit of every public "uterine fibroid" detection set ([`sources/AUDIT.md`](sources/AUDIT.md),
scores in [`sources/registry.yaml`](sources/registry.yaml)) found only one new, trustworthy source:
**UFUV** (MICCAI 2024, 100 transvaginal videos, sonographer masks, MIT). The Roboflow sets are mostly
Mendeley re-uploads with worse labels, one is not ultrasound, one exposes patient names.

| | Mendeley | UFUV | Total |
|---|---|---|---|
| images | 871 | 1,000 frames (every 5th of 5,000) | 1,871 |
| boxes | 863 | 1,589 (from masks) | 2,452 |
| independent units | 788 patients | 100 videos | |
| train / val / test images | 605 / 132 / 134 | 700 / 130 / 170 | 1,305 / 262 / 304 |

- Hosted: [Beijuka/uterine-fibroid-ultrasound-detection-v2](https://huggingface.co/datasets/Beijuka/uterine-fibroid-ultrasound-detection-v2)
  — Mendeley images + all labels + `build_ufuv.py`. **UFUV images are not redistributed**: the script
  downloads them from the authors' repo (pinned revision, SHA-256 checked).
- Why it matters: the v1 detector (Mendeley only) reaches AP50 0.978 on Mendeley test but only
  **0.093 (recall 0.03)** on the UFUV test videos — it does not transfer to caliper-free scans.

```bash
# Build (needs the v1 inputs below + UFUV extracted to data/external/ufuv/uterine)
python -m detection.prepare_dataset_v2
# Publish (dry run first)
python -m detection.publish_hf --repo Beijuka/uterine-fibroid-ultrasound-detection-v2 \
  --folder data/external/fibroid_v2/yolo --exclude "images/*/ufuv_*" --dry-run
```

Notebooks: [`05_detector_v2/01_dataset_v2_eda.ipynb`](../notebooks/05_detector_v2/01_dataset_v2_eda.ipynb) ·
[`05_detector_v2/02_yolo_detector_training_v2.ipynb`](../notebooks/05_detector_v2/02_yolo_detector_training_v2.ipynb)
(per-source results + comparison with v1; publish the run to e.g. `Beijuka/uterine-fibroid-yolo-v2`).

## Source dataset (v1: Mendeley UF)

Yang, T. (2023). *uterine fibroid ultrasound images* (v2). Mendeley Data.
DOI [10.17632/n2zcmcypgb.2](https://doi.org/10.17632/n2zcmcypgb.2) · **CC BY 4.0** (attribution required).

This is the same image set as the project's earlier `data/open_uf/` CSV.

| | |
|---|---|
| Images | 871 JPEGs (94 % at 1024×768; 16 resolutions) |
| Boxes | 863, single class `肌瘤` → `fibroid` |
| Background images | 9 |
| Patients | 788 (69 with several images) |
| Near-duplicates | 7 pairs (3 exact), all within one patient |
| Box size | median 91×77 px (0.9 % of image); COCO small / medium / large = 34 / 464 / 365 |

**Privacy:** the source XML `<folder>`/`<path>` fields contain patient names. They are replaced by
random IDs; the mapping lives only in the git-ignored `data/private/`. Never publish the raw XML.

**Shortcut risk:** the boxes sit on burned-in sonographer calipers. Scores on this dataset are
optimistic for caliper-free scans; also evaluate on local data.

## Reproduce

```bash
# 1. Extract the three RARs (they are RAR v4; no RAR tool needed on the host)
mkdir -p data/external/uf_mendeley_v2/raw
docker run --rm -v "$PWD/uterine fibroid ultrasound images":/src:ro \
  -v "$PWD/data/external/uf_mendeley_v2":/out alpine:3.20 sh -c '
  apk add -q libarchive-tools && cd /out/raw && bsdtar -xf /src/Annotations.rar && bsdtar -xf /src/JPEGImages.rar &&
  mkdir -p /out/authors_code && cd /out/authors_code &&
  bsdtar -xf "/src/YOLOv3&Efficientnet Code.rar" "YOLOv3&Efficientnet Code/VOCdevkit/VOC2007/ImageSets/Main/*"'

# 2. Build the clean tables and the YOLO dataset (deterministic, seed 42)
python -m detection.prepare_uf_mendeley

# 3. Publish (private by default; refuses if any patient name is found)
python -m detection.publish_hf --repo Beijuka/uterine-fibroid-ultrasound-yolo --public   # as published
```

## Splits

| file | split | images (train / val / test) |
|---|---|---|
| `data.yaml` | **patient-level**, grouped by patient + near-duplicates, stratified by box size | 605 / 132 / 134 |
| `data_authors.yaml` | authors' original image-level split (12 test images share a patient with train) | 704 / 79 / 88 |

## Train

Open [`notebooks/04_detector/02_yolo_detector_training.ipynb`](../notebooks/04_detector/02_yolo_detector_training.ipynb):
- **Colab:** add `HF_TOKEN` (and `GITHUB_TOKEN` while this repo is private) as secrets, pick a GPU runtime, *Run all*.
- **Local Docker (CPU):**
  ```bash
  docker build -f detection/Dockerfile -t myoma-detector .
  docker run --rm --shm-size=2g -v "$PWD":/work -w /work/notebooks/04_detector myoma-detector \
    jupyter nbconvert --to notebook --execute --inplace 02_yolo_detector_training.ipynb
  ```
  Set `SMOKE_TEST=1` for a 1-minute end-to-end check.

Each run writes `results/detector/<run>/` with `metrics.json`, `REPORT.md` (full test-results breakdown),
plots and `model.pt` (git-ignored). Publish weights + report (as model card) + `deploy.json` with:

```bash
python -m detection.publish_model results/detector/<run> --repo Beijuka/uterine-fibroid-yolo   # add --public if wanted
```

or set `PUSH_MODEL_TO_HUB` in the notebook. The API then uses it with
`MAL_DETECTOR_WEIGHTS=hf://Beijuka/uterine-fibroid-yolo/model.pt` (see `api/README.md`).

Default model is **YOLO26** (`yolo26s.pt`). **YOLO27 is announced but not released**; when it ships,
upgrade `ultralytics` and set `MODEL = "yolo27s.pt"`.

## Metrics (`detection/metrics.py`)

| Family | Metrics |
|---|---|
| Average precision | AP50, AP75, AP50-95 (COCO 101-point, identical to pycocotools), AP vs IoU curve |
| COCO | AP small / medium / large, AR@1 / 10 / 100 |
| Operating point | precision, recall (sensitivity), F1, TP / FP / FN, FP per image — threshold chosen on **val** |
| Lesion detection | FROC sensitivity at 1/8 … 8 FP/image, CPM |
| Image level | AUROC, sensitivity, specificity of "fibroid present?" |
| Localisation | IoU distribution of matches, share ≥ 0.75, centre error / GT diagonal |
| Calibration | expected calibration error + reliability diagram |
| Uncertainty | bootstrap 95 % CI (resampling images) for AP50, AP75, AP50-95, F1 |
| Breakdowns | by box size bucket and by image resolution |

Tests: `docker run --rm -v "$PWD":/work -w /work myoma-detector python -m pytest -q detection/tests`

## Layout

```text
detection/
├── prepare_uf_mendeley.py   raw VOC → clean CSVs + YOLO export + dataset card (v1)
├── prepare_dataset_v2.py    v1 Mendeley + UFUV → dataset v2 (tables, YOLO folder, card, build_ufuv.py)
├── sources/
│   ├── AUDIT.md             source audit: evidence, scoring rubric, verdicts
│   ├── registry.yaml        scored registry of every candidate source
│   ├── audit.py             indexing, flip-aware hashing, label checks, contact sheets
│   └── roboflow_api.py      Roboflow metadata/downloads (key from .env, never printed)
├── publish_hf.py            privacy-checked dataset upload to the Hugging Face Hub
├── publish_model.py         trained run → HF model repo (weights, deploy.json, model card)
├── evaluate_api.py          evaluate the deployed API pipeline (detector → SAM) on a split
├── test_report.py           metrics.json → full Markdown test report
├── metrics.py               evaluation metrics (numpy; pycocotools optional)
├── reporting.py             tables, curves, error galleries
├── yolo_io.py               read YOLO splits, collect Ultralytics predictions
├── data/
│   ├── voc.py               VOC parsing, pseudonymisation, dedupe, grouped split
│   ├── yolo_export.py       YOLO folder + data.yaml writer
│   ├── dataset_card.py      Hugging Face README (v1)
│   ├── dataset_card_v2.py   Hugging Face README (v2)
│   ├── ufuv.py              UFUV masks → boxes, video-level split
│   ├── build_ufuv_template.py   standalone UFUV fetch script shipped with dataset v2
│   └── eda.py               EDA plot helpers
├── tests/test_metrics.py
├── requirements.txt
└── Dockerfile               CPU training / test environment
```
