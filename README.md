# Myoma MAL — Workspace Overview

Work on **uterine myoma (fibroid) segmentation in ultrasound images** using a
**Model-Assisted Labelling (MAL)** pipeline:

1. **Detect** — a YOLO model (v8 / v11) predicts bounding boxes around fibroids.
2. **Segment** — those boxes are passed as prompts to a Segment Anything Model
   (SAM, SAM2, SAMUS, MedSAM…) to produce masks.
3. **Label / review** — masks are uploaded to Labelbox as pre-labels for clinicians
   to correct, and compared against ground truth (IoU / Dice / mAP).

Data comes from an open uterine-fibroid (UF) dataset plus a private local dataset
(`lydia_local`, `MAL_Lydia-37`). Neither dataset is stored here: the notebooks pull
data from Google Drive and were written to run in **Google Colab**.

```
myoma MAL/
├── README.md               ← this file
├── SAM_implementations/    ← code for benchmarking SAM variants (≈44 MB)
└── other_notebooks/        ← Colab notebooks for experiments (≈138 MB)
```

---

## 1. `SAM_implementations/`

A small benchmark codebase that brings several SAM variants together behind one
interface so they can be compared on ultrasound data. It has its own
[README](SAM_implementations/README.md), which includes the results table.

| Path | What it holds |
|------|---------------|
| [README.md](SAM_implementations/README.md) | Benchmark summary, model status, best IoU per model, reading list |
| [requirements.txt](SAM_implementations/requirements.txt) | Pinned environment (torch 1.8 + CUDA 11.1, monai, opencv, etc.) |
| [models/](SAM_implementations/models/) | Vendored model code, one folder per SAM variant (see below) |
| [utils/](SAM_implementations/utils/) | Shared data loading, prompts, metrics, losses, visualisation |
| [weights/](SAM_implementations/weights/) | `samed_lora.pth` (≈21 MB, SAMed LoRA weights). Other checkpoints are downloaded separately |
| [test_images/](SAM_implementations/test_images/) | One sample image/mask pair (`uf_76_img.png`, `uf_76_mask.png`) for quick checks |

### `models/`

| Folder / file | Source | Status (from the benchmark README) |
|---------------|--------|-------------------------------------|
| `segment_anything/` | Meta AI SAM | Working: best IoU 0.6166 (ViT-B) |
| `sam2/` | Meta AI SAM2, with Hiera configs `t/s/b+/l` and `configs/sam2.1` | Working: best IoU 0.6202 (Tiny) |
| `segment_anything_samus/` | SAMUS (ultrasound-adapted SAM) | Working: best IoU 0.5470 |
| `segment_anything_samus_autoprompt/` | AutoSAMUS (SAMUS without manual prompts) | Included |
| `medsam/` | MedSAM (bowang-lab) | Pending |
| `samed/` | SAMed (LoRA fine-tuned SAM) | Failed |
| `model_dict.py` | `get_model(modelname=...)` factory for `SAM`, `SAMUS`, `MedSAM`, `AutoSAMUS` | — |
| `LICENSE`, `README.md` | Upstream licence and folder-to-repo mapping | — |

### `utils/`

| File | Contents |
|------|----------|
| `config.py` | Training/eval configs per dataset (`US30K`, `TN3K`, `BUSI`, `CAMUS`) and `get_config` |
| `data_us.py` | Dataset class `ImageToImage2D`, joint transforms, click and bbox prompt sampling |
| `generate_prompts.py` | Builds click prompts for the models |
| `evaluation.py` | Slice-level and patient-level evaluation loops |
| `metrics.py` | Dice, IoU, sensitivity and specificity |
| `visualization.py` | Mask overlay plotting helpers |
| `imgname.py` | Tracks image names through the pipeline |
| `loss_functions/` | Dice, cross-entropy, focal, Top-K and combined SAM losses (nnU-Net style) |

---

## 2. `other_notebooks/`

Google Colab notebooks for the experiments. They expect data on Google Drive
under `MyDrive/WORK_FOLDERS/Work_2025/HASH_work/` (or older paths), so they won't
run locally without changing those paths. Several notebooks are large because
their output cells contain images.

Below they are grouped roughly in the order the project progressed.

### a. Early MAL pipeline (YOLO → SAM → Labelbox)

| Notebook | Size | Purpose |
|----------|------|---------|
| [UTERINE_MYOMA_YOLO.ipynb](other_notebooks/UTERINE_MYOMA_YOLO.ipynb) | 0.6 MB | First YOLOv8 (ultralytics 8.0.196) training for myoma detection |
| [UTERINE_MYOMA_MAL.ipynb](other_notebooks/UTERINE_MYOMA_MAL.ipynb) | 2 MB | Full pipeline: YOLOv8 boxes, SAM masks, batch processing |
| [Uterine_Myomas_with_LabelBox_SAM4MAL.ipynb](other_notebooks/Uterine_Myomas_with_LabelBox_SAM4MAL.ipynb) | 72 KB | Generates boxes and SAM masks, then uploads them to **Labelbox** as pre-labels |
| [Weak_Supervision_SAM.ipynb](other_notebooks/Weak_Supervision_SAM.ipynb) | 3.3 MB | Weak supervision: SAM prompted with YOLO boxes vs. existing masks |

### b. Open UF dataset experiments

| Notebook | Size | Purpose |
|----------|------|---------|
| [UF_open_yolo.ipynb](other_notebooks/UF_open_yolo.ipynb) | 4.3 MB | Converts open UF Pascal-VOC XML annotations to CSV, runs EDA, prepares YOLO data and trains |
| [UF_open_SAM_yolo_experiments.ipynb](other_notebooks/UF_open_SAM_yolo_experiments.ipynb) | 25 MB | SAM (ViT-H) prompted by YOLO boxes on open data; compares masks and notes failure causes |
| [MAL_work_opendata_selection.ipynb](other_notebooks/MAL_work_opendata_selection.ipynb) | 7.3 MB | IoU scoring to choose which open-data images to use (`lydia_UF_eval`, `lydia_local_eval`) |

### c. Mixed (open + local) data and model comparison

| Notebook | Size | Purpose |
|----------|------|---------|
| [mixed_data_yolov8_training.ipynb](other_notebooks/mixed_data_yolov8_training.ipynb) | 4.2 MB | Train/val on open data and test on the small local set; YOLOv8 training and testing |
| [review_yolo_experiments.ipynb](other_notebooks/review_yolo_experiments.ipynb) | 4.5 MB | Merges YOLOv8/v11 prediction JSONs (`lydia_local`, `lydia_UF`, `UF_local`); reviews mAP and boxes |
| [SAM_versions_evals.ipynb](other_notebooks/SAM_versions_evals.ipynb) | 40 MB | Compares SAM, SAM2 and SAMUS on the local data using `SAM_implementations/` |
| [mixed_data_SAM_evals.ipynb](other_notebooks/mixed_data_SAM_evals.ipynb) | 48 MB | YOLO prep and testing, then SAM-variant evaluation on the mixed dataset; results review |

---

## Quick notes

- **Where the results are:** the best IoU per SAM variant is in
  [SAM_implementations/README.md](SAM_implementations/README.md).
- **Linking code and notebooks:** `SAM_versions_evals` and `mixed_data_SAM_evals`
  import `models` and `sam2` from `SAM_implementations/`. Upload or clone that
  folder into Colab before running them.
- **Not in this folder:** the datasets, most model checkpoints, and the YOLO
  weights. They all live on Google Drive.
- **Housekeeping:** the `__pycache__/` folders are build artefacts and are safe to delete.
