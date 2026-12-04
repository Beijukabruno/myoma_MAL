# Myoma MAL API

A FastAPI service that runs the model-assisted labelling (MAL) pipeline on ultrasound
images. YOLOv8 finds uterine fibroids, a SAM-family model of your choice segments each one,
and every mask comes back with **explainability signals** and a **quality level** that tells
the reviewer which pre-labels to check first.

---

## How it works

```mermaid
flowchart LR
    A[Ultrasound image] --> B{Box supplied?}
    B -- no --> C[YOLO26s detector<br/>hf://Beijuka/uterine-fibroid-yolo<br/>fallback: legacy YOLOv8]
    C -->|boxes + detection confidence| D
    B -- yes --> D[Chosen segmenter<br/>SAM2.1-Tiny default]
    D -->|3 candidate masks<br/>+ predicted IoU + logits| E[Explainability]
    E --> F[Quality level<br/>high / review / low<br/>+ plain-language flags]
    F --> G[JSON: polygons, mask PNG,<br/>scores, timings]
    F --> H[Overlay PNG]
    G -.->|optional GT mask| I[Evaluate: IoU, Dice, Hausdorff]
```

Inside the service:

```mermaid
flowchart TB
    R[routers/<br/>HTTP only] --> P[services/pipeline.py<br/>MALPipeline]
    P --> DET[inference/detector.py<br/>YoloDetector]
    P --> REG[inference/registry.py<br/>SegmenterRegistry + CATALOGUE]
    REG --> SEG[inference/segmenters.py<br/>Sam · Sam2 · Samus · MedSam]
    SEG --> BASE[inference/base.py<br/>BoxPromptSegmenter]
    BASE --> TK[sam_toolkit/models<br/>vendored model code]
    P --> EX[core/explain.py]
    P --> M[sam_toolkit/utils/box_prompt_eval.py<br/>IoU · Dice · Hausdorff]
    R --> VIS[core/visualize.py]
```

Each layer only talks to the one below it, so the pieces can be reused on their own
(for example, `MALPipeline` in a notebook or a batch script, without HTTP).

---

## Quick start (local Docker)

```bash
# 1. Download the public checkpoints (≈ 850 MB) into weights/
api/scripts/download_checkpoints.sh            # add --all for SAM ViT-H (2.4 GB)

# 2. (optional) copy private checkpoints if you have them
#    weights/samus/SAMUS.pth
#    weights/medsam/medsam_vit_b.pth

# 3. Build and run
docker compose up --build
```

Open **<http://localhost:8000/docs>**: every endpoint can be tried from the browser.
The first request to a model that isn't preloaded takes a few seconds while it loads.

Run the tests inside the container:

```bash
docker compose run --rm mal-api pytest -q api/tests
```

---

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Service status, device, which models are in memory |
| GET | `/models` | Every segmenter: status, benchmark IoU, notes |
| POST | `/models/{model}/load` · `/unload` | Load a model into memory, or free it |
| POST | `/detect` | YOLOv8 boxes and confidences only |
| POST | `/segment?box=x1,y1,x2,y2` | Segment inside your own box (no detection) |
| POST | `/label` | **Full MAL pipeline**: detect, segment, explain (JSON) |
| POST | `/label/overlay` | Full pipeline returned as an annotated PNG |
| POST | `/compare` | Several segmenters on the same box, side by side, with agreement IoU |
| POST | `/evaluate` | Score against a ground-truth mask: IoU, Dice, Hausdorff |

Common query options: `model` (segmenter, default `sam2.1_tiny`), `confidence` and
`max_detections` (YOLO), `include_mask` (base64 mask PNG), `include_overlay` (base64 overlay).

### Examples

```bash
IMG=sam_toolkit/test_images/uf_76_img.png
MASK=sam_toolkit/test_images/uf_76_mask.png

# Full pipeline with the default model
curl -s -X POST localhost:8000/label -F image=@$IMG | jq

# Same, with SAM ViT-B, as a picture
curl -s -X POST "localhost:8000/label/overlay?model=sam_vit_b" -F image=@$IMG -o overlay.png

# Compare every available model on YOLO's box
curl -s -X POST localhost:8000/compare -F image=@$IMG | jq '.results[] | {model, q: .instance.explanation.quality, iou: .instance.explanation.predicted_iou}'

# Evaluate against ground truth
curl -s -X POST "localhost:8000/evaluate?model=sam2.1_tiny" -F image=@$IMG -F gt_mask=@$MASK | jq .metrics
```

---

## Detector

**Default:** YOLO26s trained on the Mendeley uterine-fibroid dataset (run `yolo26s_640_data`, test AP50 0.978),
downloaded from the public Hub repo [`Beijuka/uterine-fibroid-yolo`](https://huggingface.co/Beijuka/uterine-fibroid-yolo)
on first start and cached in the `hf-cache` volume. The pipeline is **YOLO26s → SAM2.1-Tiny** (the best SAM in the benchmark).

The detector is set with `MAL_DETECTOR_WEIGHTS`:

| Value | Meaning |
|---|---|
| `hf://Beijuka/uterine-fibroid-yolo/model.pt` (default) | Trained YOLO26s, latest published version |
| `hf://Beijuka/uterine-fibroid-yolo/model.pt@<commit>` | Same, pinned to one published version |
| `yolo/mixed_data_yolov8.pt` | Legacy YOLOv8 trained on open + local data |
| `/abs/path/model.pt` | Any local Ultralytics weights |

If a `deploy.json` sits next to the weights (the publish script writes one), the API uses its
**image size** and the **confidence threshold chosen on the validation set** (0.37 for the default model),
and `/models` shows the run's test AP50, precision and recall. `MAL_DETECTOR_IMGSZ` /
`MAL_DETECTION_CONFIDENCE` override them.

**Fallback.** If the configured detector cannot be loaded (no internet on first start, repo removed),
the API loads `MAL_DETECTOR_FALLBACK` (default: the legacy YOLOv8) so it keeps working; `/health` then
reports `"status": "degraded"` and `"detector_using_fallback": true`, and `/models` gives the reason.
Set `MAL_DETECTOR_FALLBACK=` (empty) to disable.

> **Domain caveat.** The default detector was trained only on the Mendeley images, whose fibroid
> boxes sit on burned-in caliper marks. On the caliper-free local sample `uf_76` it found nothing,
> where the legacy YOLOv8 (trained on open + local data) did. Check it on local data before relying
> on it there, and keep `MAL_DETECTOR_WEIGHTS=yolo/mixed_data_yolov8.pt` as the switch back.

Ultralytics is pinned to 8.4.x, which loads YOLOv8, YOLO11 and YOLO26 weights. YOLO27 weights will need
the Ultralytics release that ships them.

Measure the deployed pipeline on a dataset split through the API:

```bash
python -m detection.evaluate_api --split test        # writes results/pipeline/<detector>__<segmenter>__test/
```

## Models

| id | Model | Checkpoint (under `weights/`) | Benchmark IoU* | Status |
|---|---|---|---|---|
| `sam2.1_tiny` | SAM 2.1 Hiera-Tiny (**default**) | `sam2/sam2.1_hiera_tiny.pt` | 0.620 | downloaded by script |
| `sam2.1_base_plus` | SAM 2.1 Hiera-Base+ | `sam2/sam2.1_hiera_base_plus.pt` | 0.527† | downloaded by script |
| `sam_vit_b` | SAM ViT-B | `sam/sam_vit_b_01ec64.pth` | 0.617 | downloaded by script |
| `sam_vit_h` | SAM ViT-H | `sam/sam_vit_h_4b8939.pth` | 0.601 | `--all` (2.4 GB) |
| `samus` | SAMUS (ultrasound SAM) | `samus/SAMUS.pth` | 0.547 | copy in by hand |
| `medsam` | MedSAM | `medsam/medsam_vit_b.pth` | — | copy in by hand |
| `samed` | SAMed (LoRA) | — | — | unsupported‡ |
| `autosamus` | AutoSAMUS | — | — | unsupported‡ |

\* Mean IoU with YOLOv8 box prompts on the Lydia-37 local test set (`results/sam_predictions/`).
† Suspect: the benchmark notebook called the SAMUS predictor in this loop; re-run pending.
‡ Listed for completeness. SAMed's LoRA weights are for Synapse CT multi-organ segmentation
(9 classes) and it does not take box prompts. AutoSAMUS is prompt-free and has no myoma checkpoint.

A model whose checkpoint is missing still appears in `/models` with status
`missing_checkpoint`; asking for it returns **409** with the reason, and the service keeps running.

---

## Explainability

Every instance in a response carries an `explanation`:

| Field | Meaning | Flagged when |
|---|---|---|
| `detection_confidence` | YOLO's confidence in the box (null for user boxes) | < 0.50 |
| `predicted_iou` | The segmenter's own estimate of mask quality | < 0.80 |
| `score_margin` | Best minus second-best candidate mask score | < 0.02 (model undecided) |
| `stability_score` | Mask IoU when thresholding logits at +1 vs −1 | < 0.85 (boundary moves) |
| `uncertain_fraction` | Share of mask pixels with probability 0.25–0.75 | > 25 % |
| `box_agreement` | IoU of prompt box and mask bounding box | < 0.60 |
| `box_fill_ratio` | Mask area / box area | — (context) |
| `n_components` | Disconnected mask pieces | > 1 |
| `combined_confidence` | `detection_confidence × predicted_iou × stability_score` | — |
| `candidates` | All masks the model proposed, with scores; which one was chosen | — |

**Quality:** `high` = no flags; `review` = one or two flags; `low` = empty mask,
`predicted_iou < 0.5`, or three or more flags. `flags` lists the reasons in plain language.

**Overlay colours:** blue box = prompt; mask fill is green (high), orange (review) or
red (low); yellow pixels are uncertain; the white contour is ground truth (`/evaluate`).

All thresholds can be changed with environment variables, e.g. `MAL_QC_MIN_PREDICTED_IOU=0.85`.

---

## Configuration

Environment variables (set in `docker-compose.yml` or a `.env` file):

| Variable | Default | Purpose |
|---|---|---|
| `MAL_DEFAULT_SEGMENTER` | `sam2.1_tiny` | Model used when a request names none |
| `MAL_PRELOAD` | `detector,sam2.1_tiny` | Models loaded at start-up |
| `MAL_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `MAL_DETECTOR_WEIGHTS` | `hf://Beijuka/uterine-fibroid-yolo/model.pt` | Detector weights: path or `hf://<user>/<repo>/model.pt[@rev]` |
| `MAL_DETECTOR_FALLBACK` | `yolo/mixed_data_yolov8.pt` | Used if the detector cannot be loaded; empty = none |
| `MAL_DETECTOR_IMGSZ` | from `deploy.json`, else 640 | Detector input size |
| `MAL_DETECTOR_LABEL` | `fibroid` | Display name for YOLO's class (the legacy model was trained as `item`) |
| `MAL_DETECTION_CONFIDENCE` | from `deploy.json`, else 0.25 | Default YOLO threshold |
| `MAL_MAX_DETECTIONS` | `5` | Default maximum boxes per image |
| `MAL_MAX_UPLOAD_MB` | `20` | Upload size limit |
| `MAL_QC_*` | see table above | Quality thresholds |

---

## Code layout

```text
api/
├── main.py                  App factory, start-up preloading
├── config.py                Settings (MAL_* env vars) and quality thresholds
├── schemas.py               Pydantic request/response models
├── routers/
│   ├── system.py            /health, /models, load/unload
│   ├── inference.py         /detect, /segment, /label, /compare, /evaluate
│   └── deps.py              Upload parsing, serialisers shared by routers
├── services/pipeline.py     MALPipeline: detect → segment → explain (no HTTP)
├── inference/
│   ├── base.py              BoxPromptSegmenter base class + MaskCandidates
│   ├── segmenters.py        One adapter per model family
│   ├── registry.py          Model catalogue + lazy-loading registry
│   └── detector.py          YoloDetector
├── core/
│   ├── explain.py           Explainability signals and quality verdict
│   ├── visualize.py         Overlay rendering
│   ├── image_io.py          Decode uploads, encode masks/polygons
│   └── toolkit.py           Puts sam_toolkit on the import path
├── tests/                   Pytest suite (fake models, no weights needed)
├── scripts/download_checkpoints.sh
├── Dockerfile
└── requirements*.txt
```

### Adding a new model

1. Write an adapter in `inference/segmenters.py` that subclasses `BoxPromptSegmenter` and
   implements `_build_predictor()` (anything with SAM's `set_image` / `predict` API works).
2. Add it to `FAMILY_CLASSES` and add a `ModelSpec` to `CATALOGUE` in `inference/registry.py`.

It then shows up in `/models`, in the Swagger dropdowns, and in `/compare` automatically.

---

## Notes and limits

- **CPU image.** The machine this was built on has no GPU. With CUDA, install the CUDA torch
  wheels instead and set `MAL_DEVICE=cuda`; SAM2 then runs in bfloat16.
- **Privacy.** Uploaded images are processed in memory and never written to disk. Do not
  expose the service publicly with real patient scans without authentication.
- **Research use only.** Masks are pre-labels for clinician review, not diagnoses.
