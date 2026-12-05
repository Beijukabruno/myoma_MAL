# Data source audit — combined fibroid detection dataset

Audited 2026-12-05. Machine-readable verdicts: [`registry.yaml`](registry.yaml).
Reproduce: `detection/sources/roboflow_api.py` (downloads, key from `.env`) and
`detection/sources/audit.py` (indexing, hashing, label checks, contact sheets).

## Bottom line

| Verdict | Sources | Genuinely new images |
|---|---|---|
| **Use** | Mendeley UF (core), **UFUV** | 871 + 5,000 frames from 100 videos |
| **Request-only (not pursued)** | Quzhou MAF-Net (1,484, masks), Shunde (3,870, boxes) | — |
| **Set aside (ethics)** | Ishak | 226 — patient names visible |
| **Reject** | School Project, DMZPK, Capstone, Nynzzes, Project80, SIAT, UDDMD-2025 | 0 usable |

The public Roboflow "uterine fibroid" sets add **no trustworthy new detection data**: 5 of 7 are
re-uploads of the Mendeley images (often with worse labels), one is not ultrasound, and one exposes
patient identities.

## Scoring rubric

Each criterion scores 0–2 (max 12). Any hard failure — not ultrasound, identifiable patient data,
or no new images — caps the verdict at *reject* / *set aside* regardless of total.

| Criterion | 2 | 1 | 0 |
|---|---|---|---|
| Provenance | peer-reviewed paper, named institution | dataset record with author | anonymous upload |
| Annotation | verified tight fibroid boxes/masks | plausible, unverified | wrong objects / image-level boxes |
| Novelty | new patients | partly new | copies of data we have |
| Modality | 2D ultrasound | mixed | not ultrasound |
| Licence | explicit, research use | stated but uncertain | none / rights doubtful |
| Privacy | de-identified | identifiers removed by us | identifiers exposed |

## Findings

### Roboflow sets are mostly Mendeley
Roboflow keeps the original file name before `.rf.<hash>`. Mapping every file back to its original
and then pixel-matching (16×16 dHash, flip-aware) against Mendeley:

| Source | Files | Unique originals | Mendeley | Other |
|---|---|---|---|---|
| School Project | 3,315 | 473 | 461 | 12 web images |
| DMZPK | 2,501 | 768 | 659 | 109 web images |
| Capstone (oswew) | 1,133 | 666 | 660 | 6 web images |
| Nynzzes V3 | 870 | 870 | 870 | 0 |
| Project80 | 80 | 55 | 55 | 0 |
| SIAT | 522 | 218 | 0 | 218 (not ultrasound) |
| Ishak | 226 | 226 | 0 | 226 (patient names visible) |
| **All** | **8,647** | **1,428 distinct** | **870** | **558** |

### Their labels on Mendeley images (compared with Mendeley ground truth)

| Source | Box type | Median IoU with GT |
|---|---|---|
| Nynzzes V3 | original Mendeley boxes | 0.95 |
| Capstone / DMZPK / Project80 `fibroid` | re-drawn, looser | 0.40–0.43 |
| Capstone / DMZPK `non_fibroid`, `----` | on images that contain a fibroid | ~0 |
| School Project `Fibroid` and `non fibroid` | ~74 % of the image (image-level) | ~0.01 |

**Research note:** a 2026 MDPI paper reports School Project as an *independent* benchmark after
training on Mendeley. In fact 461 of its 473 originals are Mendeley images and its boxes are not
fibroid boxes, so that evaluation leaks training images and does not measure detection.

### Non-Mendeley Roboflow images
- **SIAT** — animated hysteroscopy video frames, atlas and journal-figure images; 63 % colour pixels
  (ultrasound ≈ 4 %). Not ultrasound.
- **DMZPK / School / Capstone extras** — web-scraped (screenshots, Google images, one iStock watermark);
  boxes often cover the whole uterus or image. Copyright and label quality both fail.
- **Ishak** — real clinical ultrasound screen captures from a teaching hospital, with plausible fibroid
  boxes, but **patient names, ages and scan dates are visible**. Not used, not re-hosted.

### UFUV (the one new open research dataset)
- 100 transvaginal ultrasound videos × 50 frames, sonographer segmentation masks, MICCAI 2024.
- Frames are cropped to the scan sector: **no header text and no calipers** — the opposite of
  Mendeley's caliper shortcut, and a different probe/domain.
- Masks → boxes: every 5th frame gives 1,000 frames with 1,589 boxes (1–5 fibroids per frame).
- **Independent units are videos, not frames**: split by video, report the effective sample size as 100.
- Licence: MIT on the Hugging Face card, but the code repo says to email the authors; confirm before
  re-hosting.

## Plan

1. **Dataset v2 = Mendeley + UFUV** (built by `python -m detection.prepare_dataset_v2`).
   - Splits: Mendeley by patient (existing), UFUV by video (release train/test kept; val carved from train
     by video).
   - Subsample UFUV frames (every 5th) so 100 videos do not swamp 788 patients.
   - Keep a `source` column; report metrics per source.
2. **External tests** kept out of training: local Lydia-37 (caliper-free, deployment domain).
3. Quzhou and Shunde are available only on request; by decision, access was **not requested**.
4. **Do not** use any Roboflow set except as documented negative evidence.
