"""Pascal VOC parsing, pseudonymisation, near-duplicate grouping and patient-level splits.

Written for the Mendeley "uterine fibroid ultrasound images" dataset (DOI 10.17632/n2zcmcypgb.2)
but nothing here is specific to it beyond the defaults.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# COCO area buckets (pixels², at native resolution)
SMALL_MAX, MEDIUM_MAX = 32 ** 2, 96 ** 2


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_voc_dir(ann_dir: str | Path, image_dir: str | Path | None = None) -> pd.DataFrame:
    """One row per box; images without boxes get one row with NaN coordinates.

    The VOC ``<folder>`` field is returned as ``source_folder``. In this dataset it holds
    **patient names** — pseudonymise before saving anything (see :func:`pseudonymise`).
    """
    rows = []
    for name in sorted(os.listdir(ann_dir)):
        if not name.endswith(".xml"):
            continue
        root = ET.parse(Path(ann_dir) / name).getroot()
        image_file = root.findtext("filename") or name[:-4] + ".jpg"
        if image_dir is not None and not (Path(image_dir) / image_file).exists():
            image_file = name[:-4] + ".jpg"
        base = {
            "image_id": Path(image_file).stem,
            "file": image_file,
            "width": int(root.findtext("size/width")),
            "height": int(root.findtext("size/height")),
            "source_folder": root.findtext("folder"),
        }
        objects = root.findall("object")
        if not objects:
            rows.append({**base, "label": None, "xmin": np.nan, "ymin": np.nan, "xmax": np.nan, "ymax": np.nan})
        for obj in objects:
            box = obj.find("bndbox")
            rows.append({**base, "label": obj.findtext("name"),
                         **{k: float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")}})
    return add_box_features(pd.DataFrame(rows))


def add_box_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["box_w"] = df.xmax - df.xmin
    df["box_h"] = df.ymax - df.ymin
    df["box_area"] = df.box_w * df.box_h
    df["rel_area"] = df.box_area / (df.width * df.height)
    df["aspect"] = df.box_w / df.box_h
    df["cx"] = (df.xmin + df.xmax) / 2 / df.width
    df["cy"] = (df.ymin + df.ymax) / 2 / df.height
    df["size_bucket"] = pd.cut(df.box_area, [0, SMALL_MAX, MEDIUM_MAX, np.inf],
                               labels=["small", "medium", "large"]).astype(object)
    return df


# --------------------------------------------------------------------------- #
# Privacy
# --------------------------------------------------------------------------- #
def pseudonymise(df: pd.DataFrame, column: str = "source_folder", prefix: str = "P",
                 seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace identifying values with random IDs (P0001…). Returns (clean_df, private_map).

    IDs are random (not hashes) so names cannot be recovered by guessing.
    Keep ``private_map`` under data/private/ only.
    """
    values = sorted(df[column].dropna().unique())
    order = np.random.default_rng(seed).permutation(len(values))
    mapping = {v: f"{prefix}{i + 1:04d}" for v, i in zip(values, order)}
    clean = df.copy()
    clean["patient_id"] = clean[column].map(mapping)
    clean = clean.drop(columns=[column])
    private_map = pd.DataFrame({"source_value": list(mapping), "patient_id": list(mapping.values())})
    return clean, private_map


# --------------------------------------------------------------------------- #
# Near-duplicates
# --------------------------------------------------------------------------- #
def dhash(image_path: str | Path, size: int = 16) -> np.ndarray:
    """Difference hash (size² bits) of the grayscale image."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def hash_to_hex(bits: np.ndarray) -> str:
    return np.packbits(bits.astype(np.uint8)).tobytes().hex()


def near_duplicate_pairs(hashes: dict[str, np.ndarray], max_distance: int) -> pd.DataFrame:
    """All image pairs whose hashes differ in at most ``max_distance`` bits."""
    ids = list(hashes)
    H = np.stack([hashes[i] for i in ids]).astype(np.uint8)
    dist = (H[:, None, :] != H[None, :, :]).sum(-1)
    a, b = np.where(np.triu(dist <= max_distance, k=1))
    return pd.DataFrame({"image_a": [ids[i] for i in a], "image_b": [ids[j] for j in b],
                         "hamming": dist[a, b]}).sort_values("hamming", ignore_index=True)


def union_groups(items: list[str], links: list[tuple[str, str]]) -> dict[str, str]:
    """Connected components (union-find). Returns item -> group representative."""
    parent = {i: i for i in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in items}


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def image_table(boxes: pd.DataFrame) -> pd.DataFrame:
    """One row per image with its box count and dominant size bucket."""
    g = boxes.groupby("image_id")
    img = g.agg(file=("file", "first"), width=("width", "first"), height=("height", "first"),
                patient_id=("patient_id", "first"), n_boxes=("xmin", "count"))
    largest = boxes.dropna(subset=["box_area"]).sort_values("box_area").groupby("image_id").last()
    img["stratum"] = largest["size_bucket"].reindex(img.index).fillna("background")
    return img.reset_index()


def grouped_split(images: pd.DataFrame, group_col: str = "group_id", strata_col: str = "stratum",
                  ratios: tuple[float, float, float] = (0.70, 0.15, 0.15), seed: int = 42) -> pd.Series:
    """Train/val/test split where every group stays in one split, stratified by ``strata_col``.

    Each group is assigned the stratum of its first image; groups are shuffled per stratum
    and cut at the cumulative ratios.
    """
    rng = np.random.default_rng(seed)
    groups = images.groupby(group_col)[strata_col].first()
    sizes = images.groupby(group_col).size()
    assignment = {}
    for _, members in groups.groupby(groups):
        gids = members.index.to_numpy()
        rng.shuffle(gids)
        cum = np.cumsum(sizes.loc[gids].to_numpy()) / sizes.loc[gids].sum()
        for gid, c in zip(gids, cum):
            assignment[gid] = "train" if c <= ratios[0] else ("val" if c <= ratios[0] + ratios[1] else "test")
    return images[group_col].map(assignment).rename("split")


def read_voc_imagesets(imagesets_dir: str | Path) -> pd.Series:
    """Authors' split from VOC ImageSets/Main/{train,val,test}.txt -> Series image_id -> split."""
    out = {}
    for split in ("train", "val", "test"):
        path = Path(imagesets_dir) / f"{split}.txt"
        if path.exists():
            for line in path.read_text().split():
                out[line.strip()] = split
    return pd.Series(out, name="split_authors")
