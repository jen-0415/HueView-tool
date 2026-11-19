"""
Phase 7.3 -- Regional Segmentation

Uses Stream A landmarks (7.1) to define 5 region boundaries, applies them
to the SSR-normalized image (7.2) via binary masking.

Includes resolution rules for:
1. Suffix routing e.g. " (2).jpg" -> c2_processed
2. Extension mismatches e.g. manifest .png vs disk .bmp / .jpg
"""

import sys
import re
from pathlib import Path
from multiprocessing import Pool, cpu_count
from itertools import combinations

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from .regions import TABLE3_COVERAGE
except ImportError:  # run as a plain script: python segment_regions.py
    from regions import TABLE3_COVERAGE


def find_project_root(start: Path, marker: str = "ml_pipeline") -> Path:
    """Walk upward from `start` until a directory containing `marker` is found."""
    for candidate in [start] + list(start.parents):
        if (candidate / marker).is_dir():
            return candidate
    return start


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent)
DATA_DIR = PROJECT_ROOT / "ml_pipeline" / "data" / "processed"

LANDMARKS_PATH = DATA_DIR / "landmarks.npy"
INDEX_PATH = DATA_DIR / "landmarks_index.csv"
SSR_ROOT = DATA_DIR / "images_ssr"
OUTPUT_ROOT = DATA_DIR / "regions"
OUTPUT_INDEX_PATH = DATA_DIR / "regions_index.csv"
FAILURES_PATH = DATA_DIR / "region_segmentation_failures.csv"

REGIONS = {
    "forehead": [10, 21, 46, 52, 53, 54, 55, 63, 65, 66, 67, 70, 103, 105, 107, 109,
                 162, 251, 276, 282, 283, 284, 285, 293, 295, 296, 297, 300, 332, 334, 336, 338],
    "left_cheek": [7, 48, 64, 97, 98, 115, 133, 137, 138, 144, 145, 153, 154, 155,
                   163, 177, 215, 220, 227],
    "right_cheek": [249, 264, 278, 294, 326, 327, 344, 362, 366, 373, 374, 380, 381,
                    382, 390, 401, 435, 440, 447],
    "nose_bridge": [1, 2, 4, 5, 6, 19, 45, 94, 168, 195, 197, 275],
    "jawline": [136, 148, 149, 150, 152, 172, 176, 365, 377, 378, 379, 397, 400],
}

_clashes = {
    f"{a} + {b}": sorted(set(REGIONS[a]) & set(REGIONS[b]))
    for a, b in combinations(REGIONS, 2)
    if set(REGIONS[a]) & set(REGIONS[b])
}
if _clashes:
    raise ValueError(f"REGIONS index groups overlap: {_clashes}.")


def build_region_mask(landmarks_px, region_indices, shape):
    pts = landmarks_px[region_indices, :2].astype(np.int32)
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(pts) >= 3:
        hull = cv2.convexHull(pts)
        cv2.fillPoly(mask, [hull], 1)
    return mask


# MediaPipe's official FaceLandmarksConnections groups, used to trim regions to
# the anatomical bounds in Table 4 of the manuscript.
LEFT_EYEBROW = [276, 282, 283, 285, 293, 295, 296, 300, 334, 336]
RIGHT_EYEBROW = [46, 52, 53, 55, 63, 65, 66, 70, 105, 107]
LIPS = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178,
        181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324,
        375, 402, 405, 409, 415]
LEFT_EYE = [249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]
RIGHT_EYE = [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246]
FACE_OVAL = [10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148, 149, 150, 152, 162, 172,
             176, 234, 251, 284, 288, 297, 323, 332, 338, 356, 361, 365, 377, 378, 379,
             389, 397, 400, 454]
NOSE_TIP_IDX = 4
TRIM_PAD_PX = 3  # dilation of the brow/lip hulls; checked in qa_manuscript_strict.py


def _feature_mask(landmarks_px, groups, shape, pad=TRIM_PAD_PX):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for idxs in groups:
        mask |= build_region_mask(landmarks_px, idxs, shape)
    if pad > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        mask = cv2.dilate(mask, k)
    return mask.astype(bool)


def build_region_masks(landmarks_px, shape):
    """All five Table 4 region masks, {name: (H, W) bool}.

    Convex hulls of REGIONS, then trimmed to the manuscript's anatomical bounds:
      forehead  "Above the brow line" -- drops the eyebrows and everything below
                them in the same columns.
      jawline   "avoiding lips"       -- drops the lips and everything above
                them in the same columns.
    Nose bridge and jawline are then grown to their Table 3 rectangles (Option 1).
    """
    masks = {name: build_region_mask(landmarks_px, idxs, shape).astype(bool)
             for name, idxs in REGIONS.items()}
    brows = _feature_mask(landmarks_px, [LEFT_EYEBROW, RIGHT_EYEBROW], shape)
    lips = _feature_mask(landmarks_px, [LIPS], shape)
    above_lips = np.maximum.accumulate(lips[::-1], axis=0)[::-1]
    masks["forehead"] &= ~np.maximum.accumulate(brows, axis=0)
    masks["jawline"] &= ~above_lips

    # Option 1: grow the two smallest regions to Table 3's rectangle of the
    # face-oval box. Nose stops at the nose tip (no nostrils) and skips the
    # eyes; jawline starts below the lowest lip point, so on turned faces it
    # cannot climb up beside the mouth onto the cheek.
    face = build_region_mask(landmarks_px, FACE_OVAL, shape).astype(bool)
    eyes = _feature_mask(landmarks_px, [LEFT_EYE, RIGHT_EYE], shape)
    grow = {
        "nose_bridge": _table3_rect("nose_bridge", landmarks_px, shape,
                                    y_max=landmarks_px[NOSE_TIP_IDX, 1]) & ~eyes,
        "jawline": _table3_rect("jawline", landmarks_px, shape,
                                y_min=landmarks_px[LIPS, 1].max() + TRIM_PAD_PX) & ~above_lips,
    }
    for name, extra in grow.items():
        others = np.zeros(shape[:2], dtype=bool)
        for other, m in masks.items():
            if other != name:
                others |= m
        # Old hull kept as-is, so no face loses pixels; only the added area is
        # clipped, so it never takes another region's pixels.
        masks[name] = masks[name] | (extra & face & ~others)
    return masks


def _table3_rect(name, landmarks_px, shape, y_min=None, y_max=None):
    """Table 3's coverage rectangle for `name`, scaled to the face-oval box."""
    y0f, y1f, x0f, x1f = TABLE3_COVERAGE[name]
    (fx0, fy0), (fx1, fy1) = landmarks_px[FACE_OVAL, :2].min(0), landmarks_px[FACE_OVAL, :2].max(0)
    y0 = fy0 + y0f * (fy1 - fy0)
    y0 = int(round(y0 if y_min is None else max(y0, y_min)))
    y1 = fy0 + y1f * (fy1 - fy0)
    y1 = int(round(y1 if y_max is None else min(y1, y_max)))
    x0, x1 = int(round(fx0 + x0f * (fx1 - fx0))), int(round(fx0 + x1f * (fx1 - fx0)))
    rect = np.zeros(shape[:2], dtype=bool)
    rect[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return rect


def get_filename_variants(filename):
    """Generates path variations considering clean names and extension mismatches (.png -> .bmp/.jpg)."""
    clean_filename = re.sub(r"\s*\(\d+\)(?=\.[^.]+$)", "", filename)
    
    base_names = [filename, clean_filename]
    variants = []

    for name in base_names:
        p = Path(name)
        variants.append(name)
        # Alternate extensions if original is .png or .jpg
        for ext in [".bmp", ".jpg", ".jpeg", ".png"]:
            if p.suffix.lower() != ext:
                variants.append(str(p.with_suffix(ext)))
                
    return list(dict.fromkeys(variants))  # Preserve order, remove duplicates


def locate_ssr_image(filename):
    """Locates the SSR image across cohort directories handling suffixes and extension swaps."""
    variants = get_filename_variants(filename)

    # 1. Check direct path with variations
    for v in variants:
        direct_path = SSR_ROOT / v
        if direct_path.exists():
            return direct_path

    # Determine cohort priority order
    suffix_match = re.search(r"\s*\((\d+)\)(?=\.[^.]+$)", filename)
    if suffix_match:
        suffix_num = suffix_match.group(1)
        priority_cohorts = [f"c{suffix_num}_processed", "v5_processed", "c1_processed", "processed"]
    else:
        priority_cohorts = ["processed", "v5_processed", "c1_processed", "c2_processed"]

    # 2. Check priority cohorts
    for cohort in priority_cohorts:
        for v in variants:
            candidate = SSR_ROOT / cohort / v
            if candidate.exists():
                return candidate

            # Handle duplicated MST folder prefix inside cohort directory
            v_path = Path(v)
            candidate_sub = SSR_ROOT / cohort / v_path
            if candidate_sub.exists():
                return candidate_sub

    # 3. Fallback check across all subfolders in SSR_ROOT
    for cohort_dir in SSR_ROOT.iterdir():
        if cohort_dir.is_dir():
            for v in variants:
                cand = cohort_dir / v
                if cand.exists():
                    return cand

                if v.startswith(f"{cohort_dir.name}/"):
                    stripped = v.replace(f"{cohort_dir.name}/", "", 1)
                    if (cohort_dir / stripped).exists():
                        return cohort_dir / stripped

    return None


def process_one(args):
    filename, row_index, landmarks_px = args

    ssr_path = locate_ssr_image(filename)
    if ssr_path is None:
        return (filename, None, "ssr_image_missing_or_unreadable")

    ssr_image = cv2.imread(str(ssr_path))
    if ssr_image is None:
        return (filename, None, "ssr_image_missing_or_unreadable")

    basename = Path(filename).stem
    mst_folder = Path(filename).parent
    out_dir = OUTPUT_ROOT / mst_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    for region_name, mask in build_region_masks(landmarks_px, ssr_image.shape).items():
        masked_image = ssr_image.copy()
        masked_image[mask == 0] = 0

        out_path = out_dir / f"{basename}_{region_name}.jpg"
        cv2.imwrite(str(out_path), masked_image)
        outputs.append((filename, region_name, str(out_path)))

    return (filename, outputs, None)


def run():
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Reading landmarks from: {LANDMARKS_PATH}")

    landmarks_array = np.load(LANDMARKS_PATH)  # (N, 468, 3)
    index_df = pd.read_csv(INDEX_PATH)
    print(f"Loaded {len(index_df)} landmark rows, landmarks array shape {landmarks_array.shape}")

    jobs = [
        (row["filename"], row["row_index"], landmarks_array[row["row_index"]])
        for _, row in index_df.iterrows()
    ]

    output_rows = []
    failures = []

    with Pool(processes=cpu_count()) as pool:
        for filename, outputs, error in tqdm(pool.imap_unordered(process_one, jobs), total=len(jobs), desc="Phase 7.3"):
            if error is not None:
                failures.append({"filename": filename, "reason": error})
            else:
                for fname, region, path in outputs:
                    output_rows.append({"filename": fname, "region": region, "output_path": path})

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(OUTPUT_INDEX_PATH, index=False)
    if failures:
        pd.DataFrame(failures).to_csv(FAILURES_PATH, index=False)

    n_success = len(index_df) - len(failures)
    print(f"\nProcessed {n_success} / {len(index_df)} images successfully")
    print(f"Failed: {len(failures)} (logged to {FAILURES_PATH.name})" if failures else "Failed: 0")
    print(f"Generated {len(output_rows)} region-masked images ({n_success} images x 5 regions)")
    print(f"Saved index to {OUTPUT_INDEX_PATH}")


if __name__ == "__main__":
    run()