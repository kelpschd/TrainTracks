#!/usr/bin/env python3
"""
Detection recall against the manual ground truth, over LoG thresholds and density-filter settings.

Separates three reasons a manual spot has no detection: the LoG threshold is too high, the density filter
(``filter_dense_blobs``) removes it, or the spot is too faint or too far from any blob to be found at all.
For each movie the detection step is re-run from the raw zarr with the pipeline's own preprocessing and LoG
code (``TrainTracks.detection``), at each threshold, WITHOUT the density filter and with it at several N.
Recall is the share of manual spots with at least one detection within ``--radius`` px in the same frame.
It also reports the preprocessed intensity at manual spots that were and were not detected at the base setting.

Split guard: by default only movies in tuning wells (1 to 4) are processed, as agreed in docs/ground_truth.md.
Held-out wells (5 to 8) are refused unless --include-held-out is given; do not use it until the rules are frozen.

Takes about 25 to 60 s per movie per threshold. Writes <out-dir>/detection_recall_vs_manual.csv.

Usage:
    python scripts/detection_recall_vs_manual.py                         # all annotated tuning movies
    python scripts/detection_recall_vs_manual.py sg1035_Well4_1016 --thresholds 0.0001 0.00017 0.00025
    python scripts/detection_recall_vs_manual.py --filter-n 5 10 20 --radius 10

Paths come from TrainTracks.toml / environment (see TrainTracks.config); override with --raw-root,
--manual-dir, --out-dir.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MANUAL_DIRNAME = "20261207_FullManualGT"
ZARR_ARRAY_KEY = "s0"
TUNING_WELLS = {1, 2, 3, 4}          # held-out wells: 5, 6, 7, 8 (docs/ground_truth.md)
DEFAULT_THRESHOLDS = (0.00005, 0.0001, 0.00013, 0.00017, 0.00021, 0.0003)
BASE_THRESHOLD = 0.00017
DEFAULT_DETECTION = dict(
    blob_channel=0, mask_channel=0, median_filter_size=10, min_object_size=400, mask_dilation_radius=5,
    apply_mask=False, min_sigma=1, max_sigma=3, gaussian_sigma=1, use_gaussian_blur=False, normalize=False,
    bin_size=5, blob_filter=5,
)


def well_of(movie: str) -> int:
    m = re.search(r"Well(\d+)", movie)
    if not m:
        raise ValueError(f"Cannot read the well from {movie!r}")
    return int(m.group(1))


def is_tuning(movie: str) -> bool:
    return well_of(movie) in TUNING_WELLS


def recall(manual: pd.DataFrame, det: pd.DataFrame, radius: float) -> float:
    """Share of manual spots (frame, y, x) with a detection within ``radius`` px in the same frame."""
    if len(manual) == 0:
        return float("nan")
    if len(det) == 0:
        return 0.0
    by_frame = {int(f): g[["y", "x"]].to_numpy(float) for f, g in det.groupby("frame")}
    hit = 0
    for f, y, x in manual[["frame", "y", "x"]].itertuples(index=False):
        pts = by_frame.get(int(f))
        if pts is not None and np.min(np.hypot(pts[:, 0] - y, pts[:, 1] - x)) <= radius:
            hit += 1
    return hit / len(manual)


def spot_detected(manual: pd.DataFrame, det: pd.DataFrame, radius: float) -> np.ndarray:
    """Boolean array: for each manual spot, is there a detection within ``radius`` px in the same frame."""
    by_frame = {int(f): g[["y", "x"]].to_numpy(float) for f, g in det.groupby("frame")} if len(det) else {}
    out = np.zeros(len(manual), dtype=bool)
    for i, (f, y, x) in enumerate(manual[["frame", "y", "x"]].itertuples(index=False)):
        pts = by_frame.get(int(f))
        out[i] = pts is not None and bool(np.min(np.hypot(pts[:, 0] - y, pts[:, 1] - x)) <= radius)
    return out


def local_max_intensity(pre: np.ndarray, manual: pd.DataFrame, half: int = 3) -> np.ndarray:
    """Largest preprocessed value within ``half`` px of each manual spot."""
    T, Y, X = pre.shape
    out = np.empty(len(manual))
    for i, (f, y, x) in enumerate(manual[["frame", "y", "x"]].itertuples(index=False)):
        t = min(max(int(f), 0), T - 1)
        y0, y1 = max(int(round(y)) - half, 0), min(int(round(y)) + half + 1, Y)
        x0, x1 = max(int(round(x)) - half, 0), min(int(round(x)) + half + 1, X)
        out[i] = float(pre[t, y0:y1, x0:x1].max()) if y1 > y0 and x1 > x0 else np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movies", nargs="*", help="Movie ids (default: every annotated tuning movie)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--filter-n", type=int, nargs="+", default=[5, 10, 20],
                    help="Density-filter N values to test besides 'no filter' (bin size 5 px)")
    ap.add_argument("--radius", type=float, default=10.0)
    ap.add_argument("--include-held-out", action="store_true",
                    help="Allow movies in held-out wells (5 to 8). Do not use until the rules are frozen.")
    ap.add_argument("--raw-root", type=Path)
    ap.add_argument("--results-root", type=Path)
    ap.add_argument("--manual-dir", type=Path)
    ap.add_argument("--out-dir", type=Path, help="Where to write the CSV (default: the manual GT folder)")
    args = ap.parse_args()

    from TrainTracks.config import load_paths

    paths = load_paths(args.raw_root, args.results_root, require=False)
    raw_root = Path(args.raw_root or (paths.raw_root if paths else "")).expanduser().resolve()
    if not raw_root.is_dir():
        raise SystemExit("Cannot find the raw folder: pass --raw-root or set up TrainTracks.toml")
    results_root = paths.results_root if paths else None
    manual_dir = (args.manual_dir or raw_root.parent / DEFAULT_MANUAL_DIRNAME).expanduser().resolve()
    out_dir = (args.out_dir or manual_dir).expanduser().resolve()

    movies = args.movies or sorted(
        p.stem for p in manual_dir.glob("*.csv") if not p.stem.startswith(("old_gt_review_", "pipeline_review_"))
    )
    refused = [m for m in movies if not is_tuning(m) and not args.include_held_out]
    if refused:
        print(f"Skipping held-out movies (use --include-held-out only after the rules are frozen): {refused}")
    movies = [m for m in movies if m not in refused]
    if not movies:
        raise SystemExit("No movies to process.")

    import zarr
    from TrainTracks.detection import detect_blobs_in_stack, filter_dense_blobs, preprocess_stack

    rows = []
    for movie in movies:
        manual = pd.read_csv(manual_dir / f"{movie}.csv")[["frame", "y", "x"]]
        params = dict(DEFAULT_DETECTION)
        if results_root is not None and (results_root / movie / "metadata.json").exists():
            stored = json.loads((results_root / movie / "metadata.json").read_text()).get("detection_params", {})
            params.update({k: stored[k] for k in DEFAULT_DETECTION if k in stored})
        img = np.asarray(zarr.open_group(str(raw_root / f"{movie}.zarr"), mode="r")[ZARR_ARRAY_KEY])
        pre = preprocess_stack(
            img, blob_channel=params["blob_channel"], mask_channel=params["mask_channel"],
            median_filter_size=params["median_filter_size"], min_object_size=params["min_object_size"],
            dilation_radius=params["mask_dilation_radius"], apply_mask=params["apply_mask"],
        )
        n_frames = pre.shape[0]
        print(f"\n=== {movie}: {len(manual)} manual spots, {n_frames} frames")
        base_det = None
        for thr in sorted(args.thresholds):
            blobs = detect_blobs_in_stack(
                pre, threshold=thr, min_sigma=params["min_sigma"], max_sigma=params["max_sigma"],
                gaussian_sigma=params["gaussian_sigma"], normalize=params["normalize"],
                use_gaussian_blur=params["use_gaussian_blur"],
            )
            if len(blobs) == 0:
                blobs = pd.DataFrame(columns=["frame", "x", "y", "size"])
            settings = [("none", blobs)] + [
                (f"N={n}", filter_dense_blobs(blobs, bin_size=params["bin_size"], blob_filter=n)) for n in args.filter_n
            ]
            for label, det in settings:
                rows.append(dict(movie=movie, threshold=thr, density_filter=label, detections=len(det),
                                 per_frame=round(len(det) / n_frames), recall=recall(manual, det, args.radius)))
            if abs(thr - BASE_THRESHOLD) < 1e-9:
                base_det = dict(settings).get(f"N={params['blob_filter']}")
        table = pd.DataFrame([r for r in rows if r["movie"] == movie])
        print(table.pivot(index="threshold", columns="density_filter", values="recall").round(2).to_string())
        print("(detections per frame at the same settings)")
        print(table.pivot(index="threshold", columns="density_filter", values="per_frame").to_string())

        if base_det is not None:
            inten = local_max_intensity(pre, manual)
            hit = spot_detected(manual, base_det, args.radius)
            q = lambda a: np.percentile(a, [10, 25, 50, 75]).round(0).tolist() if len(a) else []
            print(f"\nPreprocessed intensity near manual spots at the base setting (threshold {BASE_THRESHOLD}, "
                  f"N={params['blob_filter']}), quantiles 10/25/50/75:")
            print(f"  detected   ({hit.sum()}): {q(inten[hit])}")
            print(f"  undetected ({(~hit).sum()}): {q(inten[~hit])}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "detection_recall_vs_manual.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
