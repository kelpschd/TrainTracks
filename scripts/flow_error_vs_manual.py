#!/usr/bin/env python3
"""
Tune the optical flow offline against the manual ground truth, with no ILP runs.

For consecutive annotated spots of the same track (one frame apart) it asks how well the flow predicts the next
position: the flow vector is sampled at the annotated spot in frame t, added to the spot, and compared with the
annotated spot in frame t+1. It prints the median prediction error by true step size, for the pipeline's current
flow settings and a set of alternatives, next to the no-motion and constant-velocity baselines. The aim is a flow
that predicts 10 to 20 px steps as well as it predicts small ones (the current flow is no better than "no motion"
above 10 px per frame, see docs/ground_truth.md section 4i), without getting worse for pauses and slow steps.

Each configuration recomputes the flow for the chosen frames (Farneback, as in TrainTracks.flow, with optional
changes), so it takes tens of seconds per movie per configuration.

Split guard: only movies in tuning wells (1 to 4) are processed unless --include-held-out is given; do not use that
until the rules are frozen.

Usage:
    python scripts/flow_error_vs_manual.py                                    # default movies, all configurations
    python scripts/flow_error_vs_manual.py sg1035_Well4_1016 --configs baseline win31 win51
    python scripts/flow_error_vs_manual.py --check-baseline                   # baseline must reproduce the stored flow
    python scripts/flow_error_vs_manual.py --frames 8 24                      # only frames 8 to 24 (faster)

Writes flow_error_vs_manual[_<tag>].csv (one row per configuration and step bin) to the manual GT folder.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MANUAL_DIRNAME = "20261207_FullManualGT"
ZARR_ARRAY_KEY = "s0"
TUNING_WELLS = {1, 2, 3, 4}
DEFAULT_MOVIES = ["sg100_Well1_1001", "sg1035_Well4_1016"]
STEP_BINS = [0, 2, 5, 10, 20, 1e9]
STEP_LABELS = ["0-2", "2-5", "5-10", "10-20", ">20"]

# The pipeline's current settings (FLOW_PARAMS in scripts/batch_pipeline.py) and alternatives.
BASELINE = dict(kernel_size=(16, 16), clip_limit=0.01, pyr_scale=0.6, levels=5, winsize=15, iterations=8,
                poly_n=3, poly_sigma=0.7, temporal_smoothing_sigma=0.7)
CONFIGS = {
    "baseline": dict(),
    "no_temporal_smoothing": dict(temporal_smoothing_sigma=1.0),
    "win31": dict(winsize=31),
    "win51": dict(winsize=51),
    "win31_poly7": dict(winsize=31, poly_n=7, poly_sigma=1.5),
    "levels6_pyr05": dict(levels=6, pyr_scale=0.5),
    "win31_levels6": dict(winsize=31, levels=6, pyr_scale=0.5),
    "no_clahe": dict(clahe=False),
    "preprocessed_win31": dict(winsize=31, source="preprocessed"),
    # Second round (after the first results: bigger windows on the raw image were worse, the background-subtracted
    # image with a 31 px window was a little better; small puncta may need smaller windows or a blur).
    "preprocessed_win15": dict(source="preprocessed"),
    "preprocessed_win9": dict(winsize=9, source="preprocessed"),
    "preprocessed_blur2": dict(source="preprocessed", blur_sigma=2.0),
    "preprocessed_blur3_win21": dict(winsize=21, source="preprocessed", blur_sigma=3.0),
    "preprocessed_blur2_levels6": dict(levels=6, pyr_scale=0.5, source="preprocessed", blur_sigma=2.0),
    "preprocessed_blur2_nosmooth": dict(source="preprocessed", blur_sigma=2.0, temporal_smoothing_sigma=1.0),
    # Third round: combine what worked in round 2 (background-subtracted input, small window, blur, no temporal
    # smoothing, a sixth pyramid level).
    "preprocessed_win9_nosmooth": dict(winsize=9, source="preprocessed", temporal_smoothing_sigma=1.0),
    "preprocessed_blur2_levels6_nosmooth": dict(levels=6, pyr_scale=0.5, source="preprocessed", blur_sigma=2.0,
                                                temporal_smoothing_sigma=1.0),
    "preprocessed_win9_blur2_levels6_nosmooth": dict(winsize=9, levels=6, pyr_scale=0.5, source="preprocessed",
                                                      blur_sigma=2.0, temporal_smoothing_sigma=1.0),
    "preprocessed_blur1_levels6_nosmooth": dict(levels=6, pyr_scale=0.5, source="preprocessed", blur_sigma=1.0,
                                                temporal_smoothing_sigma=1.0),
    "preprocessed_blur2_levels7_nosmooth": dict(levels=7, pyr_scale=0.5, source="preprocessed", blur_sigma=2.0,
                                                temporal_smoothing_sigma=1.0),
    "preprocessed_blur2_levels6_nosmooth_noclahe": dict(levels=6, pyr_scale=0.5, source="preprocessed", blur_sigma=2.0,
                                                         temporal_smoothing_sigma=1.0, clahe=False),
}


def well_of(movie: str) -> int:
    m = re.search(r"Well(\d+)", movie)
    if not m:
        raise ValueError(f"Cannot read the well from {movie!r}")
    return int(m.group(1))


def consecutive_pairs(manual: pd.DataFrame) -> pd.DataFrame:
    """Rows (frame t, y, x, dy, dx, prev_dy, prev_dx) for annotated steps from frame t to t+1 within one track.

    ``prev_*`` is the step into frame t (NaN when the previous annotated frame is not t-1).
    """
    rows = []
    for _, g in manual.sort_values(["particle", "frame"]).groupby("particle"):
        f, y, x = g["frame"].to_numpy(), g["y"].to_numpy(float), g["x"].to_numpy(float)
        for i in range(len(g) - 1):
            if f[i + 1] - f[i] != 1:
                continue
            prev = (y[i] - y[i - 1], x[i] - x[i - 1]) if i > 0 and f[i] - f[i - 1] == 1 else (np.nan, np.nan)
            rows.append((int(f[i]), y[i], x[i], y[i + 1] - y[i], x[i + 1] - x[i], prev[0], prev[1]))
    return pd.DataFrame(rows, columns=["t", "y", "x", "dy", "dx", "prev_dy", "prev_dx"])


def prediction_errors(pairs: pd.DataFrame, flow_of_frame) -> pd.DataFrame:
    """Per pair: true step size and the error (px) of three predictors of the next position.

    ``flow_of_frame(t)`` returns the (Y, X, 2) flow for frame t to t+1 with the last axis (dx, dy), or None.
    """
    out = []
    cache: dict[int, np.ndarray | None] = {}
    for r in pairs.itertuples(index=False):
        t = int(r.t)
        if t not in cache:
            cache[t] = flow_of_frame(t)
        fl = cache[t]
        if fl is None:
            continue
        Y, X = fl.shape[:2]
        yi, xi = min(max(int(round(r.y)), 0), Y - 1), min(max(int(round(r.x)), 0), X - 1)
        fdx, fdy = fl[yi, xi]
        true = np.array([r.dy, r.dx])
        out.append(dict(
            step=float(np.linalg.norm(true)),
            err_zero=float(np.linalg.norm(true)),
            err_flow=float(np.linalg.norm(true - np.array([fdy, fdx]))),
            err_cv=float(np.linalg.norm(true - np.array([r.prev_dy, r.prev_dx]))) if np.isfinite(r.prev_dy) else np.nan,
        ))
    return pd.DataFrame(out)


def summarize_errors(err: pd.DataFrame) -> pd.DataFrame:
    """Median error by true step bin for the three predictors, plus an 'all' row and the share within 12 px."""
    err = err.copy()
    err["bin"] = pd.cut(err["step"], STEP_BINS, labels=STEP_LABELS, include_lowest=True)
    rows = []
    for label, g in list(err.groupby("bin", observed=True)) + [("all", err)]:
        rows.append(dict(step_bin=label, pairs=len(g),
                         no_motion=g["err_zero"].median(), flow=g["err_flow"].median(),
                         const_velocity=g["err_cv"].median(),
                         flow_within_12px=float((g["err_flow"] < 12).mean())))
    return pd.DataFrame(rows)


def compute_flow(gray: np.ndarray, p: dict, frames: range) -> dict[int, np.ndarray]:
    """Farneback flow as in TrainTracks.flow (global min-max to 8 bit, optional CLAHE, temporal smoothing),
    returned for the transitions t -> t+1 with t in ``frames``. ``gray`` is (T, Y, X)."""
    import cv2
    from skimage.exposure import equalize_adapthist

    lo, hi = gray.min(), gray.max()
    norm = np.zeros(gray.shape, np.uint8) if hi == lo else ((gray - lo) / (hi - lo) * 255).astype(np.uint8)

    def prep(frame):
        if p.get("blur_sigma"):
            frame = cv2.GaussianBlur(frame, (0, 0), p["blur_sigma"])  # makes small puncta big enough for larger steps
        if not p.get("clahe", True):
            return frame
        return (equalize_adapthist(frame, kernel_size=list(p["kernel_size"]), clip_limit=p["clip_limit"]) * 255).astype(np.uint8)

    first = min(frames)
    prev = prep(norm[first])
    prev_flow, out = None, {}
    for t in range(first, max(frames) + 1):
        curr = prep(norm[t + 1])
        flow = cv2.calcOpticalFlowFarneback(prev, curr, None, pyr_scale=p["pyr_scale"], levels=p["levels"],
                                            winsize=p["winsize"], iterations=p["iterations"], poly_n=p["poly_n"],
                                            poly_sigma=p["poly_sigma"], flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
        if prev_flow is not None:
            s = p["temporal_smoothing_sigma"]
            flow = s * flow + (1.0 - s) * prev_flow
        out[t] = flow.astype(np.float32)
        prev, prev_flow = curr, flow
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movies", nargs="*", help=f"Movie ids (default: {', '.join(DEFAULT_MOVIES)})")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"), default=(0, 31),
                    help="First and last frame t of the transitions t -> t+1 to use (default 0 31)")
    ap.add_argument("--check-baseline", action="store_true",
                    help="Compare the baseline flow with the stored flow.zarr of the first movie and stop")
    ap.add_argument("--tag", default="", help="Added to the output file name, so a second run does not overwrite the first")
    ap.add_argument("--include-held-out", action="store_true")
    ap.add_argument("--raw-root", type=Path)
    ap.add_argument("--results-root", type=Path)
    ap.add_argument("--manual-dir", type=Path)
    args = ap.parse_args()

    from TrainTracks.config import load_paths

    paths = load_paths(args.raw_root, args.results_root, require=False)
    raw_root = Path(args.raw_root or (paths.raw_root if paths else "")).expanduser().resolve()
    if not raw_root.is_dir():
        raise SystemExit("Cannot find the raw folder: pass --raw-root or set up TrainTracks.toml")
    results_root = Path(args.results_root or paths.results_root) if (args.results_root or paths) else None
    manual_dir = (args.manual_dir or raw_root.parent / DEFAULT_MANUAL_DIRNAME).expanduser().resolve()

    movies = args.movies or DEFAULT_MOVIES
    refused = [m for m in movies if well_of(m) not in TUNING_WELLS and not args.include_held_out]
    if refused:
        print(f"Skipping held-out movies (use --include-held-out only after the rules are frozen): {refused}")
    movies = [m for m in movies if m not in refused]
    if not movies:
        raise SystemExit("No movies to process.")

    import zarr

    frames = range(args.frames[0], args.frames[1] + 1)
    tables, all_rows = {}, []
    for movie in movies:
        manual = pd.read_csv(manual_dir / f"{movie}.csv")[["particle", "frame", "y", "x"]]
        img = np.asarray(zarr.open_group(str(raw_root / f"{movie}.zarr"), mode="r")[ZARR_ARRAY_KEY])
        raw_gray = img[:, 0]
        pre_gray = None
        pairs = consecutive_pairs(manual)
        pairs = pairs[pairs["t"].isin(list(frames))]
        print(f"\n=== {movie}: {len(pairs)} annotated consecutive pairs in frames {frames.start}-{frames.stop - 1}")
        for name in args.configs:
            p = {**BASELINE, **CONFIGS[name]}
            if p.get("source") == "preprocessed":
                if pre_gray is None:
                    from TrainTracks.detection import preprocess_stack

                    pre_gray = preprocess_stack(img, blob_channel=0, mask_channel=0, median_filter_size=10,
                                                min_object_size=400, dilation_radius=5, apply_mask=False)
                gray = pre_gray
            else:
                gray = raw_gray
            t0 = time.time()
            flows = compute_flow(gray, p, frames)
            if args.check_baseline and name == "baseline" and results_root is not None:
                stored_flow = zarr.open_group(str(results_root / movie / "flow.zarr"), mode="r")["flow_raw"]
                # Frame 0 has no previous flow, so it does not exercise the temporal smoothing; also check later frames.
                checks = sorted({frames.start, min(frames.start + 1, frames.stop - 1), frames.stop - 1})
                print("baseline versus the stored flow.zarr (max abs difference; 0 means identical to the pipeline's flow):")
                for t in checks:
                    print(f"  frame {t:2d}: {np.abs(np.asarray(stored_flow[t]) - flows[t]).max():.6f}")
                if frames.start != 0:
                    print("Note: the pipeline starts its temporal smoothing at frame 0, so frames after a later "
                          "start can differ slightly; use --frames 0 31 for an exact check.")
                return
            err = prediction_errors(pairs, lambda t, f=flows: f.get(t))
            tables[(movie, name)] = err
            print(f"  {name:22s} {len(err):5d} pairs, {time.time() - t0:5.0f} s")
    print()
    for name in args.configs:
        err = pd.concat([tables[(m, name)] for m in movies], ignore_index=True)
        s = summarize_errors(err)
        s.insert(0, "config", name)
        all_rows.append(s)
    result = pd.concat(all_rows, ignore_index=True)
    show = result.pivot(index="config", columns="step_bin", values="flow").reindex(index=args.configs)[STEP_LABELS + ["all"]]
    print(f"Median error of the flow prediction in px, by true step size (px per frame), pooled over {', '.join(movies)}:")
    print(show.round(1).to_string())
    ref = result[result.config == args.configs[0]].set_index("step_bin")
    print("\nBaselines (same pairs):")
    print(ref[["pairs", "no_motion", "const_velocity"]].reindex(STEP_LABELS + ["all"]).round(1).to_string())
    print("\nShare of pairs with flow error under 12 px:")
    print(result.pivot(index="config", columns="step_bin", values="flow_within_12px").reindex(index=args.configs)[STEP_LABELS + ["all"]].round(2).to_string())
    out = manual_dir / (f"flow_error_vs_manual_{args.tag}.csv" if args.tag else "flow_error_vs_manual.csv")
    result.assign(movies=",".join(movies)).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
