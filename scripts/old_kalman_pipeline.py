#!/usr/bin/env python3
"""
Re-run the OLD Kalman pipeline (preprocess, LoG, density filter, Kalman linking, track filters) per movie, with the
per-movie parameters it used originally, and check the result against the old manually validated tracks.

This is the automatic half of the "Kalman filter + manual pruning" arm. The old manual step was: view the automatic
tracks in napari and keep a list of good track ids (``good_track_list``). So the old validated tracks should be a
subset of what this script regenerates, with the same ``particle`` ids and (if the old tracks were not edited) the
same positions. The script writes the unpruned tracks (arm B, Kalman without pruning) and reports how well the old
validated tracks (arm C, pruned) are reproduced.

Code follows ``Kalman_tracker_20250716.ipynb`` step by step (same functions, same Kalman settings: R = 5 I,
P = 1000 I, Q = 0.1 I, constant-velocity model, greedy nearest-prediction assignment, positions recorded as the
filter estimate). It needs the notebook's libraries: nd2 (or zarr), scikit-image, scipy, dask, filterpy, trackpy,
shapely.

Three subcommands (the third, ``link-from-blobs``, links the detections of another run, for benchmark arm F):

  extract-params   Read the parameters each movie was run with from the old validated-track CSVs
                   (<old-root>/<movie>_valid_tracks.csv) and write ground_truth/old_pipeline_params.csv.
                   Pure pandas; no imaging libraries needed.
  run              Re-run the pipeline for the movies in that table and compare with the old validated tracks.

Usage:
    python scripts/old_kalman_pipeline.py extract-params --old-root <experiment>/tracking_results_old
    python scripts/old_kalman_pipeline.py run                                  # the 16 tuning-well movies
    python scripts/old_kalman_pipeline.py run sg100_Well1_1001 --save-prefilter
    python scripts/old_kalman_pipeline.py link-from-blobs --blobs-from "$DS/results_t00013_n10_e36_fw9b2l6ns" <movies...>
    python scripts/old_kalman_pipeline.py run --source zarr --skip-existing

Outputs (default folder <raw-root>/../armB_kalman_unpruned/):
    <movie>_kalman_tracks.csv         unpruned tracks after both filters (columns as in the old files)
    <movie>_kalman_prefilter.csv      raw Kalman output before the displacement and crossing filters (--save-prefilter)
    reproduction_summary.csv          one row per movie: counts at each stage and the match to the old validated tracks
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PARAMS_CSV = REPO / "ground_truth" / "old_pipeline_params.csv"
ZARR_ARRAY_KEY = "s0"
TUNING_WELLS = {1, 2, 3, 4}   # held-out wells are 5 to 8 (docs/ground_truth.md)


def _is_tuning(movie: str) -> bool:
    m = re.search(r"Well(\d+)", movie)
    return bool(m) and int(m.group(1)) in TUNING_WELLS

# Parameter columns exactly as they appear in the old *_valid_tracks.csv files.
PARAM_COLS = [
    "image_name", "image_index",
    "preprocess_blob_channel", "preprocess_mask_channel", "preprocess_apply_mask",
    "preprocess_median_filter_size", "preprocess_min_object_size", "preprocess_dilation_radius",
    "detect_threshold", "detect_min_sigma", "detect_max_sigma", "detect_gaussian_sigma", "detect_normalize",
    "filter_bin_size", "filter_blob_filter",
    "kalman_max_distance", "kalman_max_missed",
    "displacement_displacement_threshold", "displacement_min_frames",
    "self_intersections_max_crossings",
]


# --------------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------------
def extract_params(old_root: Path) -> pd.DataFrame:
    """One row per movie with the parameters recorded in its old validated-track CSV (must be constant per file)."""
    rows, problems = [], []
    for f in sorted(Path(old_root).glob("*_valid_tracks.csv")):
        d = pd.read_csv(f)
        missing = [c for c in PARAM_COLS if c not in d.columns]
        if missing:
            problems.append(f"{f.name}: missing columns {missing}")
            continue
        uniq = d[PARAM_COLS].drop_duplicates()
        if len(uniq) != 1:
            problems.append(f"{f.name}: {len(uniq)} different parameter sets in one file")
            continue
        row = uniq.iloc[0].to_dict()
        row["movie"] = f.name[: -len("_valid_tracks.csv")]
        row["n_valid_tracks"] = int(d["particle"].nunique())
        row["n_valid_spots"] = int(len(d))
        row["valid_particle_ids"] = " ".join(str(int(p)) for p in sorted(d["particle"].unique()))
        rows.append(row)
    if problems:
        raise SystemExit("Cannot extract parameters:\n  " + "\n  ".join(problems))
    cols = ["movie"] + PARAM_COLS + ["n_valid_tracks", "n_valid_spots", "valid_particle_ids"]
    return pd.DataFrame(rows)[cols]


# --------------------------------------------------------------------------------------------------
# Pipeline steps (verbatim logic from Kalman_tracker_20250716.ipynb)
# --------------------------------------------------------------------------------------------------
def preprocess_stack_with_mask(img_stack, blob_channel, mask_channel, median_filter_size, min_object_size,
                               dilation_radius, apply_mask):
    from scipy import ndimage as ndi
    from scipy.ndimage import median_filter
    from skimage import filters, morphology
    from skimage.morphology import disk

    mean_proj = np.mean(img_stack[:, blob_channel], axis=0)
    background = median_filter(mean_proj, size=median_filter_size)
    preprocessed_stack = np.stack(
        [np.clip(frame - background, 0, None).astype(np.uint16) for frame in img_stack[:, blob_channel]]
    )
    if apply_mask:
        ch_mask_proj = np.max(img_stack[:, mask_channel], axis=0)
        thresh = filters.threshold_otsu(ch_mask_proj)
        binary = ch_mask_proj > thresh
        filled = ndi.binary_fill_holes(binary)
        large = morphology.remove_small_objects(filled, min_size=min_object_size)
        dilated = morphology.binary_dilation(large, disk(dilation_radius))
        preprocessed_stack *= dilated.astype(np.uint16)
    return preprocessed_stack


def detect_blobs_in_stack(image_stack, threshold, min_sigma, max_sigma, gaussian_sigma, normalize):
    from dask import compute, delayed
    from skimage.feature import blob_log

    @delayed
    def process_frame(t, frame):
        if normalize:
            frame = (frame - np.min(frame)) / (np.max(frame) - np.min(frame) + 1e-8)
        blobs = blob_log(frame, min_sigma=min_sigma, max_sigma=max_sigma, threshold=threshold)
        return [{"frame": t, "x": x, "y": y, "size": sigma * np.sqrt(2)} for y, x, sigma in blobs]

    results = compute(*[process_frame(t, frame) for t, frame in enumerate(image_stack)])
    positions = [entry for sublist in results for entry in sublist]
    return pd.DataFrame(positions, columns=["frame", "x", "y", "size"])


def filter_dense_blobs(blob_df, bin_size, blob_filter):
    rounded = blob_df.copy()
    rounded["x_rounded"] = (rounded["x"] // bin_size * bin_size).astype(int)
    rounded["y_rounded"] = (rounded["y"] // bin_size * bin_size).astype(int)
    counts = rounded.groupby(["x_rounded", "y_rounded"]).size().reset_index(name="count")
    merged = rounded.merge(counts, on=["x_rounded", "y_rounded"])
    return merged[merged["count"] < blob_filter].reset_index(drop=True)


def kalman_track_blobs(all_blobs, max_distance, max_missed):
    from filterpy.kalman import KalmanFilter
    from scipy.spatial import cKDTree

    class KalmanTrack:
        def __init__(self, initial_detection, particle_id, frame, max_missed):
            x, y = initial_detection
            self.kf = KalmanFilter(dim_x=4, dim_z=2)
            dt = 1
            self.kf.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
            self.kf.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
            self.kf.R *= 5
            self.kf.P *= 1000
            self.kf.Q = np.eye(4) * 0.1
            self.kf.x = np.array([x, y, 0, 0])
            self.id = particle_id
            self.history = [{"frame": frame, "x": x, "y": y, "particle": self.id}]
            self.missed = 0
            self.max_missed = max_missed

        def predict(self):
            self.kf.predict()
            return self.kf.x[:2]

        def update(self, detection, frame):
            self.kf.update(np.array(detection))
            x, y = self.kf.x[:2]
            self.history.append({"frame": frame, "x": x, "y": y, "particle": self.id})
            self.missed = 0

        def mark_missed(self):
            self.missed += 1

        def is_dead(self):
            return self.missed > self.max_missed

    active_tracks, finished_tracks, next_id = [], [], 0
    for frame, detections in all_blobs.groupby("frame"):
        detected_positions = detections[["x", "y"]].to_numpy()
        predictions = [track.predict() for track in active_tracks]
        assigned = set()
        if len(predictions) > 0 and len(detected_positions) > 0:
            tree = cKDTree(detected_positions)
            for i, pred in enumerate(predictions):
                dist, idx = tree.query(pred, distance_upper_bound=max_distance)
                if idx != len(detected_positions) and idx not in assigned:
                    active_tracks[i].update(detected_positions[idx], frame)
                    assigned.add(idx)
                else:
                    active_tracks[i].mark_missed()
        else:
            for track in active_tracks:
                track.mark_missed()
        for i, pos in enumerate(detected_positions):
            if i not in assigned:
                active_tracks.append(KalmanTrack(pos, next_id, frame, max_missed))
                next_id += 1
        still_alive = []
        for track in active_tracks:
            (finished_tracks if track.is_dead() else still_alive).append(track)
        active_tracks = still_alive
    finished_tracks.extend(active_tracks)
    return pd.DataFrame([row for track in finished_tracks for row in track.history])


def filter_tracks_by_net_displacement(tracks_df, displacement_threshold, min_frames):
    import trackpy as tp

    filtered_tracks = tp.filter_stubs(tracks_df, threshold=min_frames).reset_index(drop=True)
    displacements = []
    for pid, group in filtered_tracks.groupby("particle"):
        start = group.iloc[0][["x", "y"]].values
        end = group.iloc[-1][["x", "y"]].values
        displacements.append({"particle": pid, "net_displacement": np.linalg.norm(end - start)})
    displacement_df = pd.DataFrame(displacements)
    valid = displacement_df.loc[displacement_df["net_displacement"] > displacement_threshold, "particle"]
    return filtered_tracks[filtered_tracks["particle"].isin(valid)].reset_index(drop=True)


def count_self_intersections(track_df):
    from shapely.geometry import LineString

    results = []
    for pid, group in track_df.groupby("particle"):
        coords = group[["x", "y"]].values
        if len(coords) < 2:
            results.append({"particle": pid, "self_intersections": 0})
            continue
        segments = [LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]
        n = 0
        for i, seg1 in enumerate(segments):
            for j in range(i + 2, len(segments)):
                if seg1.crosses(segments[j]):
                    n += 1
        results.append({"particle": pid, "self_intersections": n})
    return pd.DataFrame(results)


def filter_tracks_by_intersection_count(tracks_df, max_crossings):
    intersection_df = count_self_intersections(tracks_df)
    valid = intersection_df.loc[intersection_df["self_intersections"] <= max_crossings, "particle"]
    return tracks_df[tracks_df["particle"].isin(valid)].reset_index(drop=True)


def run_old_pipeline(img_array, p: dict) -> dict[str, pd.DataFrame]:
    """The notebook's automatic steps for one movie. ``p`` is one row of the parameter table."""
    pre = preprocess_stack_with_mask(
        img_array, blob_channel=int(p["preprocess_blob_channel"]), mask_channel=int(p["preprocess_mask_channel"]),
        median_filter_size=int(p["preprocess_median_filter_size"]), min_object_size=int(p["preprocess_min_object_size"]),
        dilation_radius=int(p["preprocess_dilation_radius"]), apply_mask=bool(p["preprocess_apply_mask"]),
    )
    blobs = detect_blobs_in_stack(
        pre, threshold=float(p["detect_threshold"]), min_sigma=p["detect_min_sigma"], max_sigma=p["detect_max_sigma"],
        gaussian_sigma=p["detect_gaussian_sigma"], normalize=bool(p["detect_normalize"]),
    )
    filtered_blobs = filter_dense_blobs(blobs, bin_size=int(p["filter_bin_size"]), blob_filter=int(p["filter_blob_filter"]))
    kalman = kalman_track_blobs(filtered_blobs, max_distance=float(p["kalman_max_distance"]),
                                max_missed=int(p["kalman_max_missed"]))
    disp = filter_tracks_by_net_displacement(
        kalman, displacement_threshold=float(p["displacement_displacement_threshold"]),
        min_frames=int(p["displacement_min_frames"]),
    )
    final = filter_tracks_by_intersection_count(disp, max_crossings=int(p["self_intersections_max_crossings"]))
    return {"n_blobs_raw": len(blobs), "n_blobs_filtered": len(filtered_blobs), "kalman": kalman, "displacement": disp,
            "final": final}


def run_from_blobs(blobs: pd.DataFrame, p: dict, cleaning: str) -> dict:
    """Kalman linking on a ready-made detection list (columns frame, x, y), then one of two track-cleaning rules.

    ``cleaning="old"`` applies the notebook's filters (net displacement, self-intersections); ``cleaning="pipeline"``
    applies the TrainTracks rule (span of at least 5 frames, turn incoherence below 1.4 rad), so that only the linker
    differs from the ILP arms.
    """
    kalman = kalman_track_blobs(blobs, max_distance=float(p["kalman_max_distance"]),
                                max_missed=int(p["kalman_max_missed"]))
    if cleaning == "old":
        disp = filter_tracks_by_net_displacement(
            kalman, displacement_threshold=float(p["displacement_displacement_threshold"]),
            min_frames=int(p["displacement_min_frames"]),
        )
        final = filter_tracks_by_intersection_count(disp, max_crossings=int(p["self_intersections_max_crossings"]))
    elif cleaning == "pipeline":
        from TrainTracks.scoring import score_all, select_clean_tracks

        track_df = kalman[["particle", "frame", "y", "x"]].copy()
        track_df["frame"] = track_df["frame"].astype(int)
        feats = score_all(track_df, lambda t, y, x: (0.0, 0.0))   # the cleaning rule does not use the flow features
        kept, _flagged, _short = select_clean_tracks(track_df, feats)
        final = kept[["frame", "x", "y", "particle"]].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown cleaning {cleaning!r} (use 'pipeline' or 'old')")
    return {"n_blobs": len(blobs), "kalman": kalman, "final": final}


# --------------------------------------------------------------------------------------------------
# Reproduction check (pure pandas)
# --------------------------------------------------------------------------------------------------
def compare_to_valid(auto: pd.DataFrame, valid: pd.DataFrame, tol: float = 1e-6) -> dict:
    """How well the regenerated tracks ``auto`` reproduce the old validated tracks ``valid`` (both frame, x, y, particle).

    Reports by track id (the old pruning kept a list of ids, so ids should survive) and, independent of ids, how many
    validated spots appear anywhere in the regenerated tracks at the same frame and position.
    """
    out = dict(valid_tracks=int(valid["particle"].nunique()), valid_spots=int(len(valid)),
               auto_tracks=int(auto["particle"].nunique()), auto_spots=int(len(auto)))
    ids_auto = set(auto["particle"].unique())
    out["valid_ids_present"] = int(sum(1 for p in valid["particle"].unique() if p in ids_auto))
    merged = valid.merge(auto, on=["particle", "frame"], suffixes=("_valid", "_auto"), how="left")
    same = (
        merged["x_auto"].notna()
        & ((merged["x_valid"] - merged["x_auto"]).abs() <= tol)
        & ((merged["y_valid"] - merged["y_auto"]).abs() <= tol)
    )
    out["spots_identical_by_id"] = int(same.sum())
    per_track = merged.assign(same=same).groupby("particle")["same"].all()
    out["tracks_identical_by_id"] = int(per_track.sum())
    both = merged.dropna(subset=["x_auto"])
    out["max_abs_diff_px"] = float(
        np.nanmax(np.hypot(both["x_valid"] - both["x_auto"], both["y_valid"] - both["y_auto"]))) if len(both) else float("nan")
    key = lambda d: set(zip(d["frame"].astype(int), d["x"].round(4), d["y"].round(4)))  # noqa: E731
    found = key(valid) & key(auto)
    out["spots_found_any_id"] = int(len(found))
    return out


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def _cmd_extract(args) -> None:
    table = extract_params(args.old_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    varying = [c for c in PARAM_COLS if c not in ("image_name", "image_index") and table[c].nunique() > 1]
    print(f"Wrote {args.out}: {len(table)} movies; parameters that vary between movies: {varying or 'none'}")
    print(table[["movie", "detect_threshold", "n_valid_tracks"]].to_string(index=False))


def _load_movie(movie: str, source: str, raw_root: Path) -> np.ndarray:
    if source == "nd2":
        import nd2

        return nd2.imread(raw_root / f"{movie}.nd2")
    import zarr

    return np.asarray(zarr.open_group(str(raw_root / f"{movie}.zarr"), mode="r")[ZARR_ARRAY_KEY])


def _cmd_run(args) -> None:
    params = pd.read_csv(args.params)
    movies = args.movies or params["movie"].tolist()
    unknown = [m for m in movies if m not in set(params["movie"])]
    if unknown:
        raise SystemExit(f"Not in {args.params.name}: {unknown}")
    held_out = [m for m in movies if not _is_tuning(m)]
    if held_out and not args.include_held_out:
        print(f"Skipping {len(held_out)} held-out movie(s) (wells 5 to 8); use --include-held-out only after the "
              f"rules are frozen: {held_out}")
        movies = [m for m in movies if m not in held_out]
    if not movies:
        raise SystemExit("No movies to run.")

    raw_root = args.raw_root
    if raw_root is None:
        from TrainTracks.config import load_paths

        paths = load_paths(require=False)
        raw_root = paths.raw_root if paths else None
    if raw_root is None:
        raise SystemExit("Pass --raw-root or set up TrainTracks.toml")
    raw_root = Path(raw_root).expanduser().resolve()
    out_dir = (args.out_dir or raw_root.parent / "armB_kalman_unpruned").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    old_root = args.old_root or (raw_root.parent / "tracking_results_old")
    summary_path = out_dir / "reproduction_summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    for movie in movies:
        out_csv = out_dir / f"{movie}_kalman_tracks.csv"
        if args.skip_existing and out_csv.exists():
            print(f"{movie}: exists, skipped")
            continue
        p = params.set_index("movie").loc[movie].to_dict()
        t0 = time.time()
        img = _load_movie(movie, args.source, raw_root)
        res = run_old_pipeline(img, p)
        final = res["final"].copy()
        for col in PARAM_COLS:  # same metadata columns as the old files
            final[col] = p[col]
        final.to_csv(out_csv, index=False)
        if args.save_prefilter:
            res["kalman"].to_csv(out_dir / f"{movie}_kalman_prefilter.csv", index=False)

        row = dict(movie=movie, seconds=round(time.time() - t0, 1), detect_threshold=p["detect_threshold"],
                   n_blobs_raw=res["n_blobs_raw"], n_blobs_after_density_filter=res["n_blobs_filtered"],
                   n_tracks_kalman=int(res["kalman"]["particle"].nunique()),
                   n_tracks_after_displacement=int(res["displacement"]["particle"].nunique()),
                   n_tracks_final=int(final["particle"].nunique()))
        valid_csv = Path(old_root) / f"{movie}_valid_tracks.csv"
        if valid_csv.exists():
            valid = pd.read_csv(valid_csv)[["frame", "x", "y", "particle"]]
            row.update({f"check_{k}": v for k, v in compare_to_valid(final[["frame", "x", "y", "particle"]], valid).items()})
        summary = pd.concat([summary[summary.get("movie", pd.Series(dtype=str)) != movie], pd.DataFrame([row])],
                            ignore_index=True)
        summary.to_csv(summary_path, index=False)
        print(json.dumps(row, default=float))
    print(f"\nSummary: {summary_path}")


def _cmd_link_from_blobs(args) -> None:
    """Benchmark arm F: the Kalman linker on the detections another run already produced (its blobs.csv)."""
    params = pd.read_csv(args.params)
    movies = args.movies or params["movie"].tolist()
    unknown = [m for m in movies if m not in set(params["movie"])]
    if unknown:
        raise SystemExit(f"Not in {args.params.name}: {unknown}")
    held_out = [m for m in movies if not _is_tuning(m)]
    if held_out and not args.include_held_out:
        print(f"Skipping {len(held_out)} held-out movie(s) (wells 5 to 8); use --include-held-out only after the "
              f"rules are frozen: {held_out}")
        movies = [m for m in movies if m not in held_out]
    if not movies:
        raise SystemExit("No movies to run.")
    blobs_root = Path(args.blobs_from).expanduser().resolve()
    suffix = "" if args.cleaning == "pipeline" else "_oldfilters"
    out_dir = (args.out_dir or blobs_root.parent / f"armF_kalman_same_detections{suffix}").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "link_summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    for movie in movies:
        out_csv = out_dir / f"{movie}_kalman_tracks.csv"
        if args.skip_existing and out_csv.exists():
            print(f"{movie}: exists, skipped")
            continue
        blobs_csv = blobs_root / movie / "blobs.csv"
        if not blobs_csv.exists():
            raise SystemExit(f"No detections for {movie}: {blobs_csv}")
        b = pd.read_csv(blobs_csv)
        blobs = pd.DataFrame({"frame": b["t"].astype(int), "x": b["x"].astype(float), "y": b["y"].astype(float)})
        p = params.set_index("movie").loc[movie].to_dict()
        t0 = time.time()
        res = run_from_blobs(blobs, p, args.cleaning)
        final = res["final"]
        final.to_csv(out_csv, index=False)
        row = dict(movie=movie, seconds=round(time.time() - t0, 1), detections=res["n_blobs"], cleaning=args.cleaning,
                   blobs_from=str(blobs_root), n_tracks_kalman=int(res["kalman"]["particle"].nunique()),
                   n_tracks_final=int(final["particle"].nunique()), n_spots_final=int(len(final)))
        summary = pd.concat([summary[summary.get("movie", pd.Series(dtype=str)) != movie], pd.DataFrame([row])],
                            ignore_index=True)
        summary.to_csv(summary_path, index=False)
        print(json.dumps(row, default=float))
    print(f"\nSummary: {summary_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract-params", help="Write the per-movie parameter table from the old validated CSVs")
    e.add_argument("--old-root", type=Path, required=True, help="Folder with <movie>_valid_tracks.csv (tracking_results_old)")
    e.add_argument("--out", type=Path, default=DEFAULT_PARAMS_CSV)
    e.set_defaults(func=_cmd_extract)

    r = sub.add_parser("run", help="Re-run the old pipeline and compare with the old validated tracks")
    r.add_argument("movies", nargs="*", help="Movie ids (default: every movie in the parameter table)")
    r.add_argument("--params", type=Path, default=DEFAULT_PARAMS_CSV)
    r.add_argument("--raw-root", type=Path, help="Folder with <movie>.nd2 / <movie>.zarr (default: from config)")
    r.add_argument("--old-root", type=Path, help="Folder with the old validated CSVs (default: <raw-root>/../tracking_results_old)")
    r.add_argument("--out-dir", type=Path)
    r.add_argument("--source", choices=("nd2", "zarr"), default="nd2",
                   help="Read the movie from the original .nd2 (as the notebook did) or the zarr conversion")
    r.add_argument("--save-prefilter", action="store_true", help="Also save the Kalman output before the track filters")
    r.add_argument("--skip-existing", action="store_true")
    r.add_argument("--include-held-out", action="store_true",
                   help="Also run movies in held-out wells (5 to 8). Do not use until the rules are frozen.")
    r.set_defaults(func=_cmd_run)

    f = sub.add_parser("link-from-blobs",
                       help="Kalman linking on the detections of another run (benchmark arm F: same detections as the ILP)")
    f.add_argument("movies", nargs="*", help="Movie ids (default: every movie in the parameter table; held-out skipped)")
    f.add_argument("--blobs-from", type=Path, required=True,
                   help="Results folder whose <movie>/blobs.csv are the detections to link (for example "
                        "$DS/results_t00013_n10_e36_fw9b2l6ns)")
    f.add_argument("--cleaning", choices=("pipeline", "old"), default="pipeline",
                   help="'pipeline' = TrainTracks cleaning (span >= 5, turn < 1.4 rad; default); "
                        "'old' = the notebook's net displacement and self-intersection filters")
    f.add_argument("--params", type=Path, default=DEFAULT_PARAMS_CSV)
    f.add_argument("--out-dir", type=Path, help="default: <blobs-from>/../armF_kalman_same_detections[_oldfilters]")
    f.add_argument("--skip-existing", action="store_true")
    f.add_argument("--include-held-out", action="store_true",
                   help="Also run movies in held-out wells (5 to 8). Do not use until the rules are frozen.")
    f.set_defaults(func=_cmd_link_from_blobs)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
