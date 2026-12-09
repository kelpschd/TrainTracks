#!/usr/bin/env python3
"""
Review tracks that have no counterpart in the new manual annotation, in napari.

Two directions (--source):
    old_gt  (default) old validated-GT tracks that your manual annotation does not contain
    clean   pipeline clean tracks (tracks_clean.geff, via results/cotracking/<movie>/particle_tracks.csv)
            that your manual annotation does not contain; answers "are these real particles I did not annotate?"

For one movie, open napari with
    - the raw movie (contrast stretched; adjust the limits as you like),
    - the same movie background-subtracted exactly as the detector sees it,
    - your manual annotation (cyan points),
    - the track under review (red rings; yellow = every track of that source, hidden).

By default the tracks reviewed are those for which fewer than 40% of their nodes have a manual point within
15 px in the same frame (old_gt: least covered first; clean: longest first). Step through them, flip between
raw and preprocessed, and record a verdict per track.

Keys (click the canvas first so napari has keyboard focus):
    n / b   next / previous track under review (jumps to its first frame and centres on it)
    v       toggle raw <-> preprocessed
    m       show/hide the manual points
    a       show/hide all tracks of the source (yellow)
    r       verdict: REAL particle, clearly visible in the raw movie   (the manual annotation missed it)
    h       verdict: REAL, but only visible after preprocessing        (hard in raw)
    x       verdict: NOT a real particle / wrong track
Verdicts are written after every keypress to <manual-dir>/old_gt_review_<movie>.csv (old_gt) or
<manual-dir>/pipeline_review_<movie>.csv (clean).

Usage:
    python scripts/review_gt_discrepancies.py sg100_Well1_1001
    python scripts/review_gt_discrepancies.py sg100_Well5_1018 --source clean --sample 25
    python scripts/review_gt_discrepancies.py sg1035_Well2_1006 --source clean --moving-only
    python scripts/review_gt_discrepancies.py sg100_Well1_1001 --tracks 11 102 240
    python scripts/review_gt_discrepancies.py sg100_Well1_1001 --threshold 0.6 --radius 10

Paths come from TrainTracks.toml / environment (see TrainTracks.config); override with --raw-root,
--manual-dir, --old-gt-root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OLD_GT_ROOT = REPO / "ground_truth"
DEFAULT_MANUAL_DIRNAME = "20261207_FullManualGT"
ZARR_ARRAY_KEY = "s0"
DEFAULT_DETECTION = dict(blob_channel=0, mask_channel=0, median_filter_size=10,
                         min_object_size=400, mask_dilation_radius=5, apply_mask=False)
VERDICT_KEYS = {"r": "real_visible_in_raw", "h": "real_only_after_preprocessing", "x": "not_real"}


def coverage_by_track(old: pd.DataFrame, manual: pd.DataFrame, radius: float) -> pd.DataFrame:
    """For every old-GT track: node count, fraction of nodes with a manual point within
    ``radius`` px in the same frame, and the median nearest-manual-point distance."""
    by_frame = {f: g[["y", "x"]].to_numpy(float) for f, g in manual.groupby("frame")}
    rows = []
    for pid, g in old.sort_values(["particle", "frame"]).groupby("particle"):
        dists = []
        for f, y, x in g[["frame", "y", "x"]].itertuples(index=False):
            pts = by_frame.get(int(f))
            dists.append(np.hypot(pts[:, 0] - y, pts[:, 1] - x).min() if pts is not None else np.inf)
        d = np.asarray(dists)
        gap = g["frame"].diff()
        speed = float((np.hypot(g["y"].diff(), g["x"].diff()) / gap).mean()) if len(g) > 1 else float("nan")
        rows.append(dict(
            particle=int(pid), n_nodes=len(g),
            first_frame=int(g["frame"].min()), last_frame=int(g["frame"].max()),
            frac_matched=float(np.mean(d <= radius)),
            median_nn_dist=float(np.median(d[np.isfinite(d)])) if np.isfinite(d).any() else float("inf"),
            mean_speed_px_per_frame=speed,
        ))
    return pd.DataFrame(rows)


def select_focus_tracks(cov: pd.DataFrame, threshold: float, longest_first: bool = False) -> list[int]:
    """Track ids with ``frac_matched`` below ``threshold``: least covered first, or longest first."""
    sel = cov[cov["frac_matched"] < threshold]
    if longest_first:
        sel = sel.sort_values(["n_nodes", "particle"], ascending=[False, True])
    else:
        sel = sel.sort_values(["frac_matched", "particle"])
    return sel["particle"].astype(int).tolist()


def _load_detection_params(results_root: Path | None, movie: str) -> dict:
    params = dict(DEFAULT_DETECTION)
    if results_root is not None:
        meta = results_root / movie / "metadata.json"
        if meta.exists():
            stored = json.loads(meta.read_text()).get("detection_params", {})
            params.update({k: stored[k] for k in DEFAULT_DETECTION if k in stored})
    return params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movie", help="Movie id, e.g. sg100_Well1_1001")
    ap.add_argument("--raw-root", type=Path, help="Folder with <movie>.zarr (default: from config)")
    ap.add_argument("--results-root", type=Path, help="Pipeline results (only used for detection params)")
    ap.add_argument("--manual-dir", type=Path,
                    help=f"Folder with the manual <movie>.csv (default: <raw-root>/../{DEFAULT_MANUAL_DIRNAME})")
    ap.add_argument("--old-gt-root", type=Path, default=DEFAULT_OLD_GT_ROOT)
    ap.add_argument("--source", choices=("old_gt", "clean"), default="old_gt",
                    help="Which tracks to review: old validated GT (default) or the pipeline's clean tracks")
    ap.add_argument("--tracks", type=int, nargs="+", help="Track ids to review (default: auto-select)")
    ap.add_argument("--moving-only", action="store_true",
                    help="Only consider source tracks that satisfy the moving rule (TrainTracks.moving): "
                         "extent >= 30 px and >= 3 moving steps")
    ap.add_argument("--sample", type=int,
                    help="Review a random sample of this many of the selected tracks instead of all of them "
                         "(an unbiased estimate when there are too many, e.g. --source clean)")
    ap.add_argument("--seed", type=int, default=0, help="Seed for --sample (default 0)")
    ap.add_argument("--radius", type=float, default=15.0, help="Match radius in px (default 15)")
    ap.add_argument("--threshold", type=float, default=0.4,
                    help="Review old tracks with a matched fraction below this (default 0.4)")
    args = ap.parse_args()

    from TrainTracks.config import load_paths  # imported late so --help works anywhere

    paths = load_paths(args.raw_root, args.results_root, require=False)
    raw_root = (args.raw_root or (paths.raw_root if paths else None))
    if raw_root is None:
        raise SystemExit("Cannot find the raw folder: pass --raw-root or set up TrainTracks.toml")
    raw_root = Path(raw_root).expanduser().resolve()
    results_root = paths.results_root if paths else None
    manual_dir = (args.manual_dir or raw_root.parent / DEFAULT_MANUAL_DIRNAME).expanduser().resolve()

    zarr_path = raw_root / f"{args.movie}.zarr"
    manual_csv = manual_dir / f"{args.movie}.csv"
    if args.source == "old_gt":
        src_csv = args.old_gt_root.expanduser().resolve() / f"{args.movie}_valid_tracks.csv"
        src_name, id_col, verdict_stem = "Old GT", "old_track", "old_gt_review"
    else:
        if results_root is None:
            raise SystemExit("Cannot find the results folder: pass --results-root or set up TrainTracks.toml")
        src_csv = Path(results_root) / "cotracking" / args.movie / "particle_tracks.csv"
        src_name, id_col, verdict_stem = "Pipeline clean tracks", "pipeline_track", "pipeline_review"
    for p in (zarr_path, manual_csv, src_csv):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")

    manual = pd.read_csv(manual_csv)[["particle", "frame", "y", "x"]]
    old = pd.read_csv(src_csv)[["particle", "frame", "y", "x"]]
    if args.moving_only:
        from TrainTracks.moving import moving_tracks

        is_moving = moving_tracks(old)
        old = old[old["particle"].isin(is_moving[is_moving].index)]
        print(f"--moving-only: {int(is_moving.sum())} of {len(is_moving)} {src_name.lower()} satisfy the moving rule.")
    cov = coverage_by_track(old, manual, args.radius)
    focus = (list(args.tracks) if args.tracks
             else select_focus_tracks(cov, args.threshold, longest_first=args.source == "clean"))
    if args.sample and not args.tracks and len(focus) > args.sample:
        rng = np.random.default_rng(args.seed)
        focus = [int(t) for t in rng.choice(focus, size=args.sample, replace=False)]
        print(f"Random sample of {args.sample} tracks (seed {args.seed}).")
    missing = [t for t in focus if t not in set(cov["particle"])]
    if missing:
        raise SystemExit(f"Tracks not found in {src_csv.name}: {missing}")
    if not focus:
        raise SystemExit("No tracks below the threshold: nothing to review.")

    print(f"Movie: {args.movie}\nRaw  : {zarr_path}\nManual: {manual_csv} ({manual['particle'].nunique()} tracks)")
    print(f"{src_name}: {src_csv} ({old['particle'].nunique()} tracks)")
    print(f"\nTracks to review (matched fraction < {args.threshold} within {args.radius:g} px):")
    print(cov[cov["particle"].isin(focus)].set_index("particle").loc[focus].round(2).to_string())

    import napari
    import zarr
    from TrainTracks.detection import preprocess_stack

    img = np.asarray(zarr.open_group(str(zarr_path), mode="r")[ZARR_ARRAY_KEY])
    if img.ndim != 4:
        raise SystemExit(f"Expected (T,C,Y,X), got {img.shape}")
    dp = _load_detection_params(results_root, args.movie)
    print(f"\nPreprocessing with {dp}")
    raw = img[:, dp["blob_channel"]]
    pre = preprocess_stack(img, blob_channel=dp["blob_channel"], mask_channel=dp["mask_channel"],
                           median_filter_size=dp["median_filter_size"], min_object_size=dp["min_object_size"],
                           dilation_radius=dp["mask_dilation_radius"], apply_mask=dp["apply_mask"])

    lo, hi = np.percentile(raw, [1, 99.8])
    plo, phi = np.percentile(pre, [1, 99.8])
    viewer = napari.Viewer(title=f"{src_name} review: {args.movie}")
    raw_layer = viewer.add_image(raw, name="Raw", colormap="gray", contrast_limits=(lo, hi))
    pre_layer = viewer.add_image(pre, name="Preprocessed", colormap="gray",
                                 contrast_limits=(plo, phi), visible=False)
    man_layer = viewer.add_points(manual[["frame", "y", "x"]].to_numpy(float), name="Manual (cyan)", size=10,
                                  face_color="transparent", border_color="cyan", border_width=0.15)
    all_old = viewer.add_points(old[["frame", "y", "x"]].to_numpy(float), name=f"{src_name}, all (yellow)", size=14,
                                face_color="transparent", border_color="yellow", border_width=0.15, visible=False)
    focus_layer = viewer.add_points(np.empty((0, 3)), name=f"{src_name} under review (red)", size=18,
                                    face_color="transparent", border_color="red", border_width=0.2)
    viewer.layers.selection.active = raw_layer  # an Image layer has no conflicting single-letter keys

    verdict_path = manual_dir / f"{verdict_stem}_{args.movie}.csv"
    verdicts: dict[int, str] = {}
    if verdict_path.exists():
        prev = pd.read_csv(verdict_path)
        verdicts = dict(zip(prev[id_col].astype(int), prev["verdict"]))
    state = {"i": 0}

    def label(pid: int) -> str:
        row = cov.set_index("particle").loc[pid]
        return (f"[{state['i'] + 1}/{len(focus)}] {src_name.lower()} track {pid}: {int(row.n_nodes)} nodes, frames "
                f"{int(row.first_frame)}-{int(row.last_frame)}, matched {row.frac_matched:.0%}, "
                f"verdict: {verdicts.get(pid, '-')}")

    def show(i: int) -> None:
        state["i"] = i % len(focus)
        pid = focus[state["i"]]
        g = old[old["particle"] == pid].sort_values("frame")
        focus_layer.data = g[["frame", "y", "x"]].to_numpy(float)
        viewer.dims.set_point(0, int(g["frame"].iloc[0]))
        cy, cx = float(g["y"].mean()), float(g["x"].mean())
        center = tuple(viewer.camera.center)
        viewer.camera.center = (center[0], cy, cx) if len(center) == 3 else (cy, cx)
        viewer.camera.zoom = 3.0
        viewer.status = label(pid)
        print(label(pid))

    def save_verdicts() -> None:
        pd.DataFrame(
            [{"movie": args.movie, id_col: k, "verdict": v} for k, v in sorted(verdicts.items())]
        ).to_csv(verdict_path, index=False)

    @viewer.bind_key("n", overwrite=True)
    def _next(_v):
        show(state["i"] + 1)

    @viewer.bind_key("b", overwrite=True)
    def _prev(_v):
        show(state["i"] - 1)

    @viewer.bind_key("v", overwrite=True)
    def _toggle_view(_v):
        raw_layer.visible, pre_layer.visible = pre_layer.visible, raw_layer.visible
        viewer.status = "Preprocessed" if pre_layer.visible else "Raw"

    @viewer.bind_key("m", overwrite=True)
    def _toggle_manual(_v):
        man_layer.visible = not man_layer.visible

    @viewer.bind_key("a", overwrite=True)
    def _toggle_all_old(_v):
        all_old.visible = not all_old.visible

    def make_verdict_handler(verdict: str):
        def handler(_v):
            verdicts[focus[state["i"]]] = verdict
            save_verdicts()
            viewer.status = label(focus[state["i"]])
            print(label(focus[state["i"]]), "-> saved", verdict_path.name)
        return handler

    for key, verdict in VERDICT_KEYS.items():
        viewer.bind_key(key, make_verdict_handler(verdict), overwrite=True)

    show(0)
    napari.run()


if __name__ == "__main__":
    main()
