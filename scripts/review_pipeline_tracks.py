#!/usr/bin/env python3
"""
Look at the pipeline's tracks in napari, to check by eye that they are right.

Two modes (--mode):

  tracks  (default)  A random sample of the pipeline's clean tracks, drawn from four classes so that every class is
                     looked at (stationary tracks included), shown in random order WITHOUT the class (add
                     --show-stratum to see it). For each track you record whether it follows one real particle
                     correctly. Classes (see ``assign_strata``):
                         moving         satisfies the moving rule (extent >= 30 px, >= 3 steps above 2 px per frame)
                                        and pauses in at most 20% of its steps
                         moving_pauses  satisfies the moving rule and pauses in more than 20% of its steps
                         short_range    does not satisfy the moving rule, extent of at least 10 px
                         stationary     extent below 10 px

  missed             The annotated tracks (your manual GT) that the pipeline's clean tracks do not follow, with the
                     likely reason worked out automatically: not detected / tracked but removed by cleaning /
                     detected but broken or mislinked. Use it to see what the pipeline misses and why.

Keys (click the canvas first so napari has keyboard focus):
    n / b   next / previous item (jumps to its first frame and centres on it)
    v       toggle raw <-> preprocessed (background-subtracted as the detector sees it)
    m       show/hide all manual annotations (cyan)
    a       show/hide all clean tracks (yellow)
    l       show/hide the line along the track under review (red line, visible on every frame)
    d       show/hide the detections the pipeline made (magenta)
  tracks mode verdicts (saved after every key, then the next track opens; --no-auto-advance to stay):
    g       GOOD: one real particle, the track follows it correctly
    e       real particle but the track has errors (jumps to another particle, swaps, merges, drifts off)
    x       NOT a particle (noise or background texture)
    h       real particle and followed correctly, but only visible after preprocessing (judge raw first, then press v)
    u       unsure

Verdicts go to <manual-dir>/track_review_<movie>.csv (seed 0) or track_review_<movie>_seed<N>.csv (--seed N draws a new,
independent random sample into its own file). Summarise everything reviewed so far with --summarize (a track sampled in
more than one seed counts once).

Usage:
    python scripts/review_pipeline_tracks.py sg100_Well1_1001 --results "$DS/results_t00013_n10_e48_fw9b2l6ns_top1"
    python scripts/review_pipeline_tracks.py sg100_Well1_1001 --results ... --per-stratum 25
    python scripts/review_pipeline_tracks.py sg100_Well1_1001 --results ... --mode missed
    python scripts/review_pipeline_tracks.py sg100_Well1_1001 --results ... --mode missed --no-viewer   # table only
    python scripts/review_pipeline_tracks.py --summarize
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MANUAL_DIRNAME = "20261207_FullManualGT"
ZARR_ARRAY_KEY = "s0"
DEFAULT_DETECTION = dict(blob_channel=0, mask_channel=0, median_filter_size=10,
                         min_object_size=400, mask_dilation_radius=5, apply_mask=False)

PAUSE_SPLIT = 0.2            # share of paused steps separating "moving" from "moving with pauses"
STATIONARY_EXTENT_PX = 10.0  # below this extent a track is "stationary"
STRATA = ("moving", "moving_pauses", "short_range", "stationary")
VERDICT_KEYS = {"g": "good", "e": "real_but_track_errors", "x": "not_a_particle", "h": "real_only_after_preprocessing",
                "u": "unsure"}
MATCH_RADIUS_PX = 10.0


# ---------------------------------------------------------------------------------------------------------------
# Pure functions (no imaging libraries; tested in tests/test_review_pipeline_tracks.py)
# ---------------------------------------------------------------------------------------------------------------

def assign_strata(track_df: pd.DataFrame) -> pd.Series:
    """Class of every track (index ``particle``): moving, moving_pauses, short_range or stationary."""
    from TrainTracks.moving import MIN_EXTENT_PX, MIN_MOVING_STEPS, track_motion_features

    f = track_motion_features(track_df).set_index("particle")
    moving = (f["extent"] >= MIN_EXTENT_PX) & (f["n_moving_steps"] >= MIN_MOVING_STEPS)
    pause = f["pause_fraction"].fillna(1.0)
    out = pd.Series("stationary", index=f.index, dtype=object)
    out[f["extent"] >= STATIONARY_EXTENT_PX] = "short_range"
    out[moving & (pause > PAUSE_SPLIT)] = "moving_pauses"
    out[moving & (pause <= PAUSE_SPLIT)] = "moving"
    return out


def sample_tracks(strata: pd.Series, per_stratum: int, seed: int = 0) -> list[tuple[int, str]]:
    """Random ``per_stratum`` tracks from each class (all of them if fewer), shuffled together: [(particle, class)]."""
    rng = np.random.default_rng(seed)
    picked: list[tuple[int, str]] = []
    for name in STRATA:
        ids = strata.index[strata == name].to_numpy()
        take = ids if len(ids) <= per_stratum else rng.choice(ids, size=per_stratum, replace=False)
        picked += [(int(i), name) for i in take]
    order = rng.permutation(len(picked))
    return [picked[i] for i in order]


def best_track_fraction(spots: pd.DataFrame, pred: pd.DataFrame, radius: float = MATCH_RADIUS_PX) -> float:
    """Share of ``spots`` (frame, y, x) that lie within ``radius`` px, in the same frame, of nodes belonging to the one
    predicted track (``pred``: particle, frame, y, x) that holds most of them. 0 if there are no predictions."""
    if len(spots) == 0 or len(pred) == 0:
        return 0.0
    by_frame = {f: g for f, g in pred.groupby("frame")}
    ids = []
    for f, y, x in spots[["frame", "y", "x"]].itertuples(index=False):
        g = by_frame.get(f)
        if g is None:
            continue
        d = np.hypot(g["y"].to_numpy(float) - y, g["x"].to_numpy(float) - x)
        j = int(np.argmin(d))
        if d[j] <= radius:
            ids.append(int(g["particle"].iloc[j]))
    if not ids:
        return 0.0
    return float(pd.Series(ids).value_counts().iloc[0]) / len(spots)


def fraction_detected(spots: pd.DataFrame, detections: pd.DataFrame, radius: float = MATCH_RADIUS_PX) -> float:
    """Share of ``spots`` (frame, y, x) with a detection (``detections``: frame, y, x) within ``radius`` px in the same frame."""
    if len(spots) == 0 or len(detections) == 0:
        return 0.0
    by_frame = {f: g[["y", "x"]].to_numpy(float) for f, g in detections.groupby("frame")}
    hit = 0
    for f, y, x in spots[["frame", "y", "x"]].itertuples(index=False):
        pts = by_frame.get(f)
        if pts is not None and np.hypot(pts[:, 0] - y, pts[:, 1] - x).min() <= radius:
            hit += 1
    return hit / len(spots)


def missed_reason(det_frac: float, raw_best: float, clean_best: float) -> str:
    """Why an annotated track is not followed by a clean track ('covered' if it is)."""
    if clean_best >= 0.5:
        return "covered"
    if det_frac < 0.5:
        return "not detected"
    if raw_best >= 0.5:
        return "tracked, then removed by cleaning"
    return "detected but broken or mislinked"


def analyse_missed(manual: pd.DataFrame, detections: pd.DataFrame, raw_tracks: pd.DataFrame,
                   clean_tracks: pd.DataFrame, radius: float = MATCH_RADIUS_PX) -> pd.DataFrame:
    """One row per annotated track: spots, detected share, share held by one raw / clean track, and the reason."""
    rows = []
    for pid, g in manual.groupby("particle"):
        det = fraction_detected(g, detections, radius)
        raw = best_track_fraction(g, raw_tracks, radius)
        cln = best_track_fraction(g, clean_tracks, radius)
        rows.append(dict(particle=int(pid), n_spots=len(g), frac_detected=det, frac_in_one_raw_track=raw,
                         frac_in_one_clean_track=cln, reason=missed_reason(det, raw, cln)))
    return pd.DataFrame(rows)


def summarize_verdicts(frames: list[pd.DataFrame], by_condition: bool = False) -> pd.DataFrame:
    """Verdict counts and shares per class (and per condition, sg100 or sg1035, if ``by_condition``) from the saved
    review CSVs."""
    d = pd.concat(frames, ignore_index=True)
    if {"movie", "particle"} <= set(d.columns):
        d = d.drop_duplicates(["movie", "particle"], keep="last")  # a track sampled in two seeds counts once
    group = ["stratum", "verdict"]
    if by_condition and "movie" in d.columns:
        d = d.assign(condition=np.where(d["movie"].str.startswith("sg1035"), "sg1035", "sg100"))
        group = ["condition", "stratum", "verdict"]
    tab = d.groupby(group).size().unstack(fill_value=0)
    tab["n"] = tab.sum(axis=1)
    for v in VERDICT_KEYS.values():
        if v not in tab.columns:
            tab[v] = 0
    for v in VERDICT_KEYS.values():
        tab[f"{v}_share"] = (tab[v] / tab["n"]).round(2)
    if "condition" in group:
        order = [(c, s) for c in ("sg100", "sg1035") for s in STRATA if (c, s) in tab.index]
    else:
        order = [s for s in STRATA if s in tab.index]
    return tab.loc[order]


# ---------------------------------------------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------------------------------------------

def _load_detection_params(results_dir: Path, movie: str) -> dict:
    params = dict(DEFAULT_DETECTION)
    meta = results_dir / movie / "metadata.json"
    if meta.exists():
        stored = json.loads(meta.read_text()).get("detection_params", {})
        params.update({k: stored[k] for k in DEFAULT_DETECTION if k in stored})
    return params


def _read_tracks(path: Path) -> pd.DataFrame:
    from TrainTracks.tracks_io import geff_to_track_df

    return geff_to_track_df(path)[["particle", "frame", "y", "x"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movie", nargs="?", help="Movie id, e.g. sg100_Well1_1001")
    ap.add_argument("--results", type=Path, help="Pipeline results folder (contains <movie>/tracks_clean.geff)")
    ap.add_argument("--raw-root", type=Path, help="Folder with <movie>.zarr (default: from config)")
    ap.add_argument("--manual-dir", type=Path, help=f"Manual GT folder (default: <raw-root>/../{DEFAULT_MANUAL_DIRNAME})")
    ap.add_argument("--mode", choices=("tracks", "missed"), default="tracks")
    ap.add_argument("--per-stratum", type=int, default=15, help="Tracks sampled from each class (default 15)")
    ap.add_argument("--sample", type=int, default=20, help="missed mode: how many missed annotated tracks to browse")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show-stratum", action="store_true", help="Show each track's class (unblinds the review)")
    ap.add_argument("--no-auto-advance", action="store_true",
                    help="Stay on the track after a verdict key (default: move to the next track)")
    ap.add_argument("--no-viewer", action="store_true", help="Print the tables only; do not open napari")
    ap.add_argument("--summarize", action="store_true", help="Summarise saved verdicts of all movies and exit")
    ap.add_argument("--by-condition", action="store_true", help="With --summarize: split the table by sg100 / sg1035")
    ap.add_argument("--min-extent", type=float, default=0.0,
                    help="Sample only tracks whose extent is at least this many px (to test a stricter filter on a "
                         "fresh sample; use a new --seed)")
    ap.add_argument("--min-nodes", type=int, default=0, help="Sample only tracks with at least this many nodes")
    ap.add_argument("--exclude-reviewed", action="store_true",
                    help="Skip tracks of this movie that already have a verdict in any track_review file "
                         "(with a large --per-stratum this reviews every remaining track that passes the filters)")
    args = ap.parse_args()

    from TrainTracks.config import load_paths

    paths = load_paths(args.raw_root, args.results, require=False)
    raw_root = args.raw_root or (paths.raw_root if paths else None)
    if raw_root is None:
        raise SystemExit("Cannot find the raw folder: pass --raw-root or set up TrainTracks.toml")
    raw_root = Path(raw_root).expanduser().resolve()
    manual_dir = (args.manual_dir or raw_root.parent / DEFAULT_MANUAL_DIRNAME).expanduser().resolve()

    if args.summarize:
        files = sorted(manual_dir.glob("track_review_*.csv"))
        if not files:
            raise SystemExit(f"No track_review_*.csv files in {manual_dir}")
        print(f"{len(files)} movie(s) reviewed:")
        print(summarize_verdicts([pd.read_csv(f) for f in files], args.by_condition).to_string())
        return

    if not args.movie or args.results is None:
        raise SystemExit("Give a movie id and --results (the pipeline results folder), or use --summarize")
    results = args.results.expanduser().resolve()
    movie_dir = results / args.movie
    clean_path = movie_dir / "tracks_clean.geff"
    for p in (clean_path, raw_root / f"{args.movie}.zarr"):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")

    clean = _read_tracks(clean_path)
    manual_csv = manual_dir / f"{args.movie}.csv"
    manual = pd.read_csv(manual_csv)[["particle", "frame", "y", "x"]] if manual_csv.exists() else None
    blobs_csv = movie_dir / "blobs.csv"
    blobs = None
    if blobs_csv.exists():
        b = pd.read_csv(blobs_csv)
        blobs = pd.DataFrame({"frame": b["t"].astype(int), "y": b["y"].astype(float), "x": b["x"].astype(float)})

    strata = assign_strata(clean)
    if args.min_extent > 0:
        from TrainTracks.moving import track_motion_features

        ext = track_motion_features(clean).set_index("particle")["extent"]
        strata = strata[ext.reindex(strata.index) >= args.min_extent]
        print(f"--min-extent {args.min_extent:g}: sampling only tracks with an extent of at least {args.min_extent:g} px")
    if args.min_nodes > 0:
        n_nodes = clean.groupby("particle").size()
        strata = strata[n_nodes.reindex(strata.index) >= args.min_nodes]
        print(f"--min-nodes {args.min_nodes}: sampling only tracks with at least {args.min_nodes} nodes")
    if args.exclude_reviewed:
        done: set[int] = set()
        for f in manual_dir.glob(f"track_review_{args.movie}*.csv"):
            done |= set(pd.read_csv(f)["particle"].astype(int))
        strata = strata[~strata.index.isin(done)]
        print(f"--exclude-reviewed: {len(done)} tracks of this movie already have a verdict and are skipped")
    print(f"{args.movie}: {len(clean)} clean-track nodes in {clean['particle'].nunique()} tracks")
    print("Clean tracks by class: " + ", ".join(f"{s} {int((strata == s).sum())}" for s in STRATA))

    # ----- what to review -----
    items: dict[int, pd.DataFrame] = {}
    meta: dict[int, dict] = {}
    if args.mode == "tracks":
        picks = sample_tracks(strata, args.per_stratum, args.seed)
        for pid, stratum in picks:
            items[pid] = clean[clean["particle"] == pid].sort_values("frame")
            meta[pid] = dict(stratum=stratum)
        focus = [p for p, _ in picks]
        print(f"Reviewing {len(focus)} tracks, {args.per_stratum} per class at most, in random order "
              f"({'class shown' if args.show_stratum else 'class hidden'}).")
    else:
        if manual is None or blobs is None:
            raise SystemExit("missed mode needs the manual annotation and the run's blobs.csv")
        raw_path = movie_dir / "tracks.geff"
        raw = _read_tracks(raw_path) if raw_path.exists() else clean
        table = analyse_missed(manual, blobs, raw, clean)
        print("\nAnnotated tracks by outcome:")
        print(table["reason"].value_counts().to_string())
        missed = table[table["reason"] != "covered"]
        print("\nShare of annotated spots by reason (spot-weighted):")
        print((table.groupby("reason")["n_spots"].sum() / table["n_spots"].sum()).round(2).to_string())
        out_csv = manual_dir / f"missed_analysis_{args.movie}.csv"
        table.to_csv(out_csv, index=False)
        print(f"\nWrote {out_csv}")
        rng = np.random.default_rng(args.seed)
        ids = missed["particle"].to_numpy()
        ids = ids if len(ids) <= args.sample else rng.choice(ids, size=args.sample, replace=False)
        focus = [int(i) for i in ids]
        for pid in focus:
            items[pid] = manual[manual["particle"] == pid].sort_values("frame")
            meta[pid] = dict(reason=str(table.set_index("particle").loc[pid, "reason"]))

    if args.no_viewer or not focus:
        return

    import napari
    import zarr
    from TrainTracks.detection import preprocess_stack

    img = np.asarray(zarr.open_group(str(raw_root / f"{args.movie}.zarr"), mode="r")[ZARR_ARRAY_KEY])
    if img.ndim != 4:
        raise SystemExit(f"Expected (T,C,Y,X), got {img.shape}")
    dp = _load_detection_params(results, args.movie)
    raw_img = img[:, dp["blob_channel"]]
    pre = preprocess_stack(img, blob_channel=dp["blob_channel"], mask_channel=dp["mask_channel"],
                           median_filter_size=dp["median_filter_size"], min_object_size=dp["min_object_size"],
                           dilation_radius=dp["mask_dilation_radius"], apply_mask=dp["apply_mask"])
    lo, hi = np.percentile(raw_img, [1, 99.8])
    plo, phi = np.percentile(pre, [1, 99.8])

    viewer = napari.Viewer(title=f"Track review ({args.mode}): {args.movie}")
    raw_layer = viewer.add_image(raw_img, name="Raw", colormap="gray", contrast_limits=(lo, hi))
    pre_layer = viewer.add_image(pre, name="Preprocessed", colormap="gray", contrast_limits=(plo, phi), visible=False)
    man_layer = None
    if manual is not None:
        man_layer = viewer.add_points(manual[["frame", "y", "x"]].to_numpy(float), name="Manual (cyan)", size=10,
                                      face_color="transparent", border_color="cyan", border_width=0.15,
                                      visible=args.mode == "missed")
    all_layer = viewer.add_points(clean[["frame", "y", "x"]].to_numpy(float), name="Clean tracks, all (yellow)", size=14,
                                  face_color="transparent", border_color="yellow", border_width=0.15, visible=False)
    det_layer = None
    if blobs is not None:
        det_layer = viewer.add_points(blobs[["frame", "y", "x"]].to_numpy(float), name="Detections (magenta)", size=6,
                                      face_color="transparent", border_color="magenta", border_width=0.2, visible=False)
    focus_layer = viewer.add_points(np.empty((0, 3)), name="Under review (red)", size=18,
                                    face_color="transparent", border_color="red", border_width=0.2)
    # The whole trajectory as a line, visible on every frame (a 2D layer is shown on all slices of the movie).
    path_layer = viewer.add_shapes(ndim=2, name="Path of the track (line)", edge_color="red", edge_width=2,
                                   face_color="transparent")
    viewer.layers.selection.active = raw_layer

    verdict_path = manual_dir / (f"track_review_{args.movie}.csv" if args.seed == 0
                                 else f"track_review_{args.movie}_seed{args.seed}.csv")
    verdicts: dict[int, str] = {}
    if args.mode == "tracks" and verdict_path.exists():
        prev = pd.read_csv(verdict_path)
        verdicts = dict(zip(prev["particle"].astype(int), prev["verdict"]))
    state = {"i": 0}

    def label(pid: int) -> str:
        g = items[pid]
        base = f"[{state['i'] + 1}/{len(focus)}] track {pid}: {len(g)} nodes, frames {int(g['frame'].min())}-{int(g['frame'].max())}"
        if args.mode == "tracks":
            extra = f", class {meta[pid]['stratum']}" if args.show_stratum else ""
            return f"{base}{extra}, verdict: {verdicts.get(pid, '-')}"
        return f"{base}, outcome: {meta[pid]['reason']}"

    def show(i: int) -> None:
        state["i"] = i % len(focus)
        pid = focus[state["i"]]
        g = items[pid]
        focus_layer.data = g[["frame", "y", "x"]].to_numpy(float)
        if len(path_layer.data):
            path_layer.selected_data = set(range(len(path_layer.data)))
            path_layer.remove_selected()
        if len(g) >= 2:
            path_layer.add([g[["y", "x"]].to_numpy(float)], shape_type="path", edge_color="red", edge_width=2)
        viewer.dims.set_point(0, int(g["frame"].iloc[0]))
        cy, cx = float(g["y"].mean()), float(g["x"].mean())
        center = tuple(viewer.camera.center)
        viewer.camera.center = (center[0], cy, cx) if len(center) == 3 else (cy, cx)
        viewer.camera.zoom = 3.0
        viewer.status = label(pid)
        print(label(pid))

    def save_verdicts() -> None:
        pd.DataFrame([
            {"movie": args.movie, "particle": k, "stratum": meta[k]["stratum"], "verdict": v,
             "n_nodes": len(items[k]), "extent_px": float(max(items[k]["y"].max() - items[k]["y"].min(),
                                                              items[k]["x"].max() - items[k]["x"].min()))}
            for k, v in sorted(verdicts.items()) if k in meta
        ]).to_csv(verdict_path, index=False)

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

    @viewer.bind_key("a", overwrite=True)
    def _toggle_all(_v):
        all_layer.visible = not all_layer.visible

    @viewer.bind_key("l", overwrite=True)
    def _toggle_line(_v):
        path_layer.visible = not path_layer.visible

    if man_layer is not None:
        @viewer.bind_key("m", overwrite=True)
        def _toggle_manual(_v):
            man_layer.visible = not man_layer.visible

    if det_layer is not None:
        @viewer.bind_key("d", overwrite=True)
        def _toggle_det(_v):
            det_layer.visible = not det_layer.visible

    if args.mode == "tracks":
        def make_handler(verdict: str):
            def handler(_v):
                verdicts[focus[state["i"]]] = verdict
                save_verdicts()
                print(label(focus[state["i"]]), "-> saved", verdict_path.name)
                if args.no_auto_advance:
                    viewer.status = label(focus[state["i"]])
                elif state["i"] + 1 < len(focus):
                    show(state["i"] + 1)
                else:
                    viewer.status = f"Last track done: {len(verdicts)} of {len(focus)} labelled. Use b to go back."
                    print(viewer.status)
            return handler

        for key, verdict in VERDICT_KEYS.items():
            viewer.bind_key(key, make_handler(verdict), overwrite=True)

    show(0)
    napari.run()


if __name__ == "__main__":
    main()
