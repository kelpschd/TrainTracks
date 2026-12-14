#!/usr/bin/env python3
"""
Write one table that says, for every clean track of every movie, which track filters it passes, so that downstream analyses
(R, notebooks) can apply exactly the filters used for the cotracking analysis (docs/biology_plan.md) by joining on
movie and track_uid (or particle).

Output <results>/track_classes.csv, one row per clean track:
    movie, particle, track_uid, n_nodes, first_frame, last_frame, extent_px, net_displacement_px, n_moving_steps,
    pause_fraction, and a True/False column per rule:
        passes_primary     extent >= 45 px, >= 10 nodes, >= 3 moving steps     (the primary biology filter)
        passes_strict      extent >= 60 px, >= 10 nodes, >= 3 moving steps
        passes_extent45    extent >= 45 px,              >= 3 moving steps
        passes_moving30    extent >= 30 px,              >= 3 moving steps     (the benchmark's moving rule)
(the node count is the number of detections in the track; a moving step is a step above 2 px per frame).

Usage:
    python scripts/export_track_classes.py "$DS/results_t00013_n10_e48_fw9b2l6ns_top1"
    python scripts/export_track_classes.py <results> --out some/other/track_classes.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# name: (minimum extent in px, minimum nodes, minimum moving steps)
RULES = {
    "primary": (45.0, 10, 3),
    "strict": (60.0, 10, 3),
    "extent45": (45.0, 0, 3),
    "moving30": (30.0, 0, 3),
}


def class_table(track_df: pd.DataFrame, movie: str) -> pd.DataFrame:
    """One row per track of ``track_df`` (particle, frame, y, x[, track_uid]) with motion features and rule flags."""
    from TrainTracks.moving import track_motion_features

    f = track_motion_features(track_df[["particle", "frame", "y", "x"]]).set_index("particle")
    g = track_df.groupby("particle")
    out = pd.DataFrame({
        "movie": movie,
        "particle": f.index.astype(int),
        "track_uid": (g["track_uid"].first().reindex(f.index).to_numpy()
                      if "track_uid" in track_df.columns else None),
        "n_nodes": f["n_spots"].to_numpy(),
        "first_frame": g["frame"].min().reindex(f.index).to_numpy(),
        "last_frame": g["frame"].max().reindex(f.index).to_numpy(),
        "extent_px": f["extent"].to_numpy(),
        "net_displacement_px": f["net_displacement"].to_numpy(),
        "n_moving_steps": f["n_moving_steps"].to_numpy(),
        "pause_fraction": f["pause_fraction"].to_numpy(),
    })
    for name, (ext, nodes, steps) in RULES.items():
        out[f"passes_{name}"] = ((out["extent_px"] >= ext) & (out["n_nodes"] >= nodes)
                                 & (out["n_moving_steps"] >= steps))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="Pipeline results folder (contains <movie>/tracks_clean.geff)")
    ap.add_argument("--out", type=Path, help="Default: <results>/track_classes.csv")
    args = ap.parse_args()

    from TrainTracks.tracks_io import geff_to_track_df

    results = args.results.expanduser().resolve()
    movies = sorted(p for p in results.iterdir() if p.is_dir() and (p / "tracks_clean.geff").exists())
    if not movies:
        raise SystemExit(f"No movie folders with tracks_clean.geff in {results}")
    tables = []
    for m in movies:
        tables.append(class_table(geff_to_track_df(m / "tracks_clean.geff"), m.name))
        print(f"{m.name}: {len(tables[-1])} tracks, {int(tables[-1]['passes_primary'].sum())} pass the primary rule")
    out = pd.concat(tables, ignore_index=True)
    out_path = (args.out or results / "track_classes.csv").expanduser()
    out.to_csv(out_path, index=False)
    print(f"\nWrote {out_path} ({len(out)} tracks, {out['movie'].nunique()} movies)")


if __name__ == "__main__":
    main()
