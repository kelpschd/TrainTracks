#!/usr/bin/env python3
"""
Progress and quality summary of the full manual ground truth.

Reads every <movie>.csv in the manual GT folder, compares with the 32 movies listed in
``ground_truth/`` (the old GT has all of them), and prints a markdown table with one row per
movie plus a list of things worth a second look. Use it after annotating more movies, and paste
the table into docs/ground_truth.md.

Checks per movie: tracks, spots, frame range, track length, duplicate (track, frame) rows, frames
out of order, steps above the ILP link limit (30 px/frame), gaps of more than 2 frames, and tracks
shorter than --min-length.

Usage:
    python scripts/gt_progress.py                       # manual folder from TrainTracks.toml
    python scripts/gt_progress.py --manual-dir /path/to/20261207_FullManualGT
    python scripts/gt_progress.py --min-length 7 --link-limit 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OLD_GT_ROOT = REPO / "ground_truth"
DEFAULT_MANUAL_DIRNAME = "20261207_FullManualGT"
REQUIRED = ["frame", "y", "x", "particle"]


def all_movies() -> list[str]:
    return sorted(p.name[: -len("_valid_tracks.csv")] for p in OLD_GT_ROOT.glob("*_valid_tracks.csv"))


def summarize(df: pd.DataFrame, min_length: int, link_limit: float) -> dict:
    df = df.sort_values(["particle", "frame"])
    g = df.groupby("particle")
    length = g.size()
    gap = g["frame"].diff()
    step = np.hypot(g["y"].diff(), g["x"].diff()) / gap
    return dict(
        tracks=int(length.size),
        spots=len(df),
        frames=f"{int(df['frame'].min())}-{int(df['frame'].max())}",
        len_min=int(length.min()),
        len_median=float(length.median()),
        len_max=int(length.max()),
        short=int((length < min_length).sum()),
        dup_frames=int(df.duplicated(["particle", "frame"]).sum()),
        out_of_order=int((gap.dropna() <= 0).sum()),
        big_steps=int((step > link_limit).sum()),
        long_gaps=int((gap > 2).sum()),
        nan_rows=int(df[REQUIRED].isna().any(axis=1).sum()),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manual-dir", type=Path)
    ap.add_argument("--min-length", type=int, default=5, help="Flag tracks shorter than this (default 5)")
    ap.add_argument("--link-limit", type=float, default=30.0, help="px/frame (the ILP link limit)")
    args = ap.parse_args()

    manual_dir = args.manual_dir
    if manual_dir is None:
        try:
            from TrainTracks.config import load_paths
            paths = load_paths(require=False)
            if paths is not None:
                manual_dir = paths.raw_root.parent / DEFAULT_MANUAL_DIRNAME
        except ImportError:
            pass
    if manual_dir is None:
        raise SystemExit("Pass --manual-dir (or set up TrainTracks.toml).")
    manual_dir = manual_dir.expanduser().resolve()
    if not manual_dir.is_dir():
        raise SystemExit(f"Not found: {manual_dir}")

    movies = all_movies()
    rows, problems = [], []
    for movie in movies:
        f = manual_dir / f"{movie}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            problems.append(f"{movie}: missing columns {missing}")
            continue
        s = summarize(df, args.min_length, args.link_limit)
        s["movie"] = movie
        rows.append(s)
        for key, text in [
            ("dup_frames", "duplicate (track, frame) rows"),
            ("out_of_order", "frames out of order"),
            ("nan_rows", "rows with missing values"),
            ("short", f"tracks shorter than {args.min_length} frames"),
        ]:
            if s[key]:
                problems.append(f"{movie}: {s[key]} {text}")
    extra = sorted(p.stem for p in manual_dir.glob("*.csv")
                   if not p.stem.startswith("old_gt_review_") and p.stem not in movies)
    for name in extra:
        problems.append(f"{name}.csv does not match any of the 32 movie names")

    done = pd.DataFrame(rows)
    print(f"Manual GT folder: {manual_dir}")
    print(f"Annotated: {len(done)} of {len(movies)} movies\n")
    if not done.empty:
        print("| Movie | Tracks | Spots | Frames | Length min / median / max | Steps > "
              f"{args.link_limit:g} px | Gaps > 2 |")
        print("|---|---|---|---|---|---|---|")
        for r in done.itertuples():
            print(f"| {r.movie} | {r.tracks} | {r.spots} | {r.frames} | "
                  f"{r.len_min} / {r.len_median:g} / {r.len_max} | {r.big_steps} | {r.long_gaps} |")
        print(f"\nTotal: {int(done.tracks.sum())} tracks, {int(done.spots.sum())} spots")
        by_cond = done.assign(cond=done.movie.str.split("_").str[0]).groupby("cond")[["tracks", "spots"]].sum()
        print("\nBy condition:\n" + by_cond.to_string())
    remaining = [m for m in movies if m not in set(done.get("movie", []))]
    print(f"\nNot yet annotated ({len(remaining)}): " + (", ".join(remaining) if remaining else "none"))
    print("\nThings to look at:" + ("" if problems else " none"))
    for p in problems:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
