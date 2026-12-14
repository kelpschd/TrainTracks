#!/usr/bin/env python3
"""
Batch cotracking: particle tracks vs. independently tracked lysosome and
mitochondria tracks, for every movie in a tracking_batch folder.

Per movie
---------
  particle tracks : <batch_root>/<movie>/tracks_clean.geff   (loaded with
                    TrainTracks.tracks_io.geff_to_track_df)
  raw image       : <raw_root>/<movie>.zarr  (s0, (T, C, Y, X); ch1 lysosome, ch2 mito)
  organelle tracks: organelle_tracks.track_organelles()  -- your notebook's
                    segmentation / density filter / Kalman linking / net-displacement
                    filter, unchanged. Cached to disk so re-running with different
                    cotracking parameters does not redo the ~15 s/movie segmentation.

NOTE: the hand-annotated sg100_Well5_1018_valid_tracks.csv is ground truth for one
movie only. This batch uses the pipeline's tracks_clean.geff for every movie.

Outputs under <out>/<movie>/ :
    particle_tracks.csv
    tracks_lysosome.csv, tracks_mitochondria.csv        (cache)
    episodes_{lysosome,mitochondria}.csv
    steps_{lysosome,mitochondria}.csv                   (particle steps with state)
    null_{lysosome,mitochondria}.csv                    (per-permutation null stats)
and <out>/cotracking_params.json

Then run summarize_cotracking_velocity.py <out>.

Usage:
    python batch_cotracking.py /path/to/tracking_batch --raw-root /path/to/raw_data
    python batch_cotracking.py /path/to/tracking_batch --raw-root ... --movie sg100_Well5_1018
    python batch_cotracking.py ... --contact-um 1.5 --min-contact-frames 3 --n-perm 500
    python batch_cotracking.py ... --contact-px 10      # the distance of the first analysis run (1.083 um)
    python batch_cotracking.py ... --force-retrack      # redo organelle tracking
    python batch_cotracking.py ... --min-extent 45 --min-nodes 10 --min-moving-steps 3 --out <folder>
    python batch_cotracking.py ... --min-extent 45 --min-nodes 10 --min-moving-steps 3 \
        --keep-verdicts good,real_only_after_preprocessing --review-dir <manual GT folder> --out <folder>
    python batch_cotracking.py ... --manual-tracks-dir <manual GT folder> --min-extent 45 --min-nodes 10 \
        --min-moving-steps 3 --out <folder>          # the same analysis on the hand-annotated tracks (16 movies)

The track filters change the denominator of every cotracking fraction: always give each analysis its own --out folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                    # cotracking.py, organelle_tracks.py
sys.path.insert(0, str(HERE.parent / "scripts"))  # batch_lyso_interaction.py

import cotracking as ct  # noqa: E402


def load_particle_tracks(movie_dir: Path) -> pd.DataFrame:
    from TrainTracks.tracks_io import geff_to_track_df
    df = geff_to_track_df(movie_dir / "tracks_clean.geff")
    return df[["frame", "x", "y", "particle", "track_uid"]].copy()


def load_manual_tracks(csv_path: Path, movie: str) -> pd.DataFrame:
    """The hand-annotated tracks of one movie (<manual-dir>/<movie>.csv with frame, y, x, particle) in the same
    column layout as the pipeline's tracks, with a stable track_uid, so the identical cotracking analysis can be
    run on the manual ground truth."""
    df = pd.read_csv(csv_path)[["frame", "x", "y", "particle"]].copy()
    df["particle"] = df["particle"].astype(int)
    df["track_uid"] = [f"manual_{movie}_{p}" for p in df["particle"]]
    return df


def filter_particle_tracks(P: pd.DataFrame, movie: str, args) -> pd.DataFrame:
    """Keep the clean tracks that satisfy the requested motion / length filters (all off by default, which keeps
    every clean track), and, with --keep-verdicts, only tracks labelled with one of those verdicts in the visual
    review (track_review_<movie>*.csv). The filters decide the denominator of every cotracking fraction, so they are
    recorded in cotracking_params.json."""
    use_motion = args.min_extent > 0 or args.min_nodes > 0 or args.min_moving_steps > 0
    if use_motion:
        from TrainTracks.moving import track_motion_features
        f = track_motion_features(P).set_index("particle")
        ok = pd.Series(True, index=f.index)
        if args.min_extent > 0:
            ok &= f["extent"] >= args.min_extent
        if args.min_nodes > 0:
            ok &= f["n_spots"] >= args.min_nodes
        if args.min_moving_steps > 0:
            ok &= f["n_moving_steps"] >= args.min_moving_steps
        P = P[P["particle"].isin(ok.index[ok])]
    if args.keep_verdicts:
        if args.review_dir is None:
            raise ValueError("--keep-verdicts needs --review-dir (the folder with the track_review_*.csv files)")
        allowed = {v.strip() for v in args.keep_verdicts.split(",") if v.strip()}
        rows = [pd.read_csv(f) for f in sorted(Path(args.review_dir).glob(f"track_review_{movie}*.csv"))]
        if rows:
            rev = pd.concat(rows, ignore_index=True).drop_duplicates(["movie", "particle"], keep="last")
            keep_ids = set(rev.loc[rev["verdict"].isin(allowed), "particle"].astype(int))
        else:
            keep_ids = set()
        n_before = P["particle"].nunique()
        P = P[P["particle"].astype(int).isin(keep_ids)]
        print(f"  curated: {P['particle'].nunique()} of {n_before} filtered tracks carry a verdict in {sorted(allowed)}")
    if P.empty:
        raise ValueError("no clean tracks pass the filters for this movie")
    return P


def load_image(movie_dir: Path, raw_root: Path | None) -> np.ndarray:
    import zarr
    from batch_lyso_interaction import resolve_raw_zarr, ZARR_ARRAY_KEY
    z = resolve_raw_zarr(movie_dir, raw_root)
    arr = np.asarray(zarr.open_group(str(z), mode="r")[ZARR_ARRAY_KEY])
    if arr.ndim != 4:
        raise ValueError(f"{z}: expected (T,C,Y,X), got {arr.shape}")
    return arr


def get_organelle_tracks(movie_dir, raw_root, out_dir, force):
    lp, mp = out_dir / "tracks_lysosome.csv", out_dir / "tracks_mitochondria.csv"
    if lp.exists() and mp.exists() and not force:
        print("  organelle tracks: using cache")
        return pd.read_csv(lp), pd.read_csv(mp)
    from organelle_tracks import track_organelles
    img = load_image(movie_dir, raw_root)
    lys, mito, _, _ = track_organelles(img)
    lys.to_csv(lp, index=False)
    mito.to_csv(mp, index=False)
    return lys, mito


def process_movie(movie_dir, raw_root, out_root, args, seed):
    out_dir = out_root / movie_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.manual_tracks_dir:
        P = load_manual_tracks(Path(args.manual_tracks_dir) / f"{movie_dir.name}.csv", movie_dir.name)
    else:
        P = load_particle_tracks(movie_dir)
    n_clean = int(P["particle"].nunique())
    P = filter_particle_tracks(P, movie_dir.name, args)
    P.to_csv(out_dir / "particle_tracks.csv", index=False)
    uid_of = dict(zip(P["particle"], P["track_uid"]))
    lys, mito = get_organelle_tracks(movie_dir, raw_root, out_dir, args.force_retrack)

    ep_kw = dict(contact_px=args.contact_px, min_contact_frames=args.min_contact_frames,
                 max_gap=args.max_gap, stationary_px=args.stationary_px,
                 cos_thresh=args.cos_thresh)
    summary = {"movie": movie_dir.name, "n_particles": int(P.particle.nunique()), "n_clean_tracks": n_clean,
               "n_lys_tracks": int(lys.particle.nunique()) if len(lys) else 0,
               "n_mito_tracks": int(mito.particle.nunique()) if len(mito) else 0}
    for name, O in (("lysosome", lys), ("mitochondria", mito)):
        ep = ct.find_episodes(P, O, **ep_kw) if len(O) else ct.find_episodes(P, O.reindex(columns=ct.REQUIRED), **ep_kw)
        steps = ct.particle_steps(P, ep)
        # Carry the stable track_uid next to the import-local integer `particle`.
        # Added AFTER the analysis so the analysis inputs are unchanged.
        for tbl in (ep, steps):
            tbl.insert(1, "track_uid", tbl["particle"].map(uid_of))
        ep.to_csv(out_dir / f"episodes_{name}.csv", index=False)
        steps.to_csv(out_dir / f"steps_{name}.csv", index=False)
        if args.n_perm > 0 and len(O):
            null = ct.shifted_null(P, O, n_perm=args.n_perm, mode="local",
                                   shift_range=(args.shift_min, args.shift_max),
                                   seed=seed, **ep_kw)
        else:
            null = pd.DataFrame(columns=["n_episodes", "frac_particles_with_episode",
                                         "particle_frames_in_episode",
                                         "frac_particle_frames_in_episode"])
        null["n_particles"] = summary["n_particles"]
        null["n_particle_frames"] = len(P)
        null.to_csv(out_dir / f"null_{name}.csv", index=False)
        summary[f"{name}_episodes"] = len(ep)
        print(f"  {name}: {len(ep)} episodes"
              + (f" | null mean {null.n_episodes.mean():.2f}" if len(null) else ""))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch_root", type=Path)
    ap.add_argument("--raw-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="default: <batch_root>/cotracking")
    ap.add_argument("--movie", action="append")
    ap.add_argument("--contact-um", type=float, default=1.0,
                    help="Contact distance in micrometres: a particle and an organelle centroid this close on a frame "
                         "count as in contact (default 1 um = 9.23 px at 0.1083 um per pixel)")
    ap.add_argument("--contact-px", type=float, default=None,
                    help="Contact distance in pixels; overrides --contact-um (the first analysis run used 10 px)")
    ap.add_argument("--pixel-size-um", type=float, default=None,
                    help="Pixel size for the um to px conversion (default: TrainTracks.units.PIXEL_SIZE_UM)")
    ap.add_argument("--min-contact-frames", type=int, default=3)
    ap.add_argument("--max-gap", type=int, default=1)
    ap.add_argument("--stationary-px", type=float, default=5.0)
    ap.add_argument("--cos-thresh", type=float, default=0.5)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--shift-min", type=float, default=40.0)
    ap.add_argument("--shift-max", type=float, default=120.0)
    ap.add_argument("--force-retrack", action="store_true")
    ap.add_argument("--min-extent", type=float, default=0.0,
                    help="Analyse only clean tracks whose extent (largest range in y or x) is at least this many px "
                         "(default 0 = all clean tracks)")
    ap.add_argument("--min-nodes", type=int, default=0, help="Analyse only clean tracks with at least this many nodes")
    ap.add_argument("--min-moving-steps", type=int, default=0,
                    help="Analyse only clean tracks with at least this many steps above 2 px per frame")
    ap.add_argument("--manual-tracks-dir", type=Path, default=None,
                    help="Use the hand-annotated tracks (<dir>/<movie>.csv) instead of the pipeline's clean tracks, "
                         "for the movies that have an annotation: runs the identical analysis on the manual ground "
                         "truth. batch_root is still needed (movie folders, metadata.json for the raw movie).")
    ap.add_argument("--keep-verdicts", default=None,
                    help="Comma-separated review verdicts to keep (for example good,real_only_after_preprocessing): a "
                         "curated analysis of the filtered tracks that were labelled in the visual review")
    ap.add_argument("--review-dir", type=Path, default=None,
                    help="Folder with the track_review_<movie>*.csv files (for --keep-verdicts)")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    from TrainTracks.units import PIXEL_SIZE_UM, um_to_px
    args.pixel_size_um = args.pixel_size_um or PIXEL_SIZE_UM
    if args.contact_px is None:
        args.contact_px = um_to_px(args.contact_um, args.pixel_size_um)
    else:
        args.contact_um = args.contact_px * args.pixel_size_um
    print(f"Contact distance: {args.contact_um:.3f} um = {args.contact_px:.2f} px "
          f"(pixel size {args.pixel_size_um:.5f} um)")

    batch_root = args.batch_root.expanduser().resolve()
    raw_root = args.raw_root.expanduser().resolve() if args.raw_root else None
    out_root = (args.out or batch_root / "cotracking").expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    movie_dirs = sorted(p for p in batch_root.iterdir()
                        if p.is_dir() and (p / "tracks_clean.geff").exists())
    if args.movie:
        movie_dirs = [p for p in movie_dirs if p.name in set(args.movie)]
    if args.manual_tracks_dir:
        mdir = Path(args.manual_tracks_dir).expanduser().resolve()
        args.manual_tracks_dir = mdir
        movie_dirs = [p for p in movie_dirs if (mdir / f"{p.name}.csv").exists()]
    if not movie_dirs:
        raise FileNotFoundError(f"No movie dirs with tracks_clean.geff in {batch_root}")
    print(f"{len(movie_dirs)} movies -> {out_root}\n")

    rows, errors = [], []
    for i, md in enumerate(movie_dirs):
        print("=" * 70, f"\n{md.name}  ({i + 1}/{len(movie_dirs)})")
        try:
            rows.append(process_movie(md, raw_root, out_root, args, seed=1000 + i))
        except Exception as exc:
            errors.append({"movie": md.name, "error": str(exc), "traceback": traceback.format_exc()})
            print(f"  ERROR: {exc}")
            if args.strict:
                raise

    pd.DataFrame(rows).to_csv(out_root / "movie_summary.csv", index=False)
    (out_root / "cotracking_params.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, indent=2))
    if errors:
        pd.DataFrame(errors).to_csv(out_root / "cotracking_errors.csv", index=False)
    print(f"\nDone: {len(rows)} ok, {len(errors)} failed. Next:\n"
          f"  python {HERE / 'summarize_cotracking_velocity.py'} {out_root}")


if __name__ == "__main__":
    main()
