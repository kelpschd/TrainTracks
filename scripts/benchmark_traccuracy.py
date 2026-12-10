#!/usr/bin/env python3
"""
Score every benchmark arm against the manual ground truth with traccuracy, one split at a time.

For each movie and arm the predicted tracks and the manual tracks are turned into track graphs (nodes are spots,
edges join consecutive spots of a track) and compared with traccuracy's point matcher (one-to-one, same frame, within
``--radius`` px), reporting node and edge recall, precision and F1 plus the track-overlap measures (target
effectiveness, track purity, track fractions). Results are given per movie and pooled over the movies of the split
(counts summed, with a 95% interval from a bootstrap over movies).

Two views of every arm:
    all     every predicted track
    moving  only predicted tracks that satisfy the moving rule (TrainTracks.moving), the class of particles the
            manual annotation covers; precision is only meaningful in this view, because the annotation leaves out
            stationary and short-range puncta

Splits: ``--split tuning`` (wells 1 to 4) is for development. ``--split heldout`` (wells 5 to 8) refuses to run unless
you pass ``--frozen-settings FILE``, a JSON file that records the settings chosen on the tuning movies; the file is copied
into the output folder and its hash is written into every result row, so each held-out number says which settings
produced it. Score the held-out movies once, after freezing.

Arms are given as ``--arm NAME=KIND:FOLDER`` (repeatable); KIND is
    geff    FOLDER/<movie>/tracks_clean.geff      (an ILP results folder)
    csv     FOLDER/<movie>_kalman_tracks.csv      (Kalman arms B, F)
    valid   FOLDER/<movie>_valid_tracks.csv       (the old pruned tracks, arm C)
    trackmate  FOLDER/<movie>_trackmate.xml       (TrackMate "export tracks to XML"; positions in um, converted
                                                   with --trackmate-um-per-px)
Without ``--arm`` the standard arms are used, found under the experiment folder.

Usage:
    python scripts/benchmark_traccuracy.py --split tuning
    python scripts/benchmark_traccuracy.py --split tuning --arm "E-48=geff:$DS/results_t00013_n10_e48_fw9b2l6ns"
    python scripts/benchmark_traccuracy.py --split heldout --frozen-settings frozen_settings.json --arm ...

Writes traccuracy_long.csv (per movie), traccuracy_pooled.csv and a copy of the frozen settings to
<manual GT folder>/traccuracy_<split>_<time>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MANUAL_DIRNAME = "20261207_FullManualGT"
TUNING_WELLS = {1, 2, 3, 4}
COUNT_KEYS = [
    "True Positive Nodes", "False Positive Nodes", "False Negative Nodes",
    "True Positive Edges", "False Positive Edges", "False Negative Edges",
]
TRACK_KEYS = ["target_effectiveness", "track_purity", "track_fractions"]
# TrackMate writes micrometres; inferred from the largest coordinate (221.758 um across 2047 px). Check against the
# nd2 calibration and override with --trackmate-um-per-px if it differs.
TRACKMATE_UM_PER_PX = 221.75833333333267 / 2047
SETTINGS = {"trackmate_um_per_px": TRACKMATE_UM_PER_PX}
FROZEN_REQUIRED = ["threshold", "blob_filter", "flow", "edge_selected_constant", "cleaning"]


def well_of(movie: str) -> int:
    m = re.search(r"Well(\d+)", movie)
    if not m:
        raise ValueError(f"Cannot read the well from {movie!r}")
    return int(m.group(1))


def split_of(movie: str) -> str:
    return "tuning" if well_of(movie) in TUNING_WELLS else "heldout"


def load_frozen_settings(path: Path) -> tuple[dict, str]:
    """The frozen settings (a JSON object) and the SHA-256 of the file."""
    raw = Path(path).read_bytes()
    settings = json.loads(raw)
    missing = [k for k in FROZEN_REQUIRED if k not in settings]
    if missing:
        raise SystemExit(f"{path}: the frozen settings must contain {FROZEN_REQUIRED}; missing {missing}")
    return settings, hashlib.sha256(raw).hexdigest()


def parse_arm(spec: str) -> tuple[str, str, Path]:
    m = re.fullmatch(r"([^=]+)=(geff|csv|valid|trackmate):(.+)", spec)
    if not m:
        raise SystemExit(f"Bad --arm {spec!r}: use NAME=KIND:FOLDER with KIND geff, csv, valid or trackmate")
    return m.group(1), m.group(2), Path(m.group(3)).expanduser()


def default_arms(ds_root: Path, repo_root: Path) -> list[tuple[str, str, Path]]:
    arms = [
        ("B Kalman (own detections)", "csv", ds_root / "armB_kalman_unpruned"),
        ("C Kalman, manually pruned", "valid", repo_root / "ground_truth"),
        ("D ILP no flow -72", "geff", ds_root / "results_t00013_n10_e72_fnone"),
        ("D ILP no flow -48", "geff", ds_root / "results_t00013_n10_e48_fnone"),
        ("D ILP no flow -36", "geff", ds_root / "results_t00013_n10_e36_fnone"),
        ("D ILP no flow -30", "geff", ds_root / "results_t00013_n10_e30_fnone"),
        ("D ILP no flow -24", "geff", ds_root / "results_t00013_n10_e24_fnone"),
        ("E ILP flow -72", "geff", ds_root / "results_t00013_n10_e72_fw9b2l6ns"),
        ("E ILP flow -48", "geff", ds_root / "results_t00013_n10_e48_fw9b2l6ns"),
        ("E ILP flow -36", "geff", ds_root / "results_t00013_n10_e36_fw9b2l6ns"),
        ("E ILP flow -30", "geff", ds_root / "results_t00013_n10_e30_fw9b2l6ns"),
        ("E ILP flow -24", "geff", ds_root / "results_t00013_n10_e24_fw9b2l6ns"),
        ("F Kalman, same detections", "csv", ds_root / "armF_kalman_same_detections"),
        ("F-old Kalman, notebook filters", "csv", ds_root / "armF_kalman_same_detections_oldfilters"),
    ]
    return [a for a in arms if a[2].exists()]


def load_arm_tracks(kind: str, folder: Path, movie: str) -> pd.DataFrame | None:
    """Predicted tracks (particle, frame, y, x) of one arm and movie, or None if the arm has no output for it."""
    if kind == "geff":
        path = folder / movie / "tracks_clean.geff"
        if not path.exists():
            return None
        from funtracks.import_export import import_from_geff  # same import as scripts/batch_traccuracy.py

        sg = import_from_geff(directory=str(path), node_name_map={"time": "t", "pos": ["y", "x"]})
        attrs = sg.graph.node_attrs(unpack=True).to_pandas()
        return pd.DataFrame({
            "particle": attrs["tracklet_id"].astype(int),
            "frame": attrs["t"].astype(int),
            "y": attrs["pos_0"].astype(float),
            "x": attrs["pos_1"].astype(float),
        })
    if kind == "trackmate":
        import xml.etree.ElementTree as ET

        path = folder / f"{movie}_trackmate.xml"
        if not path.exists():
            return None
        rows = []
        for i, particle in enumerate(ET.parse(path).getroot().findall("particle")):
            for d in particle.findall("detection"):
                rows.append((i, int(d.get("t")), float(d.get("y")) / SETTINGS["trackmate_um_per_px"],
                             float(d.get("x")) / SETTINGS["trackmate_um_per_px"]))
        return pd.DataFrame(rows, columns=["particle", "frame", "y", "x"])
    name = f"{movie}_kalman_tracks.csv" if kind == "csv" else f"{movie}_valid_tracks.csv"
    path = folder / name
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df[["particle", "frame", "y", "x"]]


def chains_to_nx(df: pd.DataFrame):
    """Track DataFrame (particle, frame, y, x) -> DiGraph whose nodes are spots and whose edges join consecutive spots."""
    import networkx as nx

    g = nx.DiGraph()
    nid = 0
    for _, grp in df.sort_values(["particle", "frame"]).groupby("particle"):
        prev = None
        for t, y, x in zip(grp["frame"], grp["y"], grp["x"]):
            g.add_node(nid, t=int(t), y=float(y), x=float(x))
            if prev is not None:
                g.add_edge(prev, nid)
            prev = nid
            nid += 1
    return g


def run_accuracy(gt_nx, pred_nx, radius: float) -> dict:
    """traccuracy with a point matcher; the same calls as scripts/batch_traccuracy.py (traccuracy 0.4.x)."""
    from traccuracy import TrackingGraph, run_metrics
    from traccuracy.matchers import PointMatcher
    from traccuracy.metrics import BasicMetrics, TrackOverlapMetrics

    gt = TrackingGraph(gt_nx.copy(), frame_key="t", location_keys=("y", "x"), name="manual")
    pred = TrackingGraph(pred_nx.copy(), frame_key="t", location_keys=("y", "x"), name="pred")
    results, _ = run_metrics(gt_data=gt, pred_data=pred, matcher=PointMatcher(threshold=radius),
                             metrics=[TrackOverlapMetrics(), BasicMetrics()])
    def _flatten(obj, into: dict) -> None:
        # traccuracy 0.4 returns metric results either as objects with .results or as dicts {"name", "results": {...}}
        if hasattr(obj, "results") and not isinstance(obj, dict):
            _flatten(obj.results, into)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list, tuple)) or hasattr(v, "results"):
                    _flatten(v, into)
                else:
                    into[k] = v
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _flatten(item, into)

    flat: dict = {}
    _flatten(results, flat)
    missing = [k for k in COUNT_KEYS + TRACK_KEYS if k not in flat]
    if missing:
        raise RuntimeError(f"traccuracy results lack {missing}; got keys {sorted(flat)}")
    return flat


def score_pair(gt_df: pd.DataFrame, gt_nx, pred_df: pd.DataFrame, radius: float) -> dict:
    """Metrics of one prediction against the manual tracks; an empty prediction scores zero recall."""
    n_gt = len(gt_df)
    e_gt = max(n_gt - gt_df["particle"].nunique(), 0)
    if len(pred_df) == 0:
        out = {k: 0 for k in COUNT_KEYS}
        out["False Negative Nodes"], out["False Negative Edges"] = n_gt, e_gt
        out.update({k: 0.0 for k in TRACK_KEYS})
        return out
    flat = run_accuracy(gt_nx, chains_to_nx(pred_df), radius)
    return {k: flat[k] for k in COUNT_KEYS + TRACK_KEYS}


def pooled_from_counts(rows: pd.DataFrame) -> dict:
    """Pooled recall, precision and F1 for nodes and edges from summed counts (rows: one per movie)."""
    s = rows[COUNT_KEYS].sum()
    out = {}
    for what in ("Nodes", "Edges"):
        tp, fp, fn = s[f"True Positive {what}"], s[f"False Positive {what}"], s[f"False Negative {what}"]
        rec = tp / (tp + fn) if tp + fn else np.nan
        prec = tp / (tp + fp) if tp + fp else np.nan
        f1 = 2 * rec * prec / (rec + prec) if rec == rec and prec == prec and rec + prec > 0 else np.nan
        out[f"{what[:-1].lower()}_recall"], out[f"{what[:-1].lower()}_precision"], out[f"{what[:-1].lower()}_f1"] = rec, prec, f1
    return out


def bootstrap_pooled(rows: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% intervals of pooled node/edge recall and precision, resampling movies."""
    rng = np.random.default_rng(seed)
    keys = ["node_recall", "node_precision", "edge_recall", "edge_precision"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(rows), len(rows))
        p = pooled_from_counts(rows.iloc[idx])
        for k in keys:
            draws[k].append(p[k])
    return {f"{k}_lo": float(np.nanpercentile(v, 2.5)) for k, v in draws.items()} | \
           {f"{k}_hi": float(np.nanpercentile(v, 97.5)) for k, v in draws.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("tuning", "heldout"), required=True)
    ap.add_argument("--frozen-settings", type=Path, help="Required for --split heldout (JSON, see the docstring)")
    ap.add_argument("--arm", action="append", help="NAME=KIND:FOLDER (repeatable); default: the standard arms")
    ap.add_argument("--movies", nargs="+", help="Default: every annotated movie of the split")
    ap.add_argument("--radius", type=float, nargs="+", default=[10.0, 15.0])
    ap.add_argument("--trackmate-um-per-px", type=float, default=TRACKMATE_UM_PER_PX,
                    help="Pixel size for TrackMate XML arms (default %(default).6f)")
    ap.add_argument("--manual-dir", type=Path)
    ap.add_argument("--raw-root", type=Path)
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()

    SETTINGS["trackmate_um_per_px"] = args.trackmate_um_per_px
    frozen, frozen_sha = None, ""
    if args.split == "heldout":
        if args.frozen_settings is None:
            raise SystemExit("Held-out movies are scored once, after the settings are frozen: pass --frozen-settings FILE "
                             "(see the docstring). Do not use the held-out movies to choose settings.")
        frozen, frozen_sha = load_frozen_settings(args.frozen_settings)

    from TrainTracks.config import load_paths

    repo_root = Path(__file__).resolve().parents[1]
    raw_root = args.raw_root
    if raw_root is None:
        paths = load_paths(require=False)
        raw_root = paths.raw_root if paths else None
    if raw_root is None:
        raise SystemExit("Pass --raw-root or set up TrainTracks.toml")
    raw_root = Path(raw_root).expanduser().resolve()
    ds_root = raw_root.parent
    manual_dir = (args.manual_dir or ds_root / DEFAULT_MANUAL_DIRNAME).expanduser().resolve()

    arms = [parse_arm(a) for a in args.arm] if args.arm else default_arms(ds_root, repo_root)
    if not arms:
        raise SystemExit("No arms found: pass --arm NAME=KIND:FOLDER")
    available = sorted(p.stem for p in manual_dir.glob("*.csv") if re.fullmatch(r"sg\d+_Well\d+_\d+", p.stem))
    movies = args.movies or [m for m in available if split_of(m) == args.split]
    wrong = [m for m in movies if split_of(m) != args.split]
    if wrong:
        raise SystemExit(f"These movies are not in the {args.split} split: {wrong}")

    from TrainTracks.moving import moving_tracks

    out_dir = (args.out_dir or manual_dir / f"traccuracy_{args.split}_{time.strftime('%Y%m%d-%H%M%S')}").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if frozen is not None:
        shutil.copy2(args.frozen_settings, out_dir / "frozen_settings.json")

    rows = []
    for movie in movies:
        gt_df = pd.read_csv(manual_dir / f"{movie}.csv")[["particle", "frame", "y", "x"]]
        gt_nx = chains_to_nx(gt_df)
        for name, kind, folder in arms:
            pred = load_arm_tracks(kind, folder, movie)
            if pred is None:
                print(f"  {movie}: no output for arm {name!r}, skipped")
                continue
            views = {"all": pred}
            mv = moving_tracks(pred)
            views["moving"] = pred[pred["particle"].isin(mv[mv].index)]
            for view, pdf in views.items():
                for radius in args.radius:
                    r = score_pair(gt_df, gt_nx, pdf, radius)
                    r.update(movie=movie, arm=name, view=view, radius_px=radius, pred_tracks=int(pdf["particle"].nunique()),
                             pred_nodes=int(len(pdf)), gt_tracks=int(gt_df["particle"].nunique()), gt_nodes=int(len(gt_df)),
                             split=args.split, frozen_sha256=frozen_sha)
                    rows.append(r)
            print(f"  {movie}: {name} scored")
    long = pd.DataFrame(rows)
    if long.empty:
        raise SystemExit("Nothing was scored.")
    long.to_csv(out_dir / "traccuracy_long.csv", index=False)

    pooled = []
    for (arm, view, radius), g in long.groupby(["arm", "view", "radius_px"], sort=False):
        row = dict(arm=arm, view=view, radius_px=radius, movies=len(g), pred_tracks=int(g["pred_tracks"].sum()),
                   split=args.split, frozen_sha256=frozen_sha)
        row.update(pooled_from_counts(g))
        row.update(bootstrap_pooled(g.reset_index(drop=True)))
        row.update({f"mean_{k}": float(g[k].mean()) for k in TRACK_KEYS})
        pooled.append(row)
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(out_dir / "traccuracy_pooled.csv", index=False)

    show = pooled[pooled["radius_px"] == args.radius[0]][
        ["arm", "view", "pred_tracks", "node_recall", "node_precision", "edge_recall", "edge_precision", "mean_target_effectiveness"]]
    print(f"\nPooled over {len(movies)} {args.split} movies, radius {args.radius[0]:g} px:")
    print(show.round(3).to_string(index=False))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
