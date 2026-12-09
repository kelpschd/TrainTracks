"""The "moving track" rule used to describe the manual ground truth and to score against it.

The manual annotation covers moving particles and ignores stationary or near-stationary puncta, but
moving particles may pause. So "moving" is decided for a whole track, never per step:

    extent       the longest side of the track's bounding box (px)
    moving step  a step between consecutive spots faster than ``pause_speed`` px per frame
                 (distance divided by the frame gap, so a skipped frame does not inflate speed)

A track is moving when ``extent >= min_extent`` AND it has at least ``min_moving_steps`` moving steps.
Pauses inside a moving track are kept. Defaults (30 px, 3 steps, 2 px per frame) were chosen on
2026-12-07/08 from the first two annotated movies; see docs/ground_truth.md. Change them there and here
together, and re-run the checks that cite them.

Pure numpy/pandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_EXTENT_PX = 30.0
MIN_MOVING_STEPS = 3
PAUSE_SPEED_PX_PER_FRAME = 2.0


def track_motion_features(
    track_df: pd.DataFrame,
    pause_speed: float = PAUSE_SPEED_PX_PER_FRAME,
) -> pd.DataFrame:
    """One row per ``particle`` (columns ``particle, frame, y, x``): n_spots, extent, net_displacement,
    n_steps, n_moving_steps and pause_fraction (share of steps at or below ``pause_speed``)."""
    rows = []
    for pid, g in track_df.sort_values(["particle", "frame"]).groupby("particle", sort=True):
        frames = g["frame"].to_numpy(dtype=float)
        ys = g["y"].to_numpy(dtype=float)
        xs = g["x"].to_numpy(dtype=float)
        n = len(g)
        if n >= 2:
            gap = np.maximum(np.diff(frames), 1.0)
            speed = np.hypot(np.diff(ys), np.diff(xs)) / gap
            n_moving = int(np.sum(speed > pause_speed))
            pause_fraction = float(np.mean(speed <= pause_speed))
        else:
            n_moving, pause_fraction = 0, np.nan
        rows.append(
            dict(
                particle=int(pid),
                n_spots=n,
                extent=float(max(ys.max() - ys.min(), xs.max() - xs.min())),
                net_displacement=float(np.hypot(ys[-1] - ys[0], xs[-1] - xs[0])),
                n_steps=n - 1,
                n_moving_steps=n_moving,
                pause_fraction=pause_fraction,
            )
        )
    return pd.DataFrame(
        rows,
        columns=["particle", "n_spots", "extent", "net_displacement", "n_steps", "n_moving_steps", "pause_fraction"],
    )


def moving_tracks(
    track_df: pd.DataFrame,
    min_extent: float = MIN_EXTENT_PX,
    min_moving_steps: int = MIN_MOVING_STEPS,
    pause_speed: float = PAUSE_SPEED_PX_PER_FRAME,
) -> pd.Series:
    """Boolean Series indexed by ``particle``: True for tracks that satisfy the moving rule."""
    feats = track_motion_features(track_df, pause_speed).set_index("particle")
    return (feats["extent"] >= min_extent) & (feats["n_moving_steps"] >= min_moving_steps)
