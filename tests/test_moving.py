"""Pin the moving-track rule (TrainTracks.moving)."""
import numpy as np
import pandas as pd

from TrainTracks import moving
from TrainTracks.moving import moving_tracks, track_motion_features


def _track(points, pid=1, t0=0, frames=None):
    frames = frames if frames is not None else [t0 + i for i in range(len(points))]
    return pd.DataFrame(
        [(pid, f, y, x) for f, (y, x) in zip(frames, points)],
        columns=["particle", "frame", "y", "x"],
    )


MOVER = [(0, 8 * i) for i in range(8)]                       # 56 px extent, 7 moving steps
STATIONARY = [(0, 0.5 * (i % 2)) for i in range(10)]         # jitter only
STOP_AND_GO = [(0, 0), (0, 10), (0, 20), (0, 20.5), (0, 21), (0, 21.2), (0, 21.4), (0, 31), (0, 41)]
SHORT_WIGGLE = [(0, 0), (0, 5), (0, 0), (0, 5), (0, 0), (0, 5)]   # 5 px extent, many moving steps


def test_defaults_are_the_chosen_values():
    assert moving.MIN_EXTENT_PX == 30.0
    assert moving.MIN_MOVING_STEPS == 3
    assert moving.PAUSE_SPEED_PX_PER_FRAME == 2.0


def test_mover_is_moving_and_stationary_is_not():
    df = pd.concat([_track(MOVER, pid=1), _track(STATIONARY, pid=2)])
    out = moving_tracks(df)
    assert bool(out[1]) is True
    assert bool(out[2]) is False


def test_pauses_inside_a_moving_track_are_kept():
    out = moving_tracks(_track(STOP_AND_GO, pid=7))
    assert bool(out[7]) is True
    feats = track_motion_features(_track(STOP_AND_GO, pid=7)).set_index("particle").loc[7]
    assert feats["n_moving_steps"] == 4
    assert 0.4 < feats["pause_fraction"] < 0.6


def test_extent_is_required_not_just_many_steps():
    out = moving_tracks(_track(SHORT_WIGGLE, pid=3))
    assert bool(out[3]) is False  # 5 px extent even though every step is above the pause speed


def test_a_skipped_frame_does_not_inflate_speed():
    # 10 px over a gap of 5 frames is 2 px per frame: a pause, not a moving step.
    df = _track([(0, 0), (0, 10)], frames=[0, 5])
    feats = track_motion_features(df).iloc[0]
    assert feats["n_moving_steps"] == 0


def test_single_spot_track_is_not_moving():
    df = _track([(5, 5)], pid=9)
    assert bool(moving_tracks(df)[9]) is False
