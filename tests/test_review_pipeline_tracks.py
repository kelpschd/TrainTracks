"""Pin the pure parts of scripts/review_pipeline_tracks.py (class assignment, sampling, miss analysis, summary)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review_pipeline_tracks.py"
_spec = importlib.util.spec_from_file_location("review_pipeline_tracks", _SCRIPT)
rpt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rpt)


def _track(points, pid):
    return pd.DataFrame([(pid, i, y, x) for i, (y, x) in enumerate(points)], columns=["particle", "frame", "y", "x"])


MOVING = [(0, 10 * i) for i in range(8)]                                   # 70 px, 7 moving steps, no pauses
MOVING_PAUSES = [(0, 0), (0, 12), (0, 24), (0, 36), (0, 36.1), (0, 36.2), (0, 36.3), (0, 36.4), (0, 48)]
SHORT_RANGE = [(0, 2 * i) for i in range(8)]                               # 14 px
STATIONARY = [(0, 0.2 * i) for i in range(8)]                              # 1.4 px


def _all():
    return pd.concat([_track(MOVING, 1), _track(MOVING_PAUSES, 2), _track(SHORT_RANGE, 3), _track(STATIONARY, 4)])


def test_assign_strata():
    s = rpt.assign_strata(_all())
    assert s[1] == "moving" and s[2] == "moving_pauses" and s[3] == "short_range" and s[4] == "stationary"


def test_sample_is_stratified_shuffled_and_reproducible():
    strata = pd.Series(["moving"] * 5 + ["stationary"] * 7 + ["short_range"] * 2, index=range(14))
    a = rpt.sample_tracks(strata, 3, seed=1)
    assert a == rpt.sample_tracks(strata, 3, seed=1)
    classes = [c for _, c in a]
    assert classes.count("moving") == 3 and classes.count("stationary") == 3 and classes.count("short_range") == 2
    assert classes != sorted(classes)  # shuffled across classes


def test_best_track_fraction_and_detected():
    spots = pd.DataFrame({"frame": [0, 1, 2, 3], "y": [0.0] * 4, "x": [0.0, 10.0, 20.0, 30.0]})
    pred = pd.concat([_track([(0, 0), (0, 10), (0, 20)], 7),  # follows the first three spots
                      _track([(0, 31)], 8).assign(frame=3)])
    assert abs(rpt.best_track_fraction(spots, pred) - 0.75) < 1e-9
    assert rpt.best_track_fraction(spots, pred.iloc[:0]) == 0.0
    dets = pd.DataFrame({"frame": [0, 1], "y": [0.0, 0.0], "x": [1.0, 50.0]})
    assert abs(rpt.fraction_detected(spots, dets) - 0.25) < 1e-9


def test_missed_reason_rules():
    assert rpt.missed_reason(0.9, 0.9, 0.8) == "covered"
    assert rpt.missed_reason(0.2, 0.0, 0.0) == "not detected"
    assert rpt.missed_reason(0.9, 0.7, 0.1) == "tracked, then removed by cleaning"
    assert rpt.missed_reason(0.9, 0.2, 0.1) == "detected but broken or mislinked"


def test_analyse_missed_and_summary():
    manual = pd.concat([_track(MOVING, 1), _track(MOVING, 2).assign(y=lambda d: d.y + 200)])
    clean = _track(MOVING, 5)  # follows annotated track 1 only
    dets = pd.DataFrame({"frame": range(8), "y": [200.0] * 8, "x": [10.0 * i for i in range(8)]})  # detects track 2 only
    t = rpt.analyse_missed(manual, dets, clean, clean).set_index("particle")
    assert t.loc[1, "reason"] == "covered" and t.loc[2, "reason"] == "detected but broken or mislinked"
    v = pd.DataFrame({"stratum": ["moving", "moving", "stationary"], "verdict": ["good", "not_a_particle", "not_a_particle"]})
    s = rpt.summarize_verdicts([v])
    assert s.loc["moving", "n"] == 2 and s.loc["stationary", "not_a_particle_share"] == 1.0
