"""Pin the track-class flags written by scripts/export_track_classes.py."""
import importlib.util
from pathlib import Path

import pandas as pd

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_track_classes.py"
_spec = importlib.util.spec_from_file_location("export_track_classes", _SCRIPT)
etc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(etc)


def _track(points, pid):
    return pd.DataFrame([(pid, i, y, x, f"uid{pid}") for i, (y, x) in enumerate(points)],
                        columns=["particle", "frame", "y", "x", "track_uid"])


def test_rules_are_the_documented_values():
    assert etc.RULES == {"primary": (45.0, 10, 3), "strict": (60.0, 10, 3),
                         "extent45": (45.0, 0, 3), "moving30": (30.0, 0, 3)}


def test_flags():
    df = pd.concat([
        _track([(0, 10 * i) for i in range(12)], 1),   # extent 110, 12 nodes: passes everything
        _track([(0, 10 * i) for i in range(6)], 2),    # extent 50, 6 nodes: no node minimum -> extent45, moving30 only
        _track([(0, 10 * i) for i in range(4)], 3),    # extent 30, 4 nodes: moving30 only
        _track([(0, 0.2 * i) for i in range(12)], 4),  # stationary: nothing
    ])
    t = etc.class_table(df, "m").set_index("particle")
    assert list(t.loc[1, ["passes_primary", "passes_strict", "passes_extent45", "passes_moving30"]]) == [True] * 4
    assert list(t.loc[2, ["passes_primary", "passes_strict", "passes_extent45", "passes_moving30"]]) == [False, False, True, True]
    assert list(t.loc[3, ["passes_primary", "passes_strict", "passes_extent45", "passes_moving30"]]) == [False, False, False, True]
    assert not t.loc[4, [c for c in t.columns if c.startswith("passes_")]].any()
    assert t.loc[1, "track_uid"] == "uid1" and t.loc[1, "n_nodes"] == 12 and t.loc[1, "movie"] == "m"
