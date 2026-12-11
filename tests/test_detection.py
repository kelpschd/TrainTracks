"""Tests for the pure-pandas parts of TrainTracks.detection (no skimage needed)."""
import pandas as pd

from TrainTracks.detection import blobs_df_to_tyx, drop_top_rows, filter_dense_blobs


def _blobs(points):
    return pd.DataFrame(
        [{"frame": f, "x": x, "y": y, "size": 2.0} for f, x, y in points]
    )


def test_dense_bin_is_cleared_across_all_frames():
    # 5 detections in the same 5x5 px bin, on different frames -> all removed (>= 5)
    dense = [(f, 12.0, 12.0) for f in range(5)]
    sparse = [(0, 100.0, 100.0), (1, 101.0, 101.0)]
    out = filter_dense_blobs(_blobs(dense + sparse), bin_size=5, blob_filter=5)
    assert len(out) == 2 and set(out.x) == {100.0, 101.0}


def test_four_in_a_bin_survive_with_filter_five():
    out = filter_dense_blobs(_blobs([(f, 12.0, 12.0) for f in range(4)]), bin_size=5, blob_filter=5)
    assert len(out) == 4


def test_floor_binning_splits_neighbouring_bins():
    # x = 9.9 is in bin 5, x = 10.0 is in bin 10 -> 3 + 3 detections, neither bin reaches 5
    pts = [(f, 9.9, 7.0) for f in range(3)] + [(f, 10.0, 7.0) for f in range(3)]
    assert len(filter_dense_blobs(_blobs(pts), bin_size=5, blob_filter=5)) == 6


def test_filter_empty_input_passthrough():
    empty = pd.DataFrame()
    assert filter_dense_blobs(empty, bin_size=5, blob_filter=5) is empty


def test_blobs_df_to_tyx_rounds_and_orders_columns():
    out = blobs_df_to_tyx(_blobs([(3, 10.6, 20.4)]))
    assert list(out.columns) == ["t", "y", "x"]
    assert out.iloc[0].tolist() == [3, 20, 11]


def test_blobs_df_to_tyx_empty():
    out = blobs_df_to_tyx(pd.DataFrame())
    assert list(out.columns) == ["t", "y", "x"] and len(out) == 0


def test_drop_top_rows_removes_row_zero_only():
    # rounded y of 0.4 is row 0 (dropped); 0.6 rounds to row 1 (kept) when one row is dropped
    out = drop_top_rows(_blobs([(0, 10.0, 0.0), (0, 11.0, 0.4), (0, 12.0, 0.6), (0, 13.0, 50.0)]), 1)
    assert sorted(out.x) == [12.0, 13.0]


def test_drop_top_rows_three_and_off():
    pts = _blobs([(0, 1.0, 0.0), (0, 2.0, 2.0), (0, 3.0, 3.0)])
    assert sorted(drop_top_rows(pts, 3).x) == [3.0]
    assert drop_top_rows(pts, 0) is pts


def test_drop_top_rows_empty_passthrough():
    empty = pd.DataFrame()
    assert drop_top_rows(empty, 1) is empty


def test_drop_top_rows_matches_blobs_csv_rows():
    # every detection written with t,y,x and y == 0 must be gone after the drop
    out = blobs_df_to_tyx(drop_top_rows(_blobs([(0, 5.0, 0.3), (0, 6.0, 0.5), (0, 7.0, 4.0)]), 1))
    assert (out["y"] >= 1).all()
