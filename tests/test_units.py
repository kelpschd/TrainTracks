"""Pin the pixel size and the unit conversions (TrainTracks.units)."""
from TrainTracks.units import PIXEL_SIZE_UM, px_to_um, um_to_px


def test_pixel_size_is_the_analysis_value():
    assert abs(PIXEL_SIZE_UM - 0.108333333333333) < 1e-12


def test_one_micrometre_is_9_23_px():
    assert abs(um_to_px(1.0) - 9.2307692) < 1e-6
    assert abs(px_to_um(10.0) - 1.0833333) < 1e-6


def test_round_trip():
    assert abs(px_to_um(um_to_px(2.5)) - 2.5) < 1e-12
