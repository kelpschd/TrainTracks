"""Physical units of the imaging data, in one place.

Distances that matter biologically (the lysosome contact distance, the 'near a lysosome' distance) are defined in
micrometres and converted to pixels with this pixel size, so they read the same in the methods and do not silently depend on
the magnification. The value is the one used in analysis/analysis_20261026.qmd (221.758 um across 2047 pixels = 0.108333 um
per pixel); check it against the .nd2 calibration if the imaging settings ever change.
"""

PIXEL_SIZE_UM = 0.108333333333333  # micrometres per pixel


def um_to_px(um: float, pixel_size_um: float = PIXEL_SIZE_UM) -> float:
    """Micrometres to pixels."""
    return um / pixel_size_um


def px_to_um(px: float, pixel_size_um: float = PIXEL_SIZE_UM) -> float:
    """Pixels to micrometres."""
    return px * pixel_size_um
