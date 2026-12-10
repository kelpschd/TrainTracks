"""The optical-flow module: the default path must equal the original implementation bit for bit (every existing
flow.zarr was made with it), and the optional blur / no-CLAHE / preprocessed-source extras must behave as documented.
Needs OpenCV and scikit-image (skipped otherwise)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("skimage")
from skimage.exposure import equalize_adapthist  # noqa: E402

from TrainTracks.flow import compute_optical_flow, compute_optical_flow_gray  # noqa: E402

PARAMS = dict(
    kernel_size=(16, 16), clip_limit=0.01, pyr_scale=0.6, levels=5, winsize=15, iterations=8,
    poly_n=3, poly_sigma=0.7, flags=int(cv2.OPTFLOW_FARNEBACK_GAUSSIAN), temporal_smoothing_sigma=0.7,
)


def _legacy_compute_optical_flow(img_stack, params):
    """Copy of the implementation before blur / clahe / source options were added."""
    gray = img_stack[:, 0]
    min_int_val = gray.min()
    max_int_val = gray.max()
    denom = max_int_val - min_int_val
    if denom == 0:
        arr_norm = np.zeros_like(gray, dtype=np.uint8)
    else:
        arr_norm = ((gray - min_int_val) / denom * 255).astype(np.uint8)
    kernel_size = list(params["kernel_size"])
    clip_limit = params["clip_limit"]
    prev = equalize_adapthist(arr_norm[0], kernel_size=kernel_size, clip_limit=clip_limit)
    prev = (prev * 255).astype(np.uint8)
    T, Y, X = arr_norm.shape
    flow = np.zeros((T - 1, Y, X, 2), dtype=np.float32)
    prev_flow = None
    for i in range(1, T):
        curr = equalize_adapthist(arr_norm[i], kernel_size=kernel_size, clip_limit=clip_limit)
        curr = (curr * 255).astype(np.uint8)
        current_flow = cv2.calcOpticalFlowFarneback(
            prev, curr, None, pyr_scale=params["pyr_scale"], levels=params["levels"], winsize=params["winsize"],
            iterations=params["iterations"], poly_n=params["poly_n"], poly_sigma=params["poly_sigma"],
            flags=params["flags"],
        )
        sigma = params["temporal_smoothing_sigma"]
        if prev_flow is not None:
            current_flow = sigma * current_flow + (1.0 - sigma) * prev_flow
        flow[i - 1] = current_flow.astype(np.float32)
        prev = curr
        prev_flow = current_flow
    return flow


def _moving_blobs(T=4, shift=6, size=96, seed=0):
    """(T, 1, size, size) uint16 stack with a bright Gaussian blob moving ``shift`` px per frame in x, plus noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    stack = np.zeros((T, 1, size, size), np.uint16)
    for t in range(T):
        cx = 20 + shift * t
        blob = 3000 * np.exp(-((yy - 48) ** 2 + (xx - cx) ** 2) / (2 * 2.0 ** 2))
        stack[t, 0] = (200 + blob + rng.normal(0, 20, (size, size))).clip(0, 65535).astype(np.uint16)
    return stack


def test_default_path_equals_the_original_implementation():
    stack = _moving_blobs()
    new = compute_optical_flow(stack, PARAMS)
    old = _legacy_compute_optical_flow(stack, PARAMS)
    assert new.shape == old.shape == (3, 96, 96, 2)
    assert np.array_equal(new, old)


def test_gray_function_matches_the_stack_function():
    stack = _moving_blobs()
    assert np.array_equal(compute_optical_flow_gray(stack[:, 0], PARAMS), compute_optical_flow(stack, PARAMS))


def test_blur_and_no_clahe_change_the_result_and_keep_the_shape():
    gray = _moving_blobs()[:, 0]
    base = compute_optical_flow_gray(gray, PARAMS)
    blurred = compute_optical_flow_gray(gray, {**PARAMS, "blur_sigma": 2.0})
    no_clahe = compute_optical_flow_gray(gray, {**PARAMS, "clahe": False})
    assert blurred.shape == no_clahe.shape == base.shape
    assert not np.array_equal(blurred, base)
    assert not np.array_equal(no_clahe, base)


def test_temporal_smoothing_only_affects_later_transitions():
    gray = _moving_blobs(T=4)[:, 0]
    none = compute_optical_flow_gray(gray, {**PARAMS, "temporal_smoothing_sigma": 1.0})
    smoothed = compute_optical_flow_gray(gray, {**PARAMS, "temporal_smoothing_sigma": 0.7})
    assert np.array_equal(none[0], smoothed[0])        # the first transition has no previous flow to blend
    assert not np.array_equal(none[1], smoothed[1])    # later ones blend in the previous flow


def test_the_flow_follows_a_blob_moving_in_x():
    gray = _moving_blobs(shift=6)[:, 0]
    flow = compute_optical_flow_gray(gray, {**PARAMS, "winsize": 9, "blur_sigma": 2.0, "temporal_smoothing_sigma": 1.0})
    dx = flow[0, 48, 20, 0]   # the flow lives on frame 0's grid: sample where the blob is in frame 0 (x = 20)
    assert 2.0 < dx < 10.0    # it moves +6 px per frame in x


def test_bad_input_shapes_are_rejected():
    with pytest.raises(ValueError):
        compute_optical_flow(np.zeros((3, 8, 8), np.uint16), PARAMS)
    with pytest.raises(ValueError):
        compute_optical_flow_gray(np.zeros((8, 8), np.uint16), PARAMS)
    with pytest.raises(ValueError):
        compute_optical_flow_gray(np.zeros((1, 8, 8), np.uint16), PARAMS)
