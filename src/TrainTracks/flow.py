"""Dense optical flow (Farneback) for a movie.

``compute_optical_flow`` takes a (T, C, Y, X) stack and uses channel 0 of the raw data; this is the function that
produced every existing ``flow.zarr`` (parameters: ``FLOW_PARAMS`` in the pipeline, stored in each movie's
``metadata.json`` as ``flow_params``). Output has T-1 frames: ``flow[t]`` is the displacement field for frame t -> t+1,
last axis (dx, dy) as returned by OpenCV.

``compute_optical_flow_gray`` is the same computation on any (T, Y, X) stack, with two optional extras in ``params``
that are off by default (so the default result is unchanged, bit for bit):

* ``blur_sigma``: Gaussian blur of each 8-bit frame before the contrast equalization;
* ``clahe``: set False to skip the contrast equalization.

Flow tuned against the manual ground truth (docs/ground_truth.md, sections 4j to 4k) is computed on the
background-subtracted image with a small window, a blur, six pyramid levels and no temporal smoothing
(``temporal_smoothing_sigma`` = 1.0); the pipeline selects the image with its ``--flow-source`` option.

cv2 / scikit-image / zarr are imported lazily so the module imports cheaply.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def compute_optical_flow(img_stack: np.ndarray, params: dict) -> np.ndarray:
    """
    Compute flow with shape (T-1, Y, X, 2), where flow[t] is frame t -> t+1, from channel 0 of a (T, C, Y, X) stack.
    """
    if img_stack.ndim != 4:
        raise ValueError(f"Expected (T,C,Y,X); got {img_stack.shape}")
    return compute_optical_flow_gray(img_stack[:, 0], params)


def compute_optical_flow_gray(gray: np.ndarray, params: dict) -> np.ndarray:
    """Flow with shape (T-1, Y, X, 2) for a (T, Y, X) stack (see the module docstring for the optional extras)."""
    import cv2
    from skimage.exposure import equalize_adapthist

    if gray.ndim != 3:
        raise ValueError(f"Expected (T,Y,X); got {gray.shape}")
    if gray.shape[0] < 2:
        raise ValueError("Need at least 2 frames to compute optical flow")

    min_int_val = gray.min()
    max_int_val = gray.max()
    denom = max_int_val - min_int_val
    if denom == 0:
        arr_norm = np.zeros_like(gray, dtype=np.uint8)
    else:
        arr_norm = (
            (gray - min_int_val) / denom * 255
        ).astype(np.uint8)

    kernel_size = list(params["kernel_size"])
    clip_limit = params["clip_limit"]
    blur_sigma = params.get("blur_sigma")
    use_clahe = params.get("clahe", True)

    def prepare(frame):
        if blur_sigma:
            frame = cv2.GaussianBlur(frame, (0, 0), blur_sigma)
        if not use_clahe:
            return frame
        out = equalize_adapthist(frame, kernel_size=kernel_size, clip_limit=clip_limit)
        return (out * 255).astype(np.uint8)

    prev = prepare(arr_norm[0])

    T, Y, X = arr_norm.shape
    flow = np.zeros((T - 1, Y, X, 2), dtype=np.float32)
    prev_flow = None

    for i in range(1, T):
        curr = prepare(arr_norm[i])

        current_flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            pyr_scale=params["pyr_scale"],
            levels=params["levels"],
            winsize=params["winsize"],
            iterations=params["iterations"],
            poly_n=params["poly_n"],
            poly_sigma=params["poly_sigma"],
            flags=params["flags"],
        )

        sigma = params["temporal_smoothing_sigma"]
        if prev_flow is not None:
            current_flow = sigma * current_flow + (1.0 - sigma) * prev_flow

        flow[i - 1] = current_flow.astype(np.float32)
        prev = curr
        prev_flow = current_flow

    return flow


def write_flow_zarr(flow: np.ndarray, path: Path) -> None:
    import zarr

    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(path, mode="w")
    arr = root.create_array(
        "flow_raw",
        shape=flow.shape,
        dtype=np.float32,
        chunks=(1, flow.shape[1], flow.shape[2], 2),
    )
    arr[:] = flow
