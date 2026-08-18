from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class TransformParams:
    """Preprocessing geometry needed to map model output back to the image.

    A model's `preprocess` records these values and its `postprocess` consumes
    them through `map_coordinates_to_original`; there is no context object
    between the two stages.

    Note that `preprocessed_roi_scale` is a single isotropic scalar, so this
    dataclass can describe an aspect-preserving letterbox but **not** a squash
    resize with differing x and y scales. Models that squash must map
    coordinates themselves.

    Attributes:
        original_size: Source image size as (width, height) in pixels.
        original_roi: Region of the source image that was fed to preprocessing,
            as (x, y, width, height). Full frame for whole-image models.
        original_scale: Scale applied to reach the ROI, used only when
            `sw_preprocess` is `False`.
        preprocessed_roi: Destination ROI within the model input, as
            (x, y, width, height). Used only when `sw_preprocess` is `False`.
        preprocessed_roi_scale: Isotropic resize factor from ROI pixels to model
            input pixels. Treated as 1.0 if zero.
        preprocessed_roi_padding: Padding added when fitting the ROI into the
            model input, as (left, top, right, bottom). Only left and top affect
            the inverse mapping.
        sw_preprocess: `True` when preprocessing ran in software on the host or
            board, selecting the pad-then-unscale inverse. `False` selects the
            hardware-preprocessing inverse.
        processed: `False` marks coordinates as already in original space, and
            `map_coordinates_to_original` passes them through untouched.
    """

    original_size: Tuple[float, float]
    original_roi: Tuple[float, float, float, float]
    original_scale: float = 1.0
    preprocessed_roi: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    preprocessed_roi_scale: float = 1.0
    preprocessed_roi_padding: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    sw_preprocess: bool = True
    processed: bool = True


def map_coordinates_to_original(x: np.ndarray, y: np.ndarray, params: TransformParams) -> tuple[np.ndarray, np.ndarray]:
    """Map model-input coordinates back to original image space.

    Inverts the preprocessing geometry recorded in `params`. For software
    preprocessing this removes the letterbox padding, undoes the resize, then
    adds the ROI offset. Every result the toolchain reports must pass through
    this step (or an equivalent), because the prediction-set contract is
    absolute pixels in original image space.

    Transform corner points rather than a center plus a size: scaling width and
    height alone happens to work under symmetric padding but breaks as soon as
    an ROI offset is non-zero.

    Args:
        x: X coordinates in model input space, any shape.
        y: Y coordinates in model input space, matching `x`.
        params: Geometry recorded during preprocessing. A squash resize cannot
            be expressed here — see `TransformParams`.

    Returns:
        Tuple of `(x, y)` float32 arrays in original image pixels, clipped to
        the image bounds. Inputs are returned unchanged when
        `params.processed` is `False`.
    """
    if not params.processed:
        return x, y

    x_m = np.asarray(x, dtype=np.float32).copy()
    y_m = np.asarray(y, dtype=np.float32).copy()

    if params.sw_preprocess:
        # 1) remove letterbox/top-left padding
        x_m -= float(params.preprocessed_roi_padding[0])
        y_m -= float(params.preprocessed_roi_padding[1])
        # 2) undo inference-scale
        s = float(params.preprocessed_roi_scale) if float(params.preprocessed_roi_scale) != 0.0 else 1.0
        x_m /= s
        y_m /= s
        # 3) add original ROI offset
        x_m += float(params.original_roi[0])
        y_m += float(params.original_roi[1])
    else:
        s = float(params.preprocessed_roi_scale) if float(params.preprocessed_roi_scale) != 0.0 else 1.0
        x_m /= s
        y_m /= s
        x_m += float(params.preprocessed_roi[0])
        y_m += float(params.preprocessed_roi[1])
        os = float(params.original_scale) if float(params.original_scale) != 0.0 else 1.0
        x_m /= os
        y_m /= os

    ow, oh = float(params.original_size[0]), float(params.original_size[1])
    x_m = np.clip(x_m, 0.0, max(0.0, ow - 1.0))
    y_m = np.clip(y_m, 0.0, max(0.0, oh - 1.0))
    return x_m, y_m
