from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class TransformParams:
    original_size: Tuple[float, float]
    original_roi: Tuple[float, float, float, float]
    original_scale: float = 1.0
    preprocessed_roi: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    preprocessed_roi_scale: float = 1.0
    preprocessed_roi_padding: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    sw_preprocess: bool = True
    processed: bool = True


def map_coordinates_to_original(x: np.ndarray, y: np.ndarray, params: TransformParams) -> tuple[np.ndarray, np.ndarray]:
    """Python port of BaseModel::map_coordinates_to_original from C++."""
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
