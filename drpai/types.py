from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Detections:
    """Container for object detection results."""

    boxes: np.ndarray  # shape: (N, 4) in xyxy format
    scores: np.ndarray  # shape: (N,)
    labels: np.ndarray  # shape: (N,)


@dataclass(frozen=True)
class Keypoints:
    """Container for keypoint/pose results."""

    keypoints: np.ndarray  # shape: (N, K, 2)
    scores: Optional[np.ndarray] = None  # shape: (N, K) or (N,)


@dataclass(frozen=True)
class OBBDetections:
    """Container for oriented bounding box detection results.

    - `centers`: shape (N, 2) with (x, y) in original image coordinates
    - `sizes`: shape (N, 2) with (width, height) in original image coordinates
    - `angles`: shape (N,) rotation angles in degrees
    - `scores`, `labels`: optional metadata similar to `Detections`
    """

    centers: np.ndarray  # shape: (N, 2) (cx, cy)
    sizes: np.ndarray  # shape: (N, 2) (w, h)
    angles: np.ndarray  # shape: (N,) rotation in degrees
    scores: np.ndarray  # shape: (N,)
    labels: np.ndarray  # shape: (N,)
 
