from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Detections:
    """Container for object detection results.

    Coordinates are absolute pixels in original image space, origin at the
    top-left. All three arrays must be the same length.

    Attributes:
        boxes: Bounding boxes, shape (N, 4) in xyxy format.
        scores: Confidence per box, shape (N,).
        labels: Class ID per box, shape (N,).
    """

    boxes: np.ndarray  # shape: (N, 4) in xyxy format
    scores: np.ndarray  # shape: (N,)
    labels: np.ndarray  # shape: (N,)


@dataclass(frozen=True)
class Keypoints:
    """Container for keypoint/pose results.

    Coordinates are absolute pixels in original image space, origin at the
    top-left.

    Attributes:
        keypoints: Keypoint coordinates, shape (N, K, 2) as (x, y) per point.
        scores: Optional per-keypoint or per-instance confidence, shape (N, K)
            or (N,). `None` when the model exposes no confidence.
    """

    keypoints: np.ndarray  # shape: (N, K, 2)
    scores: Optional[np.ndarray] = None  # shape: (N, K) or (N,)


@dataclass(frozen=True)
class OBBDetections:
    """Container for oriented bounding box detection results.

    - `centers`: shape (N, 2) with (x, y) in original image coordinates
    - `sizes`: shape (N, 2) with (width, height) in original image coordinates
    - `angles`: shape (N,) rotation angles in degrees
    - `scores`, `labels`: optional metadata similar to `Detections`

    All arrays must be the same length.

    Attributes:
        centers: Box centers, shape (N, 2) as (cx, cy).
        sizes: Box extents, shape (N, 2) as (w, h).
        angles: Rotation per box in degrees, shape (N,).
        scores: Confidence per box, shape (N,).
        labels: Class ID per box, shape (N,).
    """

    centers: np.ndarray  # shape: (N, 2) (cx, cy)
    sizes: np.ndarray  # shape: (N, 2) (w, h)
    angles: np.ndarray  # shape: (N,) rotation in degrees
    scores: np.ndarray  # shape: (N,)
    labels: np.ndarray  # shape: (N,)
 
