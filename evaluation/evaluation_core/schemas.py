from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class EvaluationError(ValueError):
    """Raised when evaluator inputs are invalid or cannot be evaluated."""


@dataclass(frozen=True)
class DetectionObject:
    class_id: int
    class_name: str
    bbox_xyxy_abs: list[float]
    score: float | None = None


@dataclass(frozen=True)
class OBBObject:
    class_id: int
    class_name: str
    polygon_abs: list[list[float]]
    score: float | None = None


@dataclass(frozen=True)
class KeypointObject:
    class_id: int
    class_name: str
    keypoints_abs: list[list[float]]
    scores: list[float] | None = None


@dataclass(frozen=True)
class MetricOutput:
    overall: dict[str, Any]
    per_class: dict[str, Any]
    per_keypoint: dict[str, Any]
    sample_metrics: dict[str, Any]
    warnings: list[str]
