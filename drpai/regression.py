from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any

import numpy as np

from .types import Detections, Keypoints, OBBDetections


@dataclass(frozen=True)
class BaselineRun:
    index: int
    model: str
    image_id: str
    visualization_path: str
    result: Detections | OBBDetections | Keypoints


_RESULT_BLOCK_RE = re.compile(
    r"(?ms)^(?P<model>[A-Za-z0-9_]+)\s+result:\s*(?P<payload>.+?)"
    r"^\s*Preprocess latency:.*?^\s*Inference latency:.*?^\s*Postprocess latency:.*?^\s*Total process time:.*?"
    r"^Saved visualization:\s*(?P<vis>.+?)\s*$"
)


def _safe_eval_result(payload: str) -> Detections | OBBDetections | Keypoints:
    scope = {
        "Detections": Detections,
        "OBBDetections": OBBDetections,
        "Keypoints": Keypoints,
        "array": np.array,
        "float16": np.float16,
        "float32": np.float32,
        "float64": np.float64,
        "int32": np.int32,
        "int64": np.int64,
    }
    result = eval(payload, {"__builtins__": {}}, scope)
    if not isinstance(result, (Detections, OBBDetections, Keypoints)):
        raise ValueError(f"Unsupported parsed result type: {type(result)}")
    return result


def _derive_image_id(visualization_path: str, model: str) -> str:
    name = os.path.basename(visualization_path.strip())
    marker = f"_{model}_vis"
    if marker in name:
        return name.split(marker)[0]
    return os.path.splitext(name)[0]


def parse_demo_log_baseline(log_text: str) -> list[BaselineRun]:
    runs: list[BaselineRun] = []
    for idx, match in enumerate(_RESULT_BLOCK_RE.finditer(log_text)):
        model = match.group("model").strip()
        payload = match.group("payload").strip()
        vis = match.group("vis").strip()
        parsed = _safe_eval_result(payload)
        image_id = _derive_image_id(vis, model)
        runs.append(
            BaselineRun(
                index=idx,
                model=model,
                image_id=image_id,
                visualization_path=vis,
                result=parsed,
            )
        )
    return runs


def baseline_runs_to_manifest(runs: list[BaselineRun]) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for run in runs:
        entry: dict[str, Any] = {
            "index": int(run.index),
            "model": run.model,
            "image_id": run.image_id,
            "visualization_path": run.visualization_path,
        }
        result = run.result
        if isinstance(result, Detections):
            entry["type"] = "detections"
            entry["count"] = int(result.boxes.shape[0])
            entry["labels"] = np.asarray(result.labels, dtype=np.int64).tolist()
            entry["scores"] = np.asarray(result.scores, dtype=np.float32).tolist()
            entry["boxes"] = np.asarray(result.boxes, dtype=np.float32).tolist()
        elif isinstance(result, OBBDetections):
            entry["type"] = "obb_detections"
            entry["count"] = int(result.centers.shape[0])
            entry["labels"] = np.asarray(result.labels, dtype=np.int64).tolist()
            entry["scores"] = np.asarray(result.scores, dtype=np.float32).tolist()
            entry["centers"] = np.asarray(result.centers, dtype=np.float32).tolist()
            entry["sizes"] = np.asarray(result.sizes, dtype=np.float32).tolist()
            entry["angles"] = np.asarray(result.angles, dtype=np.float32).tolist()
        elif isinstance(result, Keypoints):
            entry["type"] = "keypoints"
            entry["instances"] = int(result.keypoints.shape[0]) if result.keypoints.ndim >= 1 else 0
            entry["keypoints_shape"] = list(result.keypoints.shape)
            entry["keypoints"] = np.asarray(result.keypoints, dtype=np.float32).tolist()
            entry["scores"] = (
                None
                if result.scores is None
                else np.asarray(result.scores, dtype=np.float32).tolist()
            )
        else:  # pragma: no cover - guarded by parser type checks
            entry["type"] = str(type(result))
        manifest.append(entry)
    return manifest


def _as_np(x: Any, *, dtype: Any | None = None) -> np.ndarray:
    arr = np.asarray(x)
    if dtype is not None:
        return arr.astype(dtype, copy=False)
    return arr


def compare_results(
    actual: Detections | OBBDetections | Keypoints,
    expected: Detections | OBBDetections | Keypoints,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> list[str]:
    errors: list[str] = []
    if type(actual) is not type(expected):
        return [f"Result type mismatch: actual={type(actual)} expected={type(expected)}"]

    if isinstance(actual, Detections) and isinstance(expected, Detections):
        if actual.boxes.shape != expected.boxes.shape:
            errors.append(f"Detections box shape mismatch: {actual.boxes.shape} vs {expected.boxes.shape}")
        if actual.labels.shape != expected.labels.shape:
            errors.append(f"Detections label shape mismatch: {actual.labels.shape} vs {expected.labels.shape}")
        if actual.scores.shape != expected.scores.shape:
            errors.append(f"Detections score shape mismatch: {actual.scores.shape} vs {expected.scores.shape}")
        if not np.array_equal(_as_np(actual.labels, dtype=np.int64), _as_np(expected.labels, dtype=np.int64)):
            errors.append("Detections labels mismatch")
        if not np.allclose(_as_np(actual.boxes, dtype=np.float32), _as_np(expected.boxes, dtype=np.float32), atol=atol, rtol=rtol):
            errors.append("Detections boxes mismatch")
        if not np.allclose(_as_np(actual.scores, dtype=np.float32), _as_np(expected.scores, dtype=np.float32), atol=atol, rtol=rtol):
            errors.append("Detections scores mismatch")
        return errors

    if isinstance(actual, OBBDetections) and isinstance(expected, OBBDetections):
        if actual.centers.shape != expected.centers.shape:
            errors.append(f"OBB centers shape mismatch: {actual.centers.shape} vs {expected.centers.shape}")
        if actual.sizes.shape != expected.sizes.shape:
            errors.append(f"OBB sizes shape mismatch: {actual.sizes.shape} vs {expected.sizes.shape}")
        if actual.angles.shape != expected.angles.shape:
            errors.append(f"OBB angles shape mismatch: {actual.angles.shape} vs {expected.angles.shape}")
        if not np.array_equal(_as_np(actual.labels, dtype=np.int64), _as_np(expected.labels, dtype=np.int64)):
            errors.append("OBB labels mismatch")
        if not np.allclose(_as_np(actual.centers, dtype=np.float32), _as_np(expected.centers, dtype=np.float32), atol=atol, rtol=rtol):
            errors.append("OBB centers mismatch")
        if not np.allclose(_as_np(actual.sizes, dtype=np.float32), _as_np(expected.sizes, dtype=np.float32), atol=atol, rtol=rtol):
            errors.append("OBB sizes mismatch")
        if not np.allclose(_as_np(actual.angles, dtype=np.float32), _as_np(expected.angles, dtype=np.float32), atol=atol, rtol=rtol):
            errors.append("OBB angles mismatch")
        if not np.allclose(_as_np(actual.scores, dtype=np.float32), _as_np(expected.scores, dtype=np.float32), atol=atol, rtol=rtol):
            errors.append("OBB scores mismatch")
        return errors

    if isinstance(actual, Keypoints) and isinstance(expected, Keypoints):
        if actual.keypoints.shape != expected.keypoints.shape:
            errors.append(f"Keypoints shape mismatch: {actual.keypoints.shape} vs {expected.keypoints.shape}")
        if not np.allclose(_as_np(actual.keypoints, dtype=np.float32), _as_np(expected.keypoints, dtype=np.float32), atol=atol, rtol=rtol):
            errors.append("Keypoints coordinates mismatch")
        if (actual.scores is None) != (expected.scores is None):
            errors.append("Keypoints score presence mismatch")
        elif actual.scores is not None and expected.scores is not None:
            if _as_np(actual.scores).shape != _as_np(expected.scores).shape:
                errors.append("Keypoints score shape mismatch")
            elif not np.allclose(_as_np(actual.scores, dtype=np.float32), _as_np(expected.scores, dtype=np.float32), atol=atol, rtol=rtol):
                errors.append("Keypoints scores mismatch")
        return errors

    errors.append(f"Unsupported result type: {type(actual)}")
    return errors
