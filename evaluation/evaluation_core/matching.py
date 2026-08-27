from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .schemas import EvaluationError


def _basename_without_ext(path_value: str) -> str:
    return Path(path_value).stem


def _prediction_sample_id(prediction: dict[str, Any]) -> str | None:
    raw = prediction.get("sample_id")
    if isinstance(raw, str) and raw:
        return raw
    inference = prediction.get("inference")
    if isinstance(inference, dict):
        nested = inference.get("sample_id")
        if isinstance(nested, str) and nested:
            return nested
    return None


def _prediction_fallback_key(prediction: dict[str, Any]) -> str | None:
    inference = prediction.get("inference")
    if not isinstance(inference, dict):
        return None
    image_path = inference.get("image_path")
    if not isinstance(image_path, str) or not image_path:
        return None
    return _basename_without_ext(image_path)


def _prediction_fallback_keys(prediction: dict[str, Any]) -> list[str]:
    fallback_key = _prediction_fallback_key(prediction)
    if fallback_key is None:
        return []
    return [fallback_key]


def _sample_fallback_keys(sample: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    sample_id = sample.get("sample_id")
    if isinstance(sample_id, str) and sample_id:
        keys.add(sample_id)

    image = sample.get("image")
    if isinstance(image, dict):
        image_path = image.get("path")
        if isinstance(image_path, str) and image_path:
            keys.add(_basename_without_ext(image_path))

    return keys


def _unique_sample_key_index(samples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    duplicates: set[str] = set()

    for sample in samples:
        for key in _sample_fallback_keys(sample):
            if key in index:
                duplicates.add(key)
            else:
                index[key] = sample

    for key in duplicates:
        index.pop(key, None)
    return index


def _prediction_signature(prediction: dict[str, Any]) -> tuple[int, Counter[int]]:
    result = prediction.get("result")
    if not isinstance(result, dict):
        return 0, Counter()

    labels = result.get("labels")
    if isinstance(labels, list):
        ids = [int(v) for v in labels]
        return len(ids), Counter(ids)

    keypoints_xy = result.get("keypoints_xy")
    if isinstance(keypoints_xy, list):
        return len(keypoints_xy), Counter({0: len(keypoints_xy)})

    return 0, Counter()


def _gt_sample_signature(sample: dict[str, Any]) -> tuple[int, Counter[int]]:
    objects = sample.get("objects")
    if not isinstance(objects, list):
        return 0, Counter()
    labels: list[int] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        try:
            labels.append(int(obj.get("class_id", 0)))
        except (TypeError, ValueError):
            continue
    return len(labels), Counter(labels)


def _choose_heuristic_sample(
    prediction: dict[str, Any],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    pred_count, pred_counter = _prediction_signature(prediction)

    best_sample: dict[str, Any] | None = None
    best_score: tuple[int, int, str] | None = None

    for sample in samples:
        sample_id = str(sample.get("sample_id", ""))
        gt_count, gt_counter = _gt_sample_signature(sample)
        all_labels = set(gt_counter.keys()) | set(pred_counter.keys())
        label_delta = sum(abs(gt_counter.get(lbl, 0) - pred_counter.get(lbl, 0)) for lbl in all_labels)
        score = (abs(gt_count - pred_count), label_delta, sample_id)
        if best_score is None or score < best_score:
            best_score = score
            best_sample = sample

    if best_sample is None:
        raise EvaluationError("ground_truth.json contains no samples")
    return best_sample


def match_prediction_to_gt_sample(
    prediction: dict[str, Any],
    gt_samples: list[dict[str, Any]],
    strict: bool,
) -> tuple[dict[str, Any], list[str]]:
    if not gt_samples:
        raise EvaluationError("ground_truth.json contains no samples")

    sample_index = {str(sample.get("sample_id")): sample for sample in gt_samples}
    warnings: list[str] = []

    pred_sample_id = _prediction_sample_id(prediction)
    if pred_sample_id and pred_sample_id in sample_index:
        return sample_index[pred_sample_id], warnings

    fallback_keys = _prediction_fallback_keys(prediction)
    fallback_index = _unique_sample_key_index(gt_samples)
    for fallback_key in fallback_keys:
        if fallback_key in sample_index:
            return sample_index[fallback_key], warnings
        if fallback_key in fallback_index:
            return fallback_index[fallback_key], warnings

    details = (
        "Cannot match prediction image to GT sample. "
        f"sample_id='{pred_sample_id}', fallback_keys='{fallback_keys}'."
    )
    if strict:
        raise EvaluationError(details)

    chosen = _choose_heuristic_sample(prediction, gt_samples)
    chosen_id = str(chosen.get("sample_id", "<unknown>"))
    warnings.append(
        details
        + " Non-strict mode selected sample "
        + f"'{chosen_id}' by closest object/class signature."
    )
    return chosen, warnings
