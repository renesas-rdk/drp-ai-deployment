from __future__ import annotations

import math

from ..evaluation_core.schemas import EvaluationError, KeypointObject, MetricOutput


def _bbox_diagonal_from_keypoints(keypoints_abs: list[list[float]]) -> float:
    xs = [p[0] for p in keypoints_abs]
    ys = [p[1] for p in keypoints_abs]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    return math.sqrt(max(width, 0.0) ** 2 + max(height, 0.0) ** 2)


def _point_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _nearest_object_matching(
    gt_objects: list[KeypointObject],
    pred_objects: list[KeypointObject],
) -> list[tuple[int, int]]:
    available_pred = set(range(len(pred_objects)))
    matches: list[tuple[int, int]] = []

    for gt_idx, gt in enumerate(gt_objects):
        best_pred = -1
        best_dist = float("inf")
        for pred_idx in available_pred:
            pred = pred_objects[pred_idx]
            k = min(len(gt.keypoints_abs), len(pred.keypoints_abs))
            if k <= 0:
                continue
            dists = [_point_dist(pred.keypoints_abs[i], gt.keypoints_abs[i]) for i in range(k)]
            mean_dist = _mean(dists)
            if mean_dist < best_dist:
                best_dist = mean_dist
                best_pred = pred_idx

        if best_pred >= 0:
            matches.append((gt_idx, best_pred))
            available_pred.remove(best_pred)

    return matches


def evaluate_keypoints(
    gt_objects: list[KeypointObject],
    pred_objects: list[KeypointObject],
    image_width: int,
    image_height: int,
    pck_thres: float,
) -> MetricOutput:
    """Evaluate keypoint results using EPE/MPJPE, NME, and PCK."""
    warnings: list[str] = []

    if len(gt_objects) > 1 or len(pred_objects) > 1:
        warnings.append(
            "Multiple keypoint objects detected. "
            "Evaluator used nearest-object matching by mean keypoint distance."
        )

    matches = _nearest_object_matching(gt_objects, pred_objects)
    if not matches:
        raise EvaluationError("Cannot match keypoint prediction to GT objects")

    image_diag = math.sqrt(float(image_width**2 + image_height**2))
    if image_diag <= 0:
        image_diag = 1.0

    epe_values: list[float] = []
    nme_values: list[float] = []
    pck_values: list[float] = []

    max_k = 0
    for gt_idx, pred_idx in matches:
        k = min(len(gt_objects[gt_idx].keypoints_abs), len(pred_objects[pred_idx].keypoints_abs))
        max_k = max(max_k, k)

    per_keypoint_sum = [0.0] * max_k
    per_keypoint_count = [0] * max_k

    norm_modes: list[str] = []
    for gt_idx, pred_idx in matches:
        gt = gt_objects[gt_idx]
        pred = pred_objects[pred_idx]
        k = min(len(gt.keypoints_abs), len(pred.keypoints_abs))
        if k <= 0:
            continue

        dists = [_point_dist(pred.keypoints_abs[i], gt.keypoints_abs[i]) for i in range(k)]

        gt_bbox_diag = _bbox_diagonal_from_keypoints(gt.keypoints_abs[:k])
        if gt_bbox_diag > 0:
            denom = gt_bbox_diag
            norm_modes.append("gt_bbox_diagonal")
        else:
            denom = image_diag
            norm_modes.append("image_diagonal")

        ndist = [d / denom for d in dists]

        epe_values.extend(dists)
        nme_values.extend(ndist)
        pck_values.extend([1.0 if d < pck_thres else 0.0 for d in ndist])

        for idx in range(k):
            per_keypoint_sum[idx] += dists[idx]
            per_keypoint_count[idx] += 1

    if not epe_values:
        raise EvaluationError("Cannot match keypoint prediction to GT objects")

    if all(mode == "gt_bbox_diagonal" for mode in norm_modes):
        norm_mode = "gt_bbox_diagonal"
    elif all(mode == "image_diagonal" for mode in norm_modes):
        norm_mode = "image_diagonal"
    else:
        norm_mode = "mixed"

    if norm_mode != "gt_bbox_diagonal":
        warnings.append(
            "NME normalization used image diagonal fallback for at least one sample because GT bbox diagonal was zero."
        )

    per_keypoint_error: list[float | None] = []
    for idx in range(max_k):
        if per_keypoint_count[idx] <= 0:
            per_keypoint_error.append(None)
        else:
            per_keypoint_error.append(per_keypoint_sum[idx] / per_keypoint_count[idx])

    mean_epe = _mean(epe_values)
    mean_nme = _mean(nme_values)
    pck = _mean(pck_values)

    return MetricOutput(
        overall={
            "mean_epe_px": mean_epe,
            "mean_nme": mean_nme,
            "pck": pck,
            "norm_mode": norm_mode,
        },
        per_class={},
        per_keypoint={
            "per_keypoint_error_px": per_keypoint_error,
        },
        sample_metrics={
            "mean_epe_px": mean_epe,
            "mean_nme": mean_nme,
            "pck": pck,
            "norm_mode": norm_mode,
        },
        warnings=warnings,
    )
