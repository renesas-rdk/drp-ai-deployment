from __future__ import annotations

from typing import Any

from ..evaluation_core.schemas import DetectionObject, MetricOutput


def bbox_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU for two axis-aligned boxes in xyxy format."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))

    denom = area_a + area_b - inter
    if denom <= 0.0:
        return 0.0
    return inter / denom


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_detection(
    gt_objects: list[DetectionObject],
    pred_objects: list[DetectionObject],
    class_map: dict[int, str],
    iou_thres: float,
) -> MetricOutput:
    """Evaluate detection with class-aware greedy IoU matching."""
    pred_order = sorted(
        range(len(pred_objects)),
        key=lambda idx: float(pred_objects[idx].score or 0.0),
        reverse=True,
    )

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matched_iou: dict[int, float] = {}

    for pred_idx in pred_order:
        pred = pred_objects[pred_idx]
        best_gt_idx = -1
        best_iou = 0.0
        for gt_idx, gt in enumerate(gt_objects):
            if gt_idx in matched_gt:
                continue
            if gt.class_id != pred.class_id:
                continue
            iou = bbox_iou_xyxy(gt.bbox_xyxy_abs, pred.bbox_xyxy_abs)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0 and best_iou >= iou_thres:
            matched_gt.add(best_gt_idx)
            matched_pred.add(pred_idx)
            matched_iou[pred_idx] = best_iou

    tp = len(matched_gt)
    fp = len(pred_objects) - tp
    fn = len(gt_objects) - tp
    precision, recall, f1 = _prf(tp, fp, fn)
    mean_iou = _mean(list(matched_iou.values()))

    per_class: dict[str, Any] = {}
    for class_id in sorted(class_map):
        cls_gt = [idx for idx, obj in enumerate(gt_objects) if obj.class_id == class_id]
        cls_pred = [idx for idx, obj in enumerate(pred_objects) if obj.class_id == class_id]

        cls_tp = sum(1 for idx in cls_gt if idx in matched_gt)
        cls_fp = sum(1 for idx in cls_pred if idx not in matched_pred)
        cls_fn = len(cls_gt) - cls_tp
        cls_precision, cls_recall, cls_f1 = _prf(cls_tp, cls_fp, cls_fn)

        cls_ious = [matched_iou[idx] for idx in cls_pred if idx in matched_iou]
        cls_mean_iou = _mean(cls_ious)

        per_class[str(class_id)] = {
            "class_id": class_id,
            "class_name": class_map[class_id],
            "tp": cls_tp,
            "fp": cls_fp,
            "fn": cls_fn,
            "precision": cls_precision,
            "recall": cls_recall,
            "f1": cls_f1,
            "mean_iou": cls_mean_iou,
        }

    return MetricOutput(
        overall={
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_iou": mean_iou,
        },
        per_class=per_class,
        per_keypoint={},
        sample_metrics={
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_iou": mean_iou,
        },
        warnings=[],
    )
