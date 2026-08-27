from __future__ import annotations

from typing import Any

from ..evaluation_core.schemas import DetectionObject, MetricOutput

COCO_IOU_THRESHOLDS = tuple(0.50 + 0.05 * idx for idx in range(10))
COCO_RECALL_POINTS = tuple(idx / 100.0 for idx in range(101))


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


def _precision_envelope_ap(recalls: list[float], precisions: list[float]) -> float:
    if not recalls or not precisions:
        return 0.0

    mrec = recalls[:]
    mpre = precisions[:]

    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])

    ap = 0.0
    for recall_thres in COCO_RECALL_POINTS:
        precision_at_recall = 0.0
        for recall, precision in zip(mrec, mpre):
            if recall >= recall_thres:
                precision_at_recall = precision
                break
        ap += precision_at_recall

    return ap / len(COCO_RECALL_POINTS)


def _class_ap_at_iou(
    gt_objects: list[DetectionObject],
    pred_objects: list[DetectionObject],
    iou_thres: float,
) -> float | None:
    gt_count = len(gt_objects)
    if gt_count <= 0:
        return None

    pred_order = sorted(
        range(len(pred_objects)),
        key=lambda idx: float(pred_objects[idx].score or 0.0),
        reverse=True,
    )

    matched_gt: set[int] = set()
    tp_flags: list[int] = []
    fp_flags: list[int] = []

    for pred_idx in pred_order:
        pred = pred_objects[pred_idx]
        best_gt_idx = -1
        best_iou = 0.0

        for gt_idx, gt in enumerate(gt_objects):
            if gt_idx in matched_gt:
                continue
            iou = bbox_iou_xyxy(gt.bbox_xyxy_abs, pred.bbox_xyxy_abs)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0 and best_iou >= iou_thres:
            matched_gt.add(best_gt_idx)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    cumulative_tp = 0
    cumulative_fp = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for tp, fp in zip(tp_flags, fp_flags):
        cumulative_tp += tp
        cumulative_fp += fp
        recalls.append(cumulative_tp / gt_count)
        precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))

    return _precision_envelope_ap(recalls, precisions)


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
    ap50_values: list[float] = []
    ap50_95_values: list[float] = []

    for class_id in sorted(class_map):
        cls_gt = [idx for idx, obj in enumerate(gt_objects) if obj.class_id == class_id]
        cls_pred = [idx for idx, obj in enumerate(pred_objects) if obj.class_id == class_id]

        cls_tp = sum(1 for idx in cls_gt if idx in matched_gt)
        cls_fp = sum(1 for idx in cls_pred if idx not in matched_pred)
        cls_fn = len(cls_gt) - cls_tp
        cls_precision, cls_recall, cls_f1 = _prf(cls_tp, cls_fp, cls_fn)

        cls_ious = [matched_iou[idx] for idx in cls_pred if idx in matched_iou]
        cls_mean_iou = _mean(cls_ious)

        cls_gt_objects = [obj for obj in gt_objects if obj.class_id == class_id]
        cls_pred_objects = [obj for obj in pred_objects if obj.class_id == class_id]
        cls_ap_50 = _class_ap_at_iou(cls_gt_objects, cls_pred_objects, iou_thres=0.50)
        cls_ap_samples = [
            ap
            for ap in (
                _class_ap_at_iou(cls_gt_objects, cls_pred_objects, iou_thres=iou)
                for iou in COCO_IOU_THRESHOLDS
            )
            if ap is not None
        ]
        cls_ap_50_95 = _mean(cls_ap_samples) if cls_ap_samples else None

        if cls_ap_50 is not None:
            ap50_values.append(cls_ap_50)
        if cls_ap_50_95 is not None:
            ap50_95_values.append(cls_ap_50_95)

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
            "ap_50": cls_ap_50,
            "ap_50_95": cls_ap_50_95,
        }

    map_50 = _mean(ap50_values)
    map_50_95 = _mean(ap50_95_values)

    return MetricOutput(
        overall={
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_iou": mean_iou,
            "map_50": map_50,
            "map_50_95": map_50_95,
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
            "map_50": map_50,
            "map_50_95": map_50_95,
        },
        warnings=[],
    )
