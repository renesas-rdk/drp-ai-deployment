from __future__ import annotations

import math
from typing import Any

from ..evaluation_core.schemas import MetricOutput, OBBObject

COCO_IOU_THRESHOLDS = tuple(0.50 + 0.05 * idx for idx in range(10))
COCO_RECALL_POINTS = tuple(idx / 100.0 for idx in range(101))


def rotated_box_to_polygon(center_xy: list[float], size_wh: list[float], angle_deg: float) -> list[list[float]]:
    """Convert rotated box (cx, cy, w, h, angle_deg) to 4-corner polygon."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    w, h = float(size_wh[0]), float(size_wh[1])
    dx, dy = w / 2.0, h / 2.0

    corners = [
        [-dx, -dy],
        [dx, -dy],
        [dx, dy],
        [-dx, dy],
    ]
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    rotated: list[list[float]] = []
    for x, y in corners:
        rx = x * cos_t - y * sin_t + cx
        ry = x * sin_t + y * cos_t + cy
        rotated.append([rx, ry])
    return rotated


def _polygon_area(poly: list[list[float]]) -> float:
    if len(poly) < 3:
        return 0.0
    total = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        total += x1 * y2 - y1 * x2
    return abs(total) * 0.5


def _signed_area(poly: list[list[float]]) -> float:
    total = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        total += x1 * y2 - y1 * x2
    return total * 0.5


def _ensure_ccw(poly: list[list[float]]) -> list[list[float]]:
    if _signed_area(poly) < 0:
        return list(reversed(poly))
    return [p[:] for p in poly]


def _inside(point: list[float], edge_start: list[float], edge_end: list[float]) -> bool:
    cross = (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1]) - (
        edge_end[1] - edge_start[1]
    ) * (point[0] - edge_start[0])
    return cross >= -1e-9


def _line_intersection(
    p1: list[float],
    p2: list[float],
    p3: list[float],
    p4: list[float],
) -> list[float]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return p2[:]

    a = x1 * y2 - y1 * x2
    b = x3 * y4 - y3 * x4
    px = (a * (x3 - x4) - (x1 - x2) * b) / den
    py = (a * (y3 - y4) - (y1 - y2) * b) / den
    return [px, py]


def _convex_intersection(subject: list[list[float]], clip: list[list[float]]) -> list[list[float]]:
    output = _ensure_ccw(subject)
    clip = _ensure_ccw(clip)

    for i in range(len(clip)):
        edge_start = clip[i]
        edge_end = clip[(i + 1) % len(clip)]
        input_list = output
        if not input_list:
            break

        out_points: list[list[float]] = []
        s = input_list[-1]
        for e in input_list:
            e_inside = _inside(e, edge_start, edge_end)
            s_inside = _inside(s, edge_start, edge_end)

            if e_inside:
                if not s_inside:
                    out_points.append(_line_intersection(s, e, edge_start, edge_end))
                out_points.append(e[:])
            elif s_inside:
                out_points.append(_line_intersection(s, e, edge_start, edge_end))
            s = e

        output = out_points

    return output


def polygon_iou(poly_a: list[list[float]], poly_b: list[list[float]]) -> float:
    """Compute IoU for two convex polygons."""
    area_a = _polygon_area(poly_a)
    area_b = _polygon_area(poly_b)
    if area_a <= 0 or area_b <= 0:
        return 0.0

    inter_poly = _convex_intersection(poly_a, poly_b)
    inter = _polygon_area(inter_poly) if len(inter_poly) >= 3 else 0.0
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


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
    gt_objects: list[OBBObject],
    pred_objects: list[OBBObject],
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
            iou = polygon_iou(gt.polygon_abs, pred.polygon_abs)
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


def evaluate_obb(
    gt_objects: list[OBBObject],
    pred_objects: list[OBBObject],
    class_map: dict[int, str],
    iou_thres: float,
) -> MetricOutput:
    """Evaluate OBB detection with class-aware greedy polygon IoU matching."""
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
            iou = polygon_iou(gt.polygon_abs, pred.polygon_abs)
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
    mean_obb_iou = _mean(list(matched_iou.values()))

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
            "mean_obb_iou": cls_mean_iou,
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
            "mean_obb_iou": mean_obb_iou,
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
            "mean_obb_iou": mean_obb_iou,
            "map_50": map_50,
            "map_50_95": map_50_95,
        },
        warnings=[],
    )
