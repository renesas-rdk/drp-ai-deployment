from __future__ import annotations

from typing import Optional

import numpy as np


def sigmoid(values: np.ndarray, *, clip: Optional[float] = None) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32, copy=False)
    v = values.astype(np.float32, copy=False)
    if clip is not None:
        lim = float(clip)
        v = np.clip(v, -lim, lim)
    return 1.0 / (1.0 + np.exp(-v))


def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    v = values.astype(np.float32, copy=False)
    vmax = np.max(v, axis=axis, keepdims=True)
    e = np.exp(v - vmax)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def probability_to_logit_threshold(threshold: float) -> float:
    th = float(threshold)
    if th <= 0.0:
        return -np.finfo(np.float32).max
    if th >= 1.0:
        return np.finfo(np.float32).max
    return float(np.log(th / (1.0 - th)))


def score_threshold_with_mode(
    max_pred: np.ndarray,
    *,
    score_threshold: float,
    mode: int,
    auto_detect_score_domain: bool = True,
    sigmoid_clip: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared thresholding used by YOLOv8/YOLOv8-OBB paths.

    mode:
      0 -> values are probabilities
      1 -> values are logits, threshold in probability domain after sigmoid
      2 -> auto/prob-logit hybrid handling
    """

    max_pred_f = max_pred.astype(np.float32, copy=False)
    threshold = float(score_threshold)

    if int(mode) == 0:
        probabilities = max_pred_f
        keep_idx = np.where(probabilities > threshold)[0]
        return probabilities, keep_idx

    if int(mode) == 1:
        probabilities = sigmoid(max_pred_f, clip=sigmoid_clip)
        keep_idx = np.where(probabilities > threshold)[0]
        return probabilities, keep_idx

    use_prob_domain = False
    if auto_detect_score_domain and max_pred_f.size > 0:
        smin = float(np.min(max_pred_f))
        smax = float(np.max(max_pred_f))
        use_prob_domain = (smin >= 0.0) and (smax <= 1.0)

    if use_prob_domain:
        probabilities = max_pred_f
        keep_idx = np.where(probabilities > threshold)[0]
        return probabilities, keep_idx

    th_logit = probability_to_logit_threshold(threshold)
    keep_idx = np.where(max_pred_f > th_logit)[0]
    probabilities = sigmoid(max_pred_f, clip=sigmoid_clip)
    return probabilities, keep_idx


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if boxes.shape[0] == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        rem_areas = areas[order[1:]]
        union = areas[i] + rem_areas - inter
        iou = np.zeros_like(inter)
        valid = union > 0
        iou[valid] = inter[valid] / union[valid]
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def batched_nms_xyxy(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float) -> list[int]:
    if boxes.size == 0:
        return []

    keep: list[int] = []
    unique_labels = np.unique(labels)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    for lbl in unique_labels:
        inds = np.where(labels == lbl)[0]
        if inds.size == 0:
            continue
        cls_scores = scores[inds]
        order = cls_scores.argsort()[::-1]

        while order.size > 0:
            i = order[0]
            keep_idx = inds[i]
            keep.append(int(keep_idx))

            if order.size == 1:
                break

            xx1 = np.maximum(x1[keep_idx], x1[inds[order[1:]]])
            yy1 = np.maximum(y1[keep_idx], y1[inds[order[1:]]])
            xx2 = np.minimum(x2[keep_idx], x2[inds[order[1:]]])
            yy2 = np.minimum(y2[keep_idx], y2[inds[order[1:]]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            rem_areas = areas[inds[order[1:]]]
            iou = inter / (areas[keep_idx] + rem_areas - inter + 1e-12)

            remaining = np.where(iou <= iou_threshold)[0]
            order = order[remaining + 1]

    return sorted(set(keep), key=lambda i: -float(scores[i]))


def clip_boxes_xyxy(boxes: np.ndarray, *, width: float, height: float) -> np.ndarray:
    out = boxes.astype(np.float32, copy=True)
    out[:, 0] = np.clip(out[:, 0], 0.0, max(0.0, float(width) - 1.0))
    out[:, 1] = np.clip(out[:, 1], 0.0, max(0.0, float(height) - 1.0))
    out[:, 2] = np.clip(out[:, 2], 0.0, max(0.0, float(width) - 1.0))
    out[:, 3] = np.clip(out[:, 3], 0.0, max(0.0, float(height) - 1.0))
    return out


def filter_boxes_min_size(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    min_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if boxes.shape[0] == 0:
        return boxes, scores, labels
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    keep = np.logical_and(widths >= float(min_size), heights >= float(min_size))
    if np.all(keep):
        return boxes, scores, labels
    return boxes[keep], scores[keep], labels[keep]
