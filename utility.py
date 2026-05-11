"""Visualization utilities used by demo_app.

Provides a single `draw_result(image, model_name, result, options=None)` API
that understands `Detections`, `Keypoints`, and `OBBDetections` from
`drpai.types` and draws them onto an image using OpenCV.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2

from drpai.types import Detections, Keypoints, OBBDetections


DEFAULT_OPTIONS: Dict[str, Any] = {
    "score_threshold": 0.3,
    "thickness": 2,
    "circle_radius": 3,
    "font_scale": 0.5,
    "font_thickness": 1,
    "line_type": cv2.LINE_AA,
    "label_map": None,
    "class_colors": None,
    "display_scores": False,
    "skeletons": None,
    "is_rgb": False,
    "alpha": 1.0,
    "text_color": (0, 255, 255),  # Yellow (BGR)
    "text_background_color": (0, 0, 0),  # Black (BGR)
    "text_background_alpha": 0.5,
}

MODEL_TASK_MAP = {
    "mediapipe": "keypoint",
    "hrnetv2": "keypoint",
    "yolov8_detect": "detection",
    "yolov8_obb": "obb",
    "yolox": "detection",
}


SKELETONS = {
    "mediapipe_hand": [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
    ],
    "coco_pose": [
        (0, 1), (1, 3), (0, 2), (2, 4), (0, 5), (5, 6),
        (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    ],
}


def _is_normalized(coords: np.ndarray) -> bool:
    if coords.size == 0:
        return False
    return float(coords.max()) <= 1.01


def _to_pixels(coords: np.ndarray, image_shape: Tuple[int, int], is_normalized: Optional[bool] = None) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    if is_normalized is None:
        normalized = _is_normalized(coords)
    else:
        normalized = bool(is_normalized)
    coords = coords.astype(np.float32)
    if normalized:
        coords = coords.copy()
        coords[..., 0] = coords[..., 0] * w
        coords[..., 1] = coords[..., 1] * h
    return coords


def _class_color(label: Optional[int]) -> Tuple[int, int, int]:
    # Default detection color: green
    return (0, 255, 0)


def _draw_label(image: np.ndarray, text: str, topleft: Tuple[int, int], color: Tuple[int, int, int], opts: Dict[str, Any]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = float(opts.get("font_scale", 0.5))
    thickness = int(opts.get("font_thickness", 1))
    line_type = int(opts.get("line_type", cv2.LINE_AA))
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(topleft[0]), int(topleft[1])
    rect_tl = (x, max(0, y - h - 4))
    rect_br = (x + w + 4, y)

    bg_color = tuple(int(c) for c in opts.get("text_background_color", (0, 0, 0)))
    bg_alpha = float(opts.get("text_background_alpha", 0.5))
    bg_alpha = min(max(bg_alpha, 0.0), 1.0)
    if bg_alpha >= 1.0:
        cv2.rectangle(image, rect_tl, rect_br, bg_color, -1)
    elif bg_alpha > 0.0:
        x1, y1 = rect_tl
        x2, y2 = rect_br
        if x2 > x1 and y2 > y1:
            roi = image[y1:y2, x1:x2]
            overlay = np.full_like(roi, bg_color, dtype=np.uint8)
            blended = cv2.addWeighted(overlay, bg_alpha, roi, 1.0 - bg_alpha, 0.0)
            image[y1:y2, x1:x2] = blended

    text_color = tuple(int(c) for c in opts.get("text_color", (0, 255, 255)))
    cv2.putText(image, text, (x + 2, y - 2), font, scale, text_color, thickness, line_type)


def _draw_keypoints(image: np.ndarray, keypoints: np.ndarray, scores: Optional[np.ndarray], skeleton: Optional[List[Tuple[int, int]]], opts: Dict[str, Any]) -> None:
    if keypoints.ndim == 2:
        keypoints = keypoints[None, ...]
    if keypoints.ndim != 3 or keypoints.shape[-1] != 2:
        raise ValueError("keypoints must have shape (K,2) or (N,K,2)")
    N, K, _ = keypoints.shape
    skeleton = list(skeleton or [])
    if not skeleton:
        if K == 21:
            skeleton = SKELETONS.get("mediapipe_hand", [])
        elif K == 17:
            skeleton = SKELETONS.get("coco_pose", [])
    for i in range(N):
        kps = keypoints[i]
        sc = None
        if scores is not None:
            if scores.ndim == 2 and scores.shape[0] == N:
                sc = scores[i]
            elif scores.ndim == 1 and scores.shape[0] == K:
                sc = scores
        pts = _to_pixels(kps, image.shape[:2], opts.get("is_normalized", None))
        for a, b in skeleton:
            if a < K and b < K:
                p1 = tuple(map(int, pts[a]))
                p2 = tuple(map(int, pts[b]))
                cv2.line(image, p1, p2, (0, 200, 0), opts.get("thickness", 2), opts.get("line_type", cv2.LINE_AA))
        for idx in range(K):
            x, y = int(pts[idx, 0]), int(pts[idx, 1])
            cv2.circle(image, (x, y), int(opts.get("circle_radius", 3)), (0, 140, 255), -1)
            if opts.get("display_scores", True) and sc is not None:
                try:
                    score_val = float(sc[idx])
                except Exception:
                    score_val = None
                if score_val is not None:
                    txt = f"{score_val:.2f}"
                    _draw_label(image, txt, (x + 4, y + 12), (0, 140, 255), opts)


def _draw_detections(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, label_map: Optional[Dict[int, str]], opts: Dict[str, Any]) -> None:
    boxes = boxes.astype(np.float32)
    if boxes.ndim == 1 and boxes.size == 4:
        boxes = boxes[None, ...]
    scores = None if scores is None else np.asarray(scores)
    labels = None if labels is None else np.asarray(labels)
    thr = float(opts.get("score_threshold", 0.3))
    N = boxes.shape[0]
    for i in range(N):
        s = float(scores[i]) if scores is not None else 1.0
        if s < thr:
            continue
        x1, y1, x2, y2 = boxes[i].astype(int)
        lbl = int(labels[i]) if labels is not None else None
        color = None
        if opts.get("class_colors") and lbl in opts.get("class_colors"):
            color = opts.get("class_colors")[lbl]
        else:
            color = _class_color(lbl)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, opts.get("thickness", 2))
        name = None
        if label_map and lbl is not None:
            name = label_map.get(lbl, str(lbl))
        txt = name if name is not None else (str(lbl) if lbl is not None else "obj")
        if opts.get("display_scores", True):
            txt = f"{txt}: {s:.2f}"
        _draw_label(image, txt, (x1, y1), color, opts)


def _draw_obb_detections(image: np.ndarray, centers: np.ndarray, sizes: np.ndarray, angles: np.ndarray, scores: np.ndarray, labels: np.ndarray, label_map: Optional[Dict[int, str]], opts: Dict[str, Any]) -> None:
    centers = np.asarray(centers, dtype=np.float32)
    sizes = np.asarray(sizes, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float32)
    thr = float(opts.get("score_threshold", 0.3))
    N = centers.shape[0]
    for i in range(N):
        s = float(scores[i]) if scores is not None else 1.0
        if s < thr:
            continue
        cx, cy = centers[i]
        w, h = sizes[i]
        ang = float(angles[i])
        box = ((float(cx), float(cy)), (float(w), float(h)), ang)
        pts = cv2.boxPoints(box)
        pts = np.int0(pts)
        lbl = int(labels[i]) if labels is not None else None
        color = opts.get("class_colors").get(lbl) if opts.get("class_colors") and lbl in opts.get("class_colors") else _class_color(lbl)
        cv2.polylines(image, [pts], True, color, opts.get("thickness", 2))
        txt = None
        if label_map and lbl is not None:
            txt = label_map.get(lbl, str(lbl))
        txt = txt if txt is not None else (str(lbl) if lbl is not None else "obj")
        if opts.get("display_scores", True):
            txt = f"{txt}: {s:.2f}"
        pt = tuple(map(int, pts[0]))
        _draw_label(image, txt, (pt[0], pt[1] + 12), color, opts)


def draw_result(image: np.ndarray, model_name: str, result: Any, options: Optional[Dict[str, Any]] = None) -> np.ndarray:
    opts = dict(DEFAULT_OPTIONS)
    if options:
        opts.update(options)
    if opts.get("is_rgb", False):
        try:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    if isinstance(result, Keypoints):
        kps = result.keypoints
        scores = getattr(result, "scores", None)
        _draw_keypoints(image, kps, scores, opts.get("skeletons"), opts)
        return image
    if isinstance(result, Detections):
        _draw_detections(image, result.boxes, result.scores, result.labels, opts.get("label_map"), opts)
        return image
    if isinstance(result, OBBDetections):
        _draw_obb_detections(image, result.centers, result.sizes, result.angles, result.scores, result.labels, opts.get("label_map"), opts)
        return image
    task = MODEL_TASK_MAP.get(model_name)
    if task == "keypoint":
        kps = getattr(result, "keypoints", None)
        scores = getattr(result, "scores", None)
        if kps is None:
            raise ValueError("Result for keypoint model must contain `keypoints`")
        _draw_keypoints(image, kps, scores, opts.get("skeletons"), opts)
        return image
    if task == "detection":
        boxes = getattr(result, "boxes", None)
        scores = getattr(result, "scores", None)
        labels = getattr(result, "labels", None)
        if boxes is None:
            raise ValueError("Result for detection model must contain `boxes`")
        _draw_detections(image, boxes, scores, labels, opts.get("label_map"), opts)
        return image
    if task == "obb":
        centers = getattr(result, "centers", None)
        sizes = getattr(result, "sizes", None)
        angles = getattr(result, "angles", None)
        scores = getattr(result, "scores", None)
        labels = getattr(result, "labels", None)
        if centers is None or sizes is None or angles is None:
            raise ValueError("Result for OBB model must contain `centers`, `sizes`, and `angles`")
        _draw_obb_detections(image, centers, sizes, angles, scores, labels, opts.get("label_map"), opts)
        return image
    raise ValueError(f"Unsupported result type or unknown model: {model_name}")
