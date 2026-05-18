from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import cv2

from ..drp_model import BaseModel
from ..types import Detections
from ..debug import log_tensor_debug
from ..utils import TransformParams, map_coordinates_to_original


@dataclass
class YOLOXPreprocessConfig:
    input_size: Optional[Tuple[int, int]] = (640, 640)
    input_color_space: str = "rgb"
    model_color_space: str = "rgb"
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0
    pad_value: float = 114.0


@dataclass
class YOLOXPostprocessConfig:
    score_threshold: float = 0.7
    iou_threshold: float = 0.45
    apply_sigmoid_to_objectness: bool = False
    apply_sigmoid_to_classes: bool = False
    use_objectness: Optional[bool] = None
    pre_nms_topk: Optional[int] = 300
    max_detections: Optional[int] = 30
    # Drop tiny boxes early to suppress noisy detections.
    min_box_size: float = 4.0
    # Reject boxes that are unrealistically large for single-object hand use-cases.
    max_box_area_ratio: Optional[float] = 0.35
    # Remove tiny final boxes in original-image area ratio.
    min_box_area_ratio_original: Optional[float] = 0.004
    # Reject very elongated boxes (max(w/h, h/w)).
    max_aspect_ratio: Optional[float] = 4.0
    # Width/height decode mode:
    # - True: always use exp(tw/th) * stride (classic YOLOX)
    # - False: use tw/th * stride directly
    # - None: auto-select per output scale based on plausibility
    use_exp_for_wh: Optional[bool] = None
    # When objectness is unavailable, class confidence can be dense across adjacent cells.
    # Keep only local 3x3 peaks to reduce duplicate/wrong boxes.
    use_peak_filter_without_objectness: bool = True
    # For single-class, near-single-instance models (e.g. yolox_hand), keep only top score.
    prefer_single_box_for_single_class: bool = True
    # Tighten fitted boxes by shrinking around center. Keep neutral by default.
    box_shrink_ratio: float = 1.0
    # Fuse nearby high-score boxes for single-class outputs before final selection.
    single_box_fuse_iou_threshold: float = 0.2
    single_box_fuse_score_ratio: float = 0.85
    # Extra border-aware trim when box touches image edge
    edge_trim_ratio: float = 0.06
    # Adaptive single-box calibration for hand detectors.
    adaptive_box_calibration: bool = False
    under_coverage_expand_ratio_x: float = 0.03
    under_coverage_expand_ratio_y: float = 0.18
    over_coverage_shrink_ratio_x: float = 0.08
    over_coverage_shrink_ratio_y: float = 0.20
    target_area_ratio_min: float = 0.16
    target_area_ratio_max: float = 0.20
    target_aspect_ratio_min: float = 0.55
    target_aspect_ratio_max: float = 1.45
    # Extra directional adjustments for hand-specific shape issues.
    wrist_expand_ratio_x_left: float = 0.07
    wrist_expand_ratio_y: float = 0.11
    wrist_expand_max_y_ratio: float = 0.82
    strict_output_structure: bool = True


def _batched_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float) -> list[int]:
    """Per-class NMS. Mirrors Utils::non_maximum_suppression_batched behaviour."""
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

    keep = sorted(set(keep), key=lambda i: -float(scores[i]))
    return keep


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = [float(x) for x in a]
    bx1, by1, bx2, by2 = [float(x) for x in b]
    xx1 = max(ax1, bx1)
    yy1 = max(ay1, by1)
    xx2 = min(ax2, bx2)
    yy2 = min(ay2, by2)
    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    den = area_a + area_b - inter
    if den <= 1e-12:
        return 0.0
    return inter / den


class YOLOXModel(BaseModel):
    """Python port of the YOLOX postprocessing.

    Expects model outputs as a list/tuple of numpy arrays shaped `(1, C, H, W)`
    where `C = 5 + num_classes`.
    """

    def __init__(
        self,
        *,
        runtime: Optional[Any] = None,
        config: Optional[YOLOXPreprocessConfig] = None,
        post_config: Optional[YOLOXPostprocessConfig] = None,
        model_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config or YOLOXPreprocessConfig()
        self.post_config = post_config or YOLOXPostprocessConfig()
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)

        self._transform: Optional[TransformParams] = None
        self._apply_model_key_defaults()

    def _apply_model_key_defaults(self) -> None:
        meta = self.model_metadata if isinstance(self.model_metadata, dict) else {}
        key = str(meta.get("model_key", "")).strip().lower()
        if key != "yolox_hand":
            return
        defaults = YOLOXPostprocessConfig()
        overrides = {
            "adaptive_box_calibration": True,
            "box_shrink_ratio": 1.0,
            "target_area_ratio_min": 0.16,
            "target_area_ratio_max": 0.20,
            "target_aspect_ratio_min": 0.55,
            "target_aspect_ratio_max": 1.45,
            "under_coverage_expand_ratio_x": 0.03,
            "under_coverage_expand_ratio_y": 0.18,
            "over_coverage_shrink_ratio_x": 0.08,
            "over_coverage_shrink_ratio_y": 0.20,
            "wrist_expand_ratio_x_left": 0.07,
            "wrist_expand_ratio_y": 0.11,
            "wrist_expand_max_y_ratio": 0.82,
        }
        for name, value in overrides.items():
            if getattr(self.post_config, name) == getattr(defaults, name):
                setattr(self.post_config, name, value)

    def _apply_adaptive_box_calibration(self, final_boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (
            final_boxes.shape[0] != 1
            or self._transform is None
            or not bool(self.post_config.adaptive_box_calibration)
        ):
            return final_boxes, np.zeros((6,), dtype=np.float32)

        orig_w = float(self._transform.original_size[0])
        orig_h = float(self._transform.original_size[1])
        img_area = max(1.0, orig_w * orig_h)
        x1, y1, x2, y2 = [float(v) for v in final_boxes[0]]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        area_ratio = (w * h) / img_area
        aspect = w / max(h, 1.0)
        under = area_ratio < float(self.post_config.target_area_ratio_min)
        over = area_ratio > float(self.post_config.target_area_ratio_max)
        narrow = aspect < float(self.post_config.target_aspect_ratio_min)
        wide = aspect > float(self.post_config.target_aspect_ratio_max)

        if under or narrow:
            ex = w * float(self.post_config.under_coverage_expand_ratio_x)
            ey = h * float(self.post_config.under_coverage_expand_ratio_y)
            # Hands in this dataset are typically extended downward in the frame.
            x1 -= ex
            x2 += ex
            y1 -= ey * 0.25
            y2 += ey * 0.75

        if over or wide:
            sx = w * float(self.post_config.over_coverage_shrink_ratio_x)
            sy = h * float(self.post_config.over_coverage_shrink_ratio_y)
            # Shrink over-large boxes with a balanced trim to keep finger tips.
            x1 += sx * 0.35
            x2 -= sx * 0.65
            y1 += sy * 0.55
            y2 -= sy * 0.45

        # Mild wrist-side expansion only when the bottom is still clearly above image lower region.
        if (not over) and ((y2 / max(orig_h, 1.0)) < float(self.post_config.wrist_expand_max_y_ratio)):
            x1 -= w * float(self.post_config.wrist_expand_ratio_x_left)
            y2 += h * float(self.post_config.wrist_expand_ratio_y)

        x1 = float(np.clip(x1, 0.0, max(0.0, orig_w - 1.0)))
        y1 = float(np.clip(y1, 0.0, max(0.0, orig_h - 1.0)))
        x2 = float(np.clip(x2, 0.0, max(0.0, orig_w - 1.0)))
        y2 = float(np.clip(y2, 0.0, max(0.0, orig_h - 1.0)))
        if (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0:
            final_boxes[0] = np.asarray([x1, y1, x2, y2], dtype=np.float32)

        flags = np.asarray(
            [
                float(area_ratio),
                float(aspect),
                1.0 if under else 0.0,
                1.0 if over else 0.0,
                1.0 if narrow else 0.0,
                1.0 if wide else 0.0,
            ],
            dtype=np.float32,
        )
        return final_boxes, flags

    

    def preprocess(self, input_data: Any) -> np.ndarray:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")

        if self.config.input_size is None:
            raise ValueError("YOLOXPreprocessConfig.input_size must be set")

        target_h, target_w = self.config.input_size

        if cv2 is None:
            # Fallback: validate size only
            self._validate_size(input_data)
            data = input_data.astype(np.float32, copy=False)
            data = self._convert_color_space(
                data,
                input_color_space=self.config.input_color_space,
                model_color_space=self.config.model_color_space,
            )
            if self.config.scale is not None:
                data = data * float(self.config.scale)
            data = self._to_chw_if_needed(data)
            data = self._add_batch_if_needed(data)
            return data

        orig_h, orig_w = input_data.shape[0], input_data.shape[1]

        # Letterbox resize
        r = min(target_w / orig_w, target_h / orig_h)
        new_w = int(round(orig_w * r))
        new_h = int(round(orig_h * r))
        pad_w = target_w - new_w
        pad_h = target_h - new_h
        left = pad_w // 2
        top = pad_h // 2

        resized = cv2.resize(input_data, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        if input_data.ndim == 3:
            result = np.full((target_h, target_w, input_data.shape[2]), self.config.pad_value, dtype=resized.dtype)
            result[top : top + new_h, left : left + new_w, :] = resized
        else:
            result = np.full((target_h, target_w), self.config.pad_value, dtype=resized.dtype)
            result[top : top + new_h, left : left + new_w] = resized

        data = result.astype(np.float32, copy=False)
        data = self._convert_color_space(
            data,
            input_color_space=self.config.input_color_space,
            model_color_space=self.config.model_color_space,
        )
        if self.config.scale is not None:
            data = data * float(self.config.scale)

        if self.config.to_chw:
            if data.ndim == 3:
                data = np.transpose(data, (2, 0, 1))
            else:
                data = data[np.newaxis, ...]

        if self.config.add_batch_dim and data.ndim == 3:
            data = np.expand_dims(data, axis=0)

        self._transform = TransformParams(
            original_size=(float(orig_w), float(orig_h)),
            original_roi=(0.0, 0.0, float(orig_w), float(orig_h)),
            preprocessed_roi_scale=float(r),
            preprocessed_roi_padding=(float(left), float(top), 0.0, 0.0),
            sw_preprocess=True,
            processed=True,
        )

        return data

    def _map_points_to_original(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._transform is None:
            return x, y
        return map_coordinates_to_original(x, y, self._transform)

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values.astype(np.float32, copy=False)
        v = values.astype(np.float32, copy=False)
        return 1.0 / (1.0 + np.exp(-v))

    def postprocess(self, model_output: Any) -> Detections:
        outputs = model_output
        if not isinstance(outputs, (list, tuple)):
            raise ValueError("YOLOX expects list/tuple outputs with multi-scale tensors [1,C,H,W]")

        bboxes = []
        confidences = []
        class_ids = []
        target_h, target_w = self.config.input_size

        for tensor_idx, tensor in enumerate(outputs):
            arr = np.asarray(tensor)
            if arr.ndim != 4 or arr.shape[0] != 1:
                if self.post_config.strict_output_structure:
                    raise ValueError(f"YOLOX output[{tensor_idx}] must have shape [1,C,H,W], got {arr.shape}")
                continue
            channels = int(arr.shape[1])
            height = int(arr.shape[2])
            width = int(arr.shape[3])
            if channels < 6:
                raise ValueError(f"YOLOX output[{tensor_idx}] expected at least 6 channels, got {channels}")

            log_tensor_debug("scale_tensor", arr, model="yolox", task="detection", max_elements=12)
            stride = float(target_w) / float(width)
            view = arr[0].astype(np.float32, copy=False)

            # Auto-select width/height decode mode when not explicitly configured.
            use_exp_for_wh = self.post_config.use_exp_for_wh
            if use_exp_for_wh is None:
                wh_sample = view[2:4, :, :].reshape(-1).astype(np.float32, copy=False)
                if wh_sample.size > 0:
                    q50 = float(np.percentile(wh_sample, 50.0))
                    # Compare linear-vs-exp median widths in input-pixel space.
                    w_lin = q50 * stride
                    w_exp = float(np.exp(np.clip(q50, -20.0, 20.0))) * stride
                    # If exp decode yields implausibly large boxes relative to input, use linear.
                    use_exp_for_wh = not (w_exp > 0.6 * float(target_w) and w_lin < 0.35 * float(target_w))
                else:
                    use_exp_for_wh = True

            obj_map = view[4, :, :].reshape(-1)
            if self.post_config.apply_sigmoid_to_objectness:
                obj_map = self._sigmoid(obj_map)
            cls_map = view[5:channels, :, :].reshape(channels - 5, -1)
            if self.post_config.apply_sigmoid_to_classes:
                cls_map = self._sigmoid(cls_map)

            max_class_conf_map = np.max(cls_map, axis=0)
            max_class_id_map = np.argmax(cls_map, axis=0).astype(np.int64)
            use_objectness = self.post_config.use_objectness
            if use_objectness is None:
                # Auto mode: if objectness is effectively all zeros, treat class score as confidence.
                obj_max = float(np.max(obj_map)) if obj_map.size else 0.0
                obj_mean = float(np.mean(obj_map)) if obj_map.size else 0.0
                use_objectness = not (obj_max <= 1e-6 and obj_mean <= 1e-6)

            conf_map = obj_map * max_class_conf_map if use_objectness else max_class_conf_map

            peak_mask: Optional[np.ndarray] = None
            if (not use_objectness) and self.post_config.use_peak_filter_without_objectness:
                conf2d = conf_map.reshape(height, width)
                p = np.pad(conf2d, ((1, 1), (1, 1)), mode="edge")
                nmax = np.maximum.reduce(
                    [
                        p[0:height, 0:width],
                        p[0:height, 1:width + 1],
                        p[0:height, 2:width + 2],
                        p[1:height + 1, 0:width],
                        p[1:height + 1, 1:width + 1],
                        p[1:height + 1, 2:width + 2],
                        p[2:height + 2, 0:width],
                        p[2:height + 2, 1:width + 1],
                        p[2:height + 2, 2:width + 2],
                    ]
                )
                peak_mask = conf2d >= nmax
            log_tensor_debug(
                "score_decode",
                np.asarray(
                    [
                        float(channels),
                        float(height),
                        float(width),
                        1.0 if use_objectness else 0.0,
                        1.0 if use_exp_for_wh else 0.0,
                        float(np.max(obj_map)),
                        float(np.mean(obj_map)),
                        float(np.max(max_class_conf_map)),
                        float(np.mean(max_class_conf_map)),
                    ],
                    dtype=np.float32,
                ),
                model="yolox",
                task="detection",
            )

            for hh in range(height):
                for ww in range(width):
                    idx = hh * width + ww
                    confidence = float(conf_map[idx])
                    if confidence < float(self.post_config.score_threshold):
                        continue
                    if peak_mask is not None and (not bool(peak_mask[hh, ww])):
                        continue
                    max_class_id = int(max_class_id_map[idx])

                    cx = (float(view[0, hh, ww]) + float(ww)) * stride
                    cy = (float(view[1, hh, ww]) + float(hh)) * stride
                    if use_exp_for_wh:
                        wval = float(np.exp(np.clip(float(view[2, hh, ww]), -20.0, 20.0))) * stride
                        hval = float(np.exp(np.clip(float(view[3, hh, ww]), -20.0, 20.0))) * stride
                    else:
                        wval = float(view[2, hh, ww]) * stride
                        hval = float(view[3, hh, ww]) * stride
                    if wval < float(self.post_config.min_box_size) or hval < float(self.post_config.min_box_size):
                        continue

                    x = cx - wval / 2.0
                    y = cy - hval / 2.0
                    x2 = x + wval
                    y2 = y + hval

                    bboxes.append([x, y, x2, y2])
                    confidences.append(confidence)
                    class_ids.append(max_class_id)

        log_tensor_debug("decoded_candidate_count", np.asarray([len(bboxes)], dtype=np.float32), model="yolox", task="detection", max_elements=1)
        if len(bboxes) == 0:
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        boxes_np = np.asarray(bboxes, dtype=np.float32)
        scores_np = np.asarray(confidences, dtype=np.float32)
        labels_np = np.asarray(class_ids, dtype=np.int64)

        # Keep strongest candidates per class before NMS for speed and stability.
        if self.post_config.pre_nms_topk is not None and boxes_np.shape[0] > int(self.post_config.pre_nms_topk):
            topk = int(self.post_config.pre_nms_topk)
            kept: list[int] = []
            for lbl in np.unique(labels_np):
                idx = np.where(labels_np == lbl)[0]
                if idx.size == 0:
                    continue
                order = np.argsort(scores_np[idx])[::-1]
                kept.extend(idx[order[:topk]].tolist())
            if kept:
                sel = np.asarray(sorted(set(kept)), dtype=np.int64)
                boxes_np = boxes_np[sel]
                scores_np = scores_np[sel]
                labels_np = labels_np[sel]

        # Debug: show raw candidate boxes and scores
        try:
            log_tensor_debug("boxes_pre_nms", boxes_np, model="yolox", task="pre_nms", max_elements=12)
            log_tensor_debug("scores_pre_nms", scores_np, model="yolox", task="pre_nms", max_elements=12)
        except Exception:
            pass

        # Sanity filters: remove non-finite and degenerate boxes before NMS
        if boxes_np.size == 0:
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        finite_mask = np.isfinite(boxes_np).all(axis=1) & np.isfinite(scores_np)
        widths = boxes_np[:, 2] - boxes_np[:, 0]
        heights = boxes_np[:, 3] - boxes_np[:, 1]
        min_wh = 2.0
        valid_wh = (widths >= min_wh) & (heights >= min_wh)
        valid_mask = finite_mask & valid_wh

        if self.post_config.max_aspect_ratio is not None and boxes_np.shape[0] > 0:
            ar_max = float(self.post_config.max_aspect_ratio)
            aspect = np.maximum(widths / (heights + 1e-12), heights / (widths + 1e-12))
            valid_mask &= aspect <= ar_max

        if self.post_config.max_box_area_ratio is not None and boxes_np.shape[0] > 0:
            max_ratio = float(self.post_config.max_box_area_ratio)
            max_area = float(target_w * target_h) * max_ratio
            area = widths * heights
            valid_mask &= area <= max_area

        if not np.any(valid_mask):
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        if not np.all(valid_mask):
            boxes_np = boxes_np[valid_mask]
            scores_np = scores_np[valid_mask]
            labels_np = labels_np[valid_mask]

        # Run per-class NMS on filtered candidates
        keep_indices = _batched_nms(boxes_np, scores_np, labels_np, float(self.post_config.iou_threshold))
        log_tensor_debug("post_nms_kept_count", np.asarray([len(keep_indices)], dtype=np.float32), model="yolox", task="post_nms", max_elements=1)

        if not keep_indices:
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        kept_boxes = boxes_np[keep_indices]
        kept_scores = scores_np[keep_indices]
        kept_labels = labels_np[keep_indices]

        if self.post_config.prefer_single_box_for_single_class and np.unique(kept_labels).size == 1 and kept_scores.size >= 1:
            best = int(np.argmax(kept_scores))
            top_score = float(kept_scores[best])
            score_gate = top_score * float(self.post_config.single_box_fuse_score_ratio)
            iou_gate = float(self.post_config.single_box_fuse_iou_threshold)
            base_box = kept_boxes[best]
            fuse_inds: list[int] = []
            for i in range(kept_scores.size):
                if float(kept_scores[i]) < score_gate:
                    continue
                if _iou_xyxy(base_box, kept_boxes[i]) < iou_gate:
                    continue
                fuse_inds.append(i)
            if not fuse_inds:
                fuse_inds = [best]

            fb = kept_boxes[np.asarray(fuse_inds, dtype=np.int64)]
            fs = kept_scores[np.asarray(fuse_inds, dtype=np.int64)]
            w = fs / (np.sum(fs) + 1e-12)
            fused = np.sum(fb * w[:, None], axis=0, dtype=np.float32)

            kept_boxes = fused.reshape(1, 4).astype(np.float32)
            kept_scores = np.asarray([top_score], dtype=np.float32)
            kept_labels = np.asarray([kept_labels[best]], dtype=np.int64)

        if self.post_config.max_detections is not None and kept_scores.size > int(self.post_config.max_detections):
            order = np.argsort(kept_scores)[::-1][: int(self.post_config.max_detections)]
            kept_boxes = kept_boxes[order]
            kept_scores = kept_scores[order]
            kept_labels = kept_labels[order]

        # Debug: show kept candidates before mapping
        try:
            log_tensor_debug("kept_boxes_pre_map", kept_boxes, model="yolox", task="post_nms", max_elements=12)
            log_tensor_debug("kept_scores_pre_map", kept_scores, model="yolox", task="post_nms", max_elements=12)
            log_tensor_debug("kept_labels_pre_map", kept_labels, model="yolox", task="post_nms", max_elements=12)
        except Exception:
            pass

        # Map kept boxes back to original image coordinates if letterbox used
        if self._transform is not None and kept_boxes.size > 0:
            x1 = kept_boxes[:, 0]
            y1 = kept_boxes[:, 1]
            x2 = kept_boxes[:, 2]
            y2 = kept_boxes[:, 3]
            x1o, y1o = self._map_points_to_original(x1, y1)
            x2o, y2o = self._map_points_to_original(x2, y2)
            final_boxes = np.stack([x1o, y1o, x2o, y2o], axis=1).astype(np.float32)

            # Clip to original image bounds and remove degenerate boxes
            try:
                orig_w = float(self._transform.original_size[0])
                orig_h = float(self._transform.original_size[1])
                final_boxes[:, 0] = np.clip(final_boxes[:, 0], 0.0, max(0.0, orig_w - 1.0))
                final_boxes[:, 1] = np.clip(final_boxes[:, 1], 0.0, max(0.0, orig_h - 1.0))
                final_boxes[:, 2] = np.clip(final_boxes[:, 2], 0.0, max(0.0, orig_w - 1.0))
                final_boxes[:, 3] = np.clip(final_boxes[:, 3], 0.0, max(0.0, orig_h - 1.0))

                widths_o = final_boxes[:, 2] - final_boxes[:, 0]
                heights_o = final_boxes[:, 3] - final_boxes[:, 1]
                valid_o = (widths_o >= 1.0) & (heights_o >= 1.0)
                if not np.any(valid_o):
                    return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))
                if not np.all(valid_o):
                    final_boxes = final_boxes[valid_o]
                    kept_scores = kept_scores[valid_o]
                    kept_labels = kept_labels[valid_o]
            except Exception:
                pass
        else:
            final_boxes = kept_boxes.astype(np.float32)

        # Optional global shrink for tighter fit.
        shrink = float(self.post_config.box_shrink_ratio)
        if final_boxes.size > 0 and 0.0 < shrink < 1.0:
            cx = (final_boxes[:, 0] + final_boxes[:, 2]) * 0.5
            cy = (final_boxes[:, 1] + final_boxes[:, 3]) * 0.5
            hw = (final_boxes[:, 2] - final_boxes[:, 0]) * 0.5 * shrink
            hh = (final_boxes[:, 3] - final_boxes[:, 1]) * 0.5 * shrink
            final_boxes[:, 0] = cx - hw
            final_boxes[:, 1] = cy - hh
            final_boxes[:, 2] = cx + hw
            final_boxes[:, 3] = cy + hh

        # If a single box touches image borders, trim slightly to avoid over-coverage.
        if final_boxes.shape[0] == 1 and self._transform is not None and float(self.post_config.edge_trim_ratio) > 0.0:
            orig_w = float(self._transform.original_size[0])
            orig_h = float(self._transform.original_size[1])
            x1, y1, x2, y2 = [float(v) for v in final_boxes[0]]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            t = float(self.post_config.edge_trim_ratio)
            if y1 <= 1.0:
                y1 += bh * t
                y2 -= bh * t
            if y2 >= (orig_h - 2.0):
                y1 += bh * t
                y2 -= bh * t
            if x2 >= (orig_w - 2.0):
                x2 -= bw * t
            final_boxes[0] = np.asarray([x1, y1, x2, y2], dtype=np.float32)

        if final_boxes.size > 0:
            pre_calibration = final_boxes.copy()
            final_boxes, calibration_flags = self._apply_adaptive_box_calibration(final_boxes)
            try:
                log_tensor_debug("pre_calibration_boxes", pre_calibration, model="yolox", task="calibration", max_elements=12)
                log_tensor_debug("post_calibration_boxes", final_boxes, model="yolox", task="calibration", max_elements=12)
                log_tensor_debug("calibration_flags", calibration_flags, model="yolox", task="calibration", max_elements=12)
            except Exception:
                pass

        if final_boxes.size > 0 and self._transform is not None and self.post_config.min_box_area_ratio_original is not None:
            orig_w = float(self._transform.original_size[0])
            orig_h = float(self._transform.original_size[1])
            min_area = max(1.0, orig_w * orig_h * float(self.post_config.min_box_area_ratio_original))
            fw = final_boxes[:, 2] - final_boxes[:, 0]
            fh = final_boxes[:, 3] - final_boxes[:, 1]
            keep_area = (fw * fh) >= min_area
            if np.any(keep_area):
                final_boxes = final_boxes[keep_area]
                kept_scores = kept_scores[keep_area]
                kept_labels = kept_labels[keep_area]

        try:
            log_tensor_debug("final_boxes", final_boxes, model="yolox", task="final", max_elements=12)
            log_tensor_debug("final_scores", kept_scores, model="yolox", task="final", max_elements=12)
            log_tensor_debug("final_labels", kept_labels, model="yolox", task="final", max_elements=12)
        except Exception:
            pass

        return Detections(boxes=final_boxes, scores=kept_scores.astype(np.float32), labels=kept_labels.astype(np.int64))

    # Reuse helper patterns from other models
    def _to_chw_if_needed(self, data: np.ndarray) -> np.ndarray:
        if data.ndim == 3:
            if data.shape[-1] == 3:
                return np.transpose(data, (2, 0, 1))
            if data.shape[0] == 3:
                return data
        elif data.ndim == 4:
            if data.shape[-1] == 3:
                return np.transpose(data, (0, 3, 1, 2))
            if data.shape[1] == 3:
                return data
        raise ValueError("Unable to convert input to CHW layout; unexpected shape")

    def _add_batch_if_needed(self, data: np.ndarray) -> np.ndarray:
        if data.ndim == 3:
            return np.expand_dims(data, axis=0)
        return data

    def _validate_size(self, data: np.ndarray) -> None:
        if self.config.input_size is None:
            return
        target_h, target_w = self.config.input_size
        if data.ndim >= 2:
            height, width = data.shape[0], data.shape[1]
            if (height, width) != (target_h, target_w):
                raise ValueError(f"Expected input size {(target_h, target_w)}, got {(height, width)}")
