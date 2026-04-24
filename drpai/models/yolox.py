from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import cv2

from ..drp_model import BaseModel
from ..types import Detections
from ..debug import log_tensor_debug


@dataclass
class YOLOXPreprocessConfig:
    input_size: Optional[Tuple[int, int]] = (640, 640)
    to_rgb: bool = False
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0 / 255.0
    pad_value: float = 114.0


@dataclass
class YOLOXPostprocessConfig:
    score_threshold: float = 0.25
    iou_threshold: float = 0.45
    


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

        self._transform: Optional[dict] = None

    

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
            if self.config.to_rgb and data.ndim >= 3 and data.shape[-1] == 3:
                data = data[..., ::-1]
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
        if self.config.to_rgb and data.ndim >= 3 and data.shape[2] == 3:
            data = data[..., ::-1]
        if self.config.scale is not None:
            data = data * float(self.config.scale)

        if self.config.to_chw:
            if data.ndim == 3:
                data = np.transpose(data, (2, 0, 1))
            else:
                data = data[np.newaxis, ...]

        if self.config.add_batch_dim and data.ndim == 3:
            data = np.expand_dims(data, axis=0)

        self._transform = {
            "scale": float(r),
            "pad_x": float(left),
            "pad_y": float(top),
            "orig_w": float(orig_w),
            "orig_h": float(orig_h),
        }

        return data

    def _map_points_to_original(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._transform is None:
            return x, y
        r = self._transform["scale"]
        left = self._transform["pad_x"]
        top = self._transform["pad_y"]

        x_unpad = x - left
        y_unpad = y - top
        x_orig = x_unpad / r
        y_orig = y_unpad / r

        x_orig = np.clip(x_orig, 0.0, max(0.0, self._transform["orig_w"] - 1.0))
        y_orig = np.clip(y_orig, 0.0, max(0.0, self._transform["orig_h"] - 1.0))
        return x_orig, y_orig

    def postprocess(self, model_output: Any) -> Detections:
        # Dict-style outputs
        if isinstance(model_output, dict):
            # Coerce None or malformed dict fields into safe, typed numpy arrays
            raw_boxes = model_output.get("boxes", None)
            if raw_boxes is None:
                boxes = np.zeros((0, 4), dtype=np.float32)
            else:
                boxes = np.asarray(raw_boxes, dtype=np.float32)
                if boxes.ndim == 1 and boxes.size == 0:
                    boxes = boxes.reshape((0, 4))
                elif boxes.ndim == 1 and boxes.size == 4:
                    boxes = boxes.reshape((1, 4))
                elif boxes.ndim == 2 and boxes.shape[1] != 4:
                    if boxes.size == 0:
                        boxes = np.zeros((0, 4), dtype=np.float32)
                    elif boxes.shape[1] > 4:
                        boxes = boxes[:, :4]
                    else:
                        pad_cols = 4 - boxes.shape[1]
                        boxes = np.pad(boxes, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0).astype(np.float32)

            raw_scores = model_output.get("scores", None)
            n = boxes.shape[0]
            if raw_scores is None:
                scores = np.zeros((n,), dtype=np.float32)
            else:
                scores = np.asarray(raw_scores, dtype=np.float32)
                if scores.ndim == 0:
                    scores = np.full((n,), float(scores), dtype=np.float32)
                elif scores.size != n:
                    if scores.size == 0:
                        scores = np.zeros((n,), dtype=np.float32)
                    elif scores.size > n:
                        scores = scores[:n]
                    else:
                        scores = np.concatenate([scores, np.zeros((n - scores.size,), dtype=np.float32)])

            raw_labels = model_output.get("labels", None)
            if raw_labels is None:
                labels = np.zeros((n,), dtype=np.int64)
            else:
                labels = np.asarray(raw_labels, dtype=np.int64)
                if labels.ndim == 0:
                    labels = np.full((n,), int(labels), dtype=np.int64)
                elif labels.size != n:
                    if labels.size == 0:
                        labels = np.zeros((n,), dtype=np.int64)
                    elif labels.size > n:
                        labels = labels[:n]
                    else:
                        labels = np.concatenate([labels, np.zeros((n - labels.size,), dtype=np.int64)])

            return Detections(boxes=boxes, scores=scores, labels=labels)

        outputs = model_output
        # If outputs is a single ndarray in unified format, try to parse it
        if isinstance(outputs, np.ndarray):
            data = outputs
            # Accept (1, N, box_data) or (N, box_data)
            if data.ndim == 3 and data.shape[0] == 1:
                data = data[0]
            if data.ndim == 2 and data.shape[1] >= 6:
                # Treat as flat rows: cx,cy,w,h,obj_conf,class_probs...
                cx = data[:, 0]
                cy = data[:, 1]
                w = data[:, 2]
                h = data[:, 3]
                obj_conf = data[:, 4]
                class_probs = data[:, 5:]
                if class_probs.size == 0:
                    class_ids = np.zeros((data.shape[0],), dtype=np.int64)
                    class_conf = np.ones((data.shape[0],), dtype=np.float32)
                else:
                    class_ids = np.argmax(class_probs, axis=1).astype(np.int64)
                    class_conf = np.max(class_probs, axis=1).astype(np.float32)
                scores = obj_conf * class_conf
                x1 = cx - w / 2.0
                y1 = cy - h / 2.0
                x2 = x1 + w
                y2 = y1 + h
                boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
                keep_mask = scores >= float(self.post_config.score_threshold)
                boxes = boxes[keep_mask]
                scores = scores[keep_mask]
                labels = class_ids[keep_mask]
                return Detections(boxes=boxes, scores=scores.astype(np.float32), labels=labels.astype(np.int64))

        # Otherwise assume outputs is list/tuple of scale tensors
        if not isinstance(outputs, (list, tuple)):
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        bboxes = []
        confidences = []
        class_ids = []

        target_h, target_w = self.config.input_size

        for tensor in outputs:
            arr = np.asarray(tensor)
            try:
                log_tensor_debug("scale_tensor", arr, model="yolox", task="detection", max_elements=12)
            except Exception:
                pass
            if arr.size == 0:
                continue
            if arr.ndim == 4 and arr.shape[0] == 1:
                channels = arr.shape[1]
                height = arr.shape[2]
                width = arr.shape[3]

                stride = float(target_w) / float(width)

                # view as (C, H, W) and operate in float32 for stability
                view = arr[0]
                if view.dtype != np.float32:
                    view = view.astype(np.float32, copy=False)

                for hh in range(height):
                    for ww in range(width):
                        # Apply sigmoid to objectness logit
                        obj_raw = float(view[4, hh, ww])
                        obj_conf = 1.0 / (1.0 + float(np.exp(-obj_raw)))
                        if obj_conf < float(self.post_config.score_threshold):
                            continue

                        # find best class (apply sigmoid to class logits)
                        if channels > 5:
                            class_logits = view[5:5 + (channels - 5), hh, ww].astype(np.float32)
                            class_probs = 1.0 / (1.0 + np.exp(-class_logits))
                            max_class_id = int(np.argmax(class_probs))
                            max_class_conf = float(class_probs[max_class_id])
                        else:
                            max_class_id = 0
                            max_class_conf = 1.0

                        confidence = obj_conf * max_class_conf
                        if confidence < float(self.post_config.score_threshold):
                            continue

                        cx = (float(view[0, hh, ww]) + float(ww)) * stride
                        cy = (float(view[1, hh, ww]) + float(hh)) * stride
                        wval = float(np.exp(float(view[2, hh, ww]))) * stride
                        hval = float(np.exp(float(view[3, hh, ww]))) * stride

                        if wval < 5.0 or hval < 5.0:
                            continue

                        x = cx - wval / 2.0
                        y = cy - hval / 2.0
                        x2 = x + wval
                        y2 = y + hval

                        bboxes.append([x, y, x2, y2])
                        confidences.append(confidence)
                        class_ids.append(max_class_id)

        if len(bboxes) == 0:
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        boxes_np = np.asarray(bboxes, dtype=np.float32)
        scores_np = np.asarray(confidences, dtype=np.float32)
        labels_np = np.asarray(class_ids, dtype=np.int64)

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

        if not np.any(valid_mask):
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        if not np.all(valid_mask):
            boxes_np = boxes_np[valid_mask]
            scores_np = scores_np[valid_mask]
            labels_np = labels_np[valid_mask]

        # Run per-class NMS on filtered candidates
        keep_indices = _batched_nms(boxes_np, scores_np, labels_np, float(self.post_config.iou_threshold))

        if not keep_indices:
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        kept_boxes = boxes_np[keep_indices]
        kept_scores = scores_np[keep_indices]
        kept_labels = labels_np[keep_indices]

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
                orig_w = float(self._transform.get("orig_w", 0.0))
                orig_h = float(self._transform.get("orig_h", 0.0))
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
