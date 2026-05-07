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
    scale: float = 1.0 / 255.0
    pad_value: float = 114.0


@dataclass
class YOLOXPostprocessConfig:
    score_threshold: float = 0.25
    iou_threshold: float = 0.45
    apply_sigmoid_to_objectness: bool = False
    apply_sigmoid_to_classes: bool = False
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

            obj_map = view[4, :, :].reshape(-1)
            if self.post_config.apply_sigmoid_to_objectness:
                obj_map = self._sigmoid(obj_map)
            cls_map = view[5:channels, :, :].reshape(channels - 5, -1)
            if self.post_config.apply_sigmoid_to_classes:
                cls_map = self._sigmoid(cls_map)

            max_class_conf_map = np.max(cls_map, axis=0)
            max_class_id_map = np.argmax(cls_map, axis=0).astype(np.int64)
            conf_map = obj_map * max_class_conf_map
            log_tensor_debug(
                "score_decode",
                np.asarray(
                    [
                        float(channels),
                        float(height),
                        float(width),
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
                    max_class_id = int(max_class_id_map[idx])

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

        log_tensor_debug("decoded_candidate_count", np.asarray([len(bboxes)], dtype=np.float32), model="yolox", task="detection", max_elements=1)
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
        log_tensor_debug("post_nms_kept_count", np.asarray([len(keep_indices)], dtype=np.float32), model="yolox", task="post_nms", max_elements=1)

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
