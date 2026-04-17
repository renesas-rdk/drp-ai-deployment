from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import cv2

from ..drp_model import BaseModel
from ..types import Detections


@dataclass
class YOLOv8PreprocessConfig:
    input_size: Optional[Tuple[int, int]] = (640, 640)
    to_rgb: bool = False
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0 / 255.0
    pad_value: float = 114.0


@dataclass
class YOLOv8PostprocessConfig:
    score_threshold: float = 0.25
    nms_iou_threshold: float = 0.45


REG_MAX = 16


class YOLOv8Model(BaseModel):
    """YOLOv8 Detect model (DFL) - postprocessing.

    This implementation expects the runtime to return a list/tuple of numpy arrays
    where outputs alternate: prediction, dfl, prediction, dfl, prediction, dfl.
    A forgiving fallback handles simple array/dict outputs.
    """

    def __init__(
        self,
        *,
        runtime: Optional[Any] = None,
        config: Optional[YOLOv8PreprocessConfig] = None,
        post_config: Optional[YOLOv8PostprocessConfig] = None,
        model_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config or YOLOv8PreprocessConfig()
        self.post_config = post_config or YOLOv8PostprocessConfig()
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)

        # Transform parameters created during preprocess -> used to map coords back to original
        self._transform: Optional[dict] = None

        # Image size used by the DFL math; default to preprocess input_size if present
        self.image_size = int(self.config.input_size[0]) if self.config.input_size is not None else 0

        # DFL sigmoid mode: 0=InDfl,1=AfterArgmax,2=AfterThreshold
        self.dfl_sigmoid_mode = 2

    def preprocess(self, input_data: Any) -> np.ndarray:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")

        if self.config.input_size is None:
            raise ValueError("YOLOv8PreprocessConfig.input_size must be set")

        if cv2 is None:
            raise RuntimeError("cv2 is required for preprocessing")

        target_h, target_w = self.config.input_size
        orig_h, orig_w = input_data.shape[0], input_data.shape[1]

        # Letterbox-style resize (preserve aspect, pad with pad_value)
        r = min(target_w / orig_w, target_h / orig_h)
        new_w = int(round(orig_w * r))
        new_h = int(round(orig_h * r))
        pad_w = target_w - new_w
        pad_h = target_h - new_h
        left = pad_w // 2
        top = pad_h // 2

        resized = cv2.resize(input_data, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Create padded image and insert resized content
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

        # Convert to CHW and add batch dim if requested
        if self.config.to_chw:
            if data.ndim == 3:
                data = np.transpose(data, (2, 0, 1))
            else:
                data = data[np.newaxis, ...]

        if self.config.add_batch_dim and data.ndim == 3:
            data = np.expand_dims(data, axis=0)

        # Save transform params for postprocess mapping
        self._transform = {
            "scale": float(r),
            "pad_x": float(left),
            "pad_y": float(top),
            "orig_w": float(orig_w),
            "orig_h": float(orig_h),
        }

        return data

    def _dfl_mode(self) -> int:
        return int(self.dfl_sigmoid_mode)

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

    @staticmethod
    def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
        # boxes: (N,4) in xyxy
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

    def _postprocess_dfl_predictions(self, prediction_tensors: list[Any], dfl_tensors: list[Any]) -> tuple[np.ndarray, np.ndarray]:
        # prediction_tensors: list of arrays shaped [1, num_classes, H, W]
        # dfl_tensors: list of arrays shaped [1, C, H, W]
        # returns: dfl_all_out (4, num_grid_points), sigmoid_all_out (num_classes, num_grid_points)

        if len(prediction_tensors) != len(dfl_tensors):
            raise ValueError("Prediction and DFL tensors count mismatch")

        num_classes = int(np.asarray(prediction_tensors[0]).shape[1])

        dfl_scales = []
        sigmoid_scales = []

        for pred_t, dfl_t in zip(prediction_tensors, dfl_tensors):
            pred = np.asarray(pred_t)
            dfl = np.asarray(dfl_t)

            if pred.ndim == 4 and pred.shape[0] == 1:
                pred = pred[0]
            if dfl.ndim == 4 and dfl.shape[0] == 1:
                dfl = dfl[0]

            c, h, w = pred.shape

            # Sigmoid processing
            if self._dfl_mode() != 0:
                sigmoid_out = pred.reshape(c, h * w)
            else:
                sigmoid_out = 1.0 / (1.0 + np.exp(-pred.reshape(c, h * w)))

            # DFL processing
            C = dfl.shape[0]
            coords = int(C // REG_MAX)

            # Transpose CHW -> HWC
            dfl_hwc = np.transpose(dfl, (1, 2, 0))  # (H, W, C)

            # Reshape to (H, W, coords, REG_MAX)
            dfl_groups = dfl_hwc.reshape(h, w, coords, REG_MAX)

            # Softmax along REG_MAX dimension
            e = np.exp(dfl_groups - np.max(dfl_groups, axis=-1, keepdims=True))
            soft = e / (np.sum(e, axis=-1, keepdims=True) + 1e-12)

            # stage_conv: dot with weights [0..REG_MAX-1]
            weights = np.arange(REG_MAX, dtype=np.float32)
            # resulting staged shape: (H, W, coords)
            staged = np.tensordot(soft, weights, axes=([3], [0]))

            # Extract coordinate channels
            s0 = staged[:, :, 0]
            s1 = staged[:, :, 1]
            s2 = staged[:, :, 2]
            s3 = staged[:, :, 3]

            # Prepare coordinate grids
            xs = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
            ys = (np.arange(h, dtype=np.float32) + 0.5)[:, None]

            sub0 = xs - s0
            sub1 = ys - s1
            add0 = s2 + xs
            add1 = s3 + ys

            add_out_0 = sub0 + add0
            add_out_1 = sub1 + add1
            sub_out_0 = add0 - sub0
            sub_out_1 = add1 - sub1

            mul_val = float(self.image_size) / float(h) if h > 0 else 1.0

            add_out_0 = add_out_0 * (mul_val / 2.0)
            add_out_1 = add_out_1 * (mul_val / 2.0)
            sub_out_0 = sub_out_0 * mul_val
            sub_out_1 = sub_out_1 * mul_val

            ch0 = add_out_0.reshape(-1)
            ch1 = add_out_1.reshape(-1)
            ch2 = sub_out_0.reshape(-1)
            ch3 = sub_out_1.reshape(-1)

            final_out = np.vstack([ch0, ch1, ch2, ch3])

            dfl_scales.append(final_out)
            sigmoid_scales.append(sigmoid_out)

        dfl_all_out = np.concatenate(dfl_scales, axis=1)
        sigmoid_all_out = np.concatenate(sigmoid_scales, axis=1)

        return dfl_all_out.astype(np.float32), sigmoid_all_out.astype(np.float32)

    def _fallback_postprocess(self, model_output: Any) -> Detections:
        # Keep the simple, forgiving behaviour from the original implementation
        if isinstance(model_output, dict):
            boxes = np.asarray(model_output.get("boxes", np.zeros((0, 4), dtype=np.float32)))
            scores = np.asarray(model_output.get("scores", np.zeros((boxes.shape[0],), dtype=np.float32)))
            labels = np.asarray(model_output.get("labels", np.zeros((boxes.shape[0],), dtype=np.int64)))
            return Detections(boxes=boxes, scores=scores, labels=labels)

        data = np.asarray(model_output)
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]
        if data.ndim != 2 or data.shape[1] < 6:
            return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        boxes = data[:, 0:4].astype(np.float32, copy=False)
        scores = data[:, 4].astype(np.float32, copy=False)
        labels = data[:, 5].astype(np.int64, copy=False)
        # Convert from center-format (x,y,w,h) to xyxy and return
        cx = boxes[:, 0]
        cy = boxes[:, 1]
        w = boxes[:, 2]
        h = boxes[:, 3]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = x1 + w
        y2 = y1 + h
        out_boxes = np.stack([x1, y1, x2, y2], axis=1)
        return Detections(boxes=out_boxes, scores=scores, labels=labels)

    def postprocess(self, model_output: Any) -> Detections:
        # Expect alternating prediction/DFL tensors; fall back to forgiving handler
        if not isinstance(model_output, (list, tuple)):
            return self._fallback_postprocess(model_output)

        prediction_tensors = []
        dfl_tensors = []
        for i, t in enumerate(model_output):
            if i % 2 == 0:
                prediction_tensors.append(np.asarray(t))
            else:
                dfl_tensors.append(np.asarray(t))

        if len(prediction_tensors) == 0 or len(dfl_tensors) == 0:
            return self._fallback_postprocess(model_output)

        dfl_all_out, sigmoid_all_out = self._postprocess_dfl_predictions(prediction_tensors, dfl_tensors)

        preds = np.vstack([dfl_all_out, sigmoid_all_out]).T
        num_grid_points = preds.shape[0]
        num_classes = int(sigmoid_all_out.shape[0])

        class_scores = preds[:, 4 : 4 + num_classes]

        if self._dfl_mode() == 0:
            class_probs = class_scores
            pred_class = np.argmax(class_probs, axis=1)
            max_pred = class_probs[np.arange(num_grid_points), pred_class]
            probabilities = max_pred
            mask = probabilities > self.post_config.score_threshold
        elif self._dfl_mode() == 1:
            pred_class = np.argmax(class_scores, axis=1)
            max_pred = class_scores[np.arange(num_grid_points), pred_class]
            probabilities = 1.0 / (1.0 + np.exp(-max_pred))
            mask = probabilities > self.post_config.score_threshold
        else:
            pred_class = np.argmax(class_scores, axis=1)
            max_pred = class_scores[np.arange(num_grid_points), pred_class]
            th = self.post_config.score_threshold
            if th <= 0:
                th_logit = -np.finfo(np.float32).max
            elif th >= 1:
                th_logit = np.finfo(np.float32).max
            else:
                th_logit = np.log(th / (1.0 - th))
            mask = max_pred > th_logit
            probabilities = 1.0 / (1.0 + np.exp(-max_pred))

        keep_idx = np.where(mask)[0]

        centers_x = preds[keep_idx, 0]
        centers_y = preds[keep_idx, 1]
        widths = preds[keep_idx, 2]
        heights = preds[keep_idx, 3]

        cx_orig, cy_orig = self._map_points_to_original(centers_x, centers_y)
        r = self._transform["scale"] if self._transform is not None else 1.0
        widths_orig = widths / r
        heights_orig = heights / r

        x1 = cx_orig - widths_orig / 2.0
        y1 = cy_orig - heights_orig / 2.0
        x2 = x1 + widths_orig
        y2 = y1 + heights_orig

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        pred_class_sub = pred_class[keep_idx].astype(np.int64)
        scores_sub = probabilities[keep_idx].astype(np.float32)

        # Class-wise NMS
        final_keep: list[int] = []
        for cls in np.unique(pred_class_sub):
            cls_mask = pred_class_sub == cls
            idxs = np.nonzero(cls_mask)[0]
            if idxs.size == 0:
                continue
            boxes_cls = boxes_xyxy[idxs]
            scores_cls = scores_sub[idxs]
            keep_local = self._nms_xyxy(boxes_cls, scores_cls, self.post_config.nms_iou_threshold)
            for k in keep_local:
                final_keep.append(int(idxs[int(k)]))

        final_keep = np.array(final_keep, dtype=np.int64)
        boxes_final = boxes_xyxy[final_keep]
        scores_final = scores_sub[final_keep]
        labels_final = pred_class_sub[final_keep]

        return Detections(boxes=boxes_final, scores=scores_final, labels=labels_final)
