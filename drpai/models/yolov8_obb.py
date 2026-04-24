from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import math
import numpy as np
import cv2

from .yolov8_detect import YOLOv8PreprocessConfig, YOLOv8PostprocessConfig, REG_MAX, YOLOv8Model
from ..drp_model import BaseModel
from ..types import OBBDetections
from ..debug import log_tensor_debug


@dataclass
class YOLOv8OBBPreprocessConfig(YOLOv8PreprocessConfig):
    pass


@dataclass
class YOLOv8OBBPostprocessConfig(YOLOv8PostprocessConfig):
    pass


class YOLOv8OBBModel(BaseModel):
    """YOLOv8 OBB model - uses angle tensors in addition to DFL + prediction tensors.

    This model no longer inherits from `YOLOv8Model`; it is a separate
    `BaseModel`-derived implementation that reuses the same preprocess and
    DFL helpers while remaining independent.
    """

    def __init__(
        self,
        *,
        runtime: Optional[Any] = None,
        config: Optional[YOLOv8OBBPreprocessConfig] = None,
        post_config: Optional[YOLOv8OBBPostprocessConfig] = None,
        model_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config or YOLOv8OBBPreprocessConfig()
        self.post_config = post_config or YOLOv8OBBPostprocessConfig()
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

    def _postprocess_dfl_predictions_obb(self, prediction_tensors: list[Any], dfl_tensors: list[Any], angles_tensors: list[Any]):
        # Similar to parent but also process angle tensors and include them in the final buffer
        if len(prediction_tensors) != len(dfl_tensors):
            raise ValueError("Prediction and DFL tensors count mismatch")

        num_classes = int(np.asarray(prediction_tensors[0]).shape[1])

        dfl_scales = []
        sigmoid_scales = []
        angle_scales = []

        for pred_t, dfl_t, ang_t in zip(prediction_tensors, dfl_tensors, angles_tensors):
            pred = np.asarray(pred_t)
            dfl = np.asarray(dfl_t)
            ang = np.asarray(ang_t)

            if pred.ndim == 4 and pred.shape[0] == 1:
                pred = pred[0]
            if dfl.ndim == 4 and dfl.shape[0] == 1:
                dfl = dfl[0]
            if ang.ndim == 4 and ang.shape[0] == 1:
                # expect shape [1,1,H,W]
                ang = ang[0, 0]

            c, h, w = pred.shape

            # Sigmoid processing similar to parent
            if self._dfl_mode() != 0:
                sigmoid_out = pred.reshape(c, h * w)
            else:
                sigmoid_out = 1.0 / (1.0 + np.exp(-pred.reshape(c, h * w)))

            # Angle processing: expect ang shape (H, W)
            ang_flat = ang.reshape(-1)
            ang_sig = 1.0 / (1.0 + np.exp(-ang_flat))
            angle_rad = (ang_sig - 0.25) * math.pi
            angle_sin = np.sin(angle_rad)
            angle_cos = np.cos(angle_rad)

            # DFL processing (use parent algorithm but incorporate angle sin/cos where needed)
            C = dfl.shape[0]
            coords = int(C // REG_MAX)
            dfl_hwc = np.transpose(dfl, (1, 2, 0))  # (H, W, C)
            dfl_groups = dfl_hwc.reshape(h, w, coords, REG_MAX)
            e = np.exp(dfl_groups - np.max(dfl_groups, axis=-1, keepdims=True))
            soft = e / (np.sum(e, axis=-1, keepdims=True) + 1e-12)
            weights = np.arange(REG_MAX, dtype=np.float32)
            staged = np.tensordot(soft, weights, axes=([3], [0]))

            l = staged[:, :, 0]
            t = staged[:, :, 1]
            r = staged[:, :, 2]
            b = staged[:, :, 3]

            sum_lt_rt = l + r
            sum_tb_bt = t + b

            half_diff_x = (r - l) * 0.5
            half_diff_y = (b - t) * 0.5

            cs = angle_cos.reshape(h, w)
            sn = angle_sin.reshape(h, w)

            rotated_sub = half_diff_x * cs - half_diff_y * sn
            rotated_add = half_diff_x * sn + half_diff_y * cs

            mul_val = float(self.image_size) / float(h) if h > 0 else 1.0

            sum_lt_rt = sum_lt_rt * mul_val
            sum_tb_bt = sum_tb_bt * mul_val

            xs = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
            ys = (np.arange(h, dtype=np.float32) + 0.5)[:, None]

            rot_sub_added = rotated_sub + xs
            rot_add_added = rotated_add + ys

            rot_sub_added = rot_sub_added * mul_val
            rot_add_added = rot_add_added * mul_val

            ch0 = rot_sub_added.reshape(-1)
            ch1 = rot_add_added.reshape(-1)
            ch2 = sum_lt_rt.reshape(-1)
            ch3 = sum_tb_bt.reshape(-1)

            final_out = np.vstack([ch0, ch1, ch2, ch3])

            dfl_scales.append(final_out)
            sigmoid_scales.append(sigmoid_out)
            angle_scales.append(angle_rad.reshape(-1))

        dfl_all_out = np.concatenate(dfl_scales, axis=1)
        sigmoid_all_out = np.concatenate(sigmoid_scales, axis=1)
        angle_all_out = np.concatenate(angle_scales, axis=0)

        return dfl_all_out.astype(np.float32), sigmoid_all_out.astype(np.float32), angle_all_out.astype(np.float32)

    def postprocess(self, model_output: Any) -> OBBDetections:
        # Expect list: pred,dfl,pred,dfl,pred,dfl, angle0, angle1, angle2 (angles last 3)
        if isinstance(model_output, dict):
            # Extract raw fields
            raw_centers = model_output.get("centers", None)
            raw_sizes = model_output.get("sizes", None)
            raw_angles = model_output.get("angles", None)
            raw_scores = model_output.get("scores", None)
            raw_labels = model_output.get("labels", None)

            # Normalize centers and sizes to shape (N,2)
            def _normalize_2d(raw, name):
                if raw is None:
                    return np.zeros((0, 2), dtype=np.float32)
                arr = np.asarray(raw, dtype=np.float32)
                if arr.ndim == 1 and arr.size == 0:
                    return arr.reshape((0, 2))
                if arr.ndim == 1 and arr.size == 2:
                    return arr.reshape((1, 2))
                if arr.ndim == 2 and arr.shape[1] == 2:
                    return arr.astype(np.float32)
                if arr.ndim == 2 and arr.shape[1] != 2:
                    if arr.size == 0:
                        return np.zeros((0, 2), dtype=np.float32)
                    if arr.shape[1] > 2:
                        return arr[:, :2].astype(np.float32)
                    # pad with zeros
                    pad_cols = 2 - arr.shape[1]
                    return np.pad(arr, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0).astype(np.float32)
                raise ValueError(f"Unable to normalize {name} into shape (N,2);")

            centers = _normalize_2d(raw_centers, "centers")
            sizes = _normalize_2d(raw_sizes, "sizes")

            # Normalize 1-D arrays: angles, scores, labels
            def _normalize_1d(raw, dtype, name):
                if raw is None:
                    return np.zeros((0,), dtype=dtype)
                arr = np.asarray(raw, dtype=dtype)
                if arr.ndim == 0:
                    return np.full((1,), arr.item(), dtype=dtype)
                if arr.ndim == 1:
                    return arr.astype(dtype)
                # flatten any higher-dim structure
                return arr.reshape(-1).astype(dtype)

            angles = _normalize_1d(raw_angles, np.float32, "angles")
            scores = _normalize_1d(raw_scores, np.float32, "scores")
            labels = _normalize_1d(raw_labels, np.int64, "labels")

            # Determine target length and pad/truncate all fields to match
            lengths = [centers.shape[0], sizes.shape[0], angles.size, scores.size, labels.size]
            n = int(max(lengths)) if any(lengths) else 0

            if centers.shape[0] < n:
                if centers.shape[0] == 0:
                    centers = np.zeros((n, 2), dtype=np.float32)
                else:
                    pad_rows = n - centers.shape[0]
                    centers = np.vstack([centers, np.zeros((pad_rows, 2), dtype=np.float32)])
            else:
                centers = centers[:n].astype(np.float32)

            if sizes.shape[0] < n:
                if sizes.shape[0] == 0:
                    sizes = np.zeros((n, 2), dtype=np.float32)
                else:
                    pad_rows = n - sizes.shape[0]
                    sizes = np.vstack([sizes, np.zeros((pad_rows, 2), dtype=np.float32)])
            else:
                sizes = sizes[:n].astype(np.float32)

            if angles.size < n:
                angles = np.concatenate([angles, np.zeros((n - angles.size,), dtype=np.float32)])
            else:
                angles = angles[:n].astype(np.float32)

            if scores.size < n:
                scores = np.concatenate([scores, np.zeros((n - scores.size,), dtype=np.float32)])
            else:
                scores = scores[:n].astype(np.float32)

            if labels.size < n:
                labels = np.concatenate([labels, np.zeros((n - labels.size,), dtype=np.int64)])
            else:
                labels = labels[:n].astype(np.int64)

            return OBBDetections(centers=centers, sizes=sizes, angles=angles, scores=scores, labels=labels)

        # Split tensors: assume last 3 are angles. If angles are not present
        # (e.g. model only provides prediction/DFL pairs) fall back to the
        # standard YOLOv8 DFL postprocessing and return OBBs with zero angle.
        if len(model_output) < 9:
            # Build pred/dfl lists and reuse YOLOv8Model's DFL postprocess helper
            prediction_tensors = []
            dfl_tensors = []
            for i, t in enumerate(model_output):
                arr = np.asarray(t)
                try:
                    if i % 2 == 0:
                        log_tensor_debug("prediction_tensor", arr, model="yolov8_obb", task="prediction", max_elements=12)
                        prediction_tensors.append(arr)
                    else:
                        log_tensor_debug("dfl_tensor", arr, model="yolov8_obb", task="dfl", max_elements=12)
                        dfl_tensors.append(arr)
                except Exception:
                    if i % 2 == 0:
                        prediction_tensors.append(arr)
                    else:
                        dfl_tensors.append(arr)

            if len(prediction_tensors) == 0 or len(dfl_tensors) == 0:
                return OBBDetections(centers=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32), angles=np.zeros((0,), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

            # Use a temporary YOLOv8Model instance to access the DFL helper
            temp = YOLOv8Model(config=self.config, post_config=self.post_config)
            temp.image_size = self.image_size
            temp.dfl_sigmoid_mode = self.dfl_sigmoid_mode
            dfl_all_out, sigmoid_all_out = temp._postprocess_dfl_predictions(prediction_tensors, dfl_tensors)

            # Build preds: dfl(4) + classes -> (num_grid, num_classes+4)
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
            if keep_idx.size == 0:
                return OBBDetections(centers=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32), angles=np.zeros((0,), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

            centers_x = preds[keep_idx, 0]
            centers_y = preds[keep_idx, 1]
            widths = preds[keep_idx, 2]
            heights = preds[keep_idx, 3]

            labels = pred_class[keep_idx].astype(np.int64)
            scores = probabilities[keep_idx].astype(np.float32)

            cx_orig, cy_orig = self._map_points_to_original(centers_x, centers_y)
            r = self._transform["scale"] if self._transform is not None else 1.0
            widths_orig = widths / r
            heights_orig = heights / r

            angles_deg = np.zeros((keep_idx.size,), dtype=np.float32)

            centers = np.stack([cx_orig, cy_orig], axis=1)
            sizes = np.stack([widths_orig, heights_orig], axis=1)

            return OBBDetections(centers=centers.astype(np.float32), sizes=sizes.astype(np.float32), angles=angles_deg.astype(np.float32), scores=scores.astype(np.float32), labels=labels.astype(np.int64))

        prediction_tensors = []
        dfl_tensors = []
        angles_tensors = []

        # first n-3 entries are alternating pred/dfl
        for i, t in enumerate(model_output[:-3]):
            arr = np.asarray(t)
            try:
                if i % 2 == 0:
                    log_tensor_debug("prediction_tensor", arr, model="yolov8_obb", task="prediction", max_elements=12)
                    prediction_tensors.append(arr)
                else:
                    log_tensor_debug("dfl_tensor", arr, model="yolov8_obb", task="dfl", max_elements=12)
                    dfl_tensors.append(arr)
            except Exception:
                if i % 2 == 0:
                    prediction_tensors.append(arr)
                else:
                    dfl_tensors.append(arr)

        # last 3 are angles
        angles_tensors = []
        for idx, x in enumerate(model_output[-3:]):
            arr = np.asarray(x)
            try:
                log_tensor_debug(f"angle_tensor_{idx}", arr, model="yolov8_obb", task="angle", max_elements=12)
            except Exception:
                pass
            angles_tensors.append(arr)

        dfl_all_out, sigmoid_all_out, angle_all_out = self._postprocess_dfl_predictions_obb(prediction_tensors, dfl_tensors, angles_tensors)

        # Build predictions matrix: dfl(4) + classes + angle(1) -> (num_grid, num_classes+5)
        preds = np.vstack([dfl_all_out, sigmoid_all_out, angle_all_out.reshape(1, -1)]).T
        num_grid_points = preds.shape[0]
        num_classes = sigmoid_all_out.shape[0]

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
        if keep_idx.size == 0:
            return OBBDetections(centers=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32), angles=np.zeros((0,), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        centers_x = preds[keep_idx, 0]
        centers_y = preds[keep_idx, 1]
        widths = preds[keep_idx, 2]
        heights = preds[keep_idx, 3]
        angles_rad = preds[keep_idx, 4 + num_classes]

        labels = pred_class[keep_idx].astype(np.int64)
        scores = probabilities[keep_idx].astype(np.float32)

        # map centers and sizes back to original image space
        cx_orig, cy_orig = self._map_points_to_original(centers_x, centers_y)
        r = self._transform["scale"] if self._transform is not None else 1.0
        widths_orig = widths / r
        heights_orig = heights / r

        # Prepare rotated boxes for OBB NMS: (cx,cy,w,h,angle_deg)
        angles_deg = angles_rad * (180.0 / math.pi)

        # Perform class-wise rotated NMS using simple IoU via rotatedRectangleIntersection
        final_keep: list[int] = []
        for cls in np.unique(labels):
            cls_mask = labels == cls
            idxs = np.nonzero(cls_mask)[0]
            if idxs.size == 0:
                continue
            # naive greedy NMS for rotated boxes
            order = scores[idxs].argsort()[::-1]
            kept_local: list[int] = []
            for oi in order:
                gi = idxs[int(oi)]
                keep_box = True
                for kj in kept_local:
                    i1 = gi
                    i2 = idxs[int(kj)]
                    iou = self._rotated_iou(
                        (cx_orig[i1], cy_orig[i1], widths_orig[i1], heights_orig[i1], angles_deg[i1]),
                        (cx_orig[i2], cy_orig[i2], widths_orig[i2], heights_orig[i2], angles_deg[i2]),
                    )
                    if iou > self.post_config.nms_iou_threshold:
                        keep_box = False
                        break
                if keep_box:
                    kept_local.append(int(np.where(order == oi)[0][0]))
            # Map local kept indexes to global kept indices
            for loc in kept_local:
                final_keep.append(int(idxs[int(loc)]))

        if len(final_keep) == 0:
            return OBBDetections(centers=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32), angles=np.zeros((0,), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))

        final_keep = np.array(final_keep, dtype=np.int64)

        centers = np.stack([cx_orig[final_keep], cy_orig[final_keep]], axis=1)
        sizes = np.stack([widths_orig[final_keep], heights_orig[final_keep]], axis=1)
        angles_out = angles_deg[final_keep]
        scores_out = scores[final_keep]
        labels_out = labels[final_keep]

        return OBBDetections(centers=centers.astype(np.float32), sizes=sizes.astype(np.float32), angles=angles_out.astype(np.float32), scores=scores_out.astype(np.float32), labels=labels_out.astype(np.int64))

    @staticmethod
    def _rotated_iou(box1, box2) -> float:
        # box: (cx, cy, w, h, angle_deg)
        if cv2 is None:
            return 0.0
        rect1 = ((float(box1[0]), float(box1[1])), (float(box1[2]), float(box1[3])), float(box1[4]))
        rect2 = ((float(box2[0]), float(box2[1])), (float(box2[2]), float(box2[3])), float(box2[4]))
        ret, inter = cv2.rotatedRectangleIntersection(rect1, rect2)
        if ret == cv2.INTERSECT_NONE or inter is None:
            return 0.0
        inter_area = abs(cv2.contourArea(inter))
        area1 = float(box1[2]) * float(box1[3])
        area2 = float(box2[2]) * float(box2[3])
        union = area1 + area2 - inter_area
        if union <= 0:
            return 0.0
        return float(inter_area / union)


__all__ = ["YOLOv8OBBModel", "YOLOv8OBBPreprocessConfig", "YOLOv8OBBPostprocessConfig"]
