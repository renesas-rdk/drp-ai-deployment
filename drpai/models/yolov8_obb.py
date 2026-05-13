from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import math
import os
import sys
import numpy as np
import cv2

from .yolov8_detect import YOLOv8PreprocessConfig, YOLOv8PostprocessConfig, REG_MAX
from ..drp_model import BaseModel
from ..types import OBBDetections
from ..debug import log_tensor_debug
from ..utils import TransformParams, map_coordinates_to_original


@dataclass
class YOLOv8OBBPreprocessConfig(YOLOv8PreprocessConfig):
    pass


@dataclass
class YOLOv8OBBPostprocessConfig(YOLOv8PostprocessConfig):
    strict_output_schema: bool = True
    require_angle_head: bool = False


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
        self._transform: Optional[TransformParams] = None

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
        data = self._convert_color_space(
            data,
            input_color_space=self.config.input_color_space,
            model_color_space=self.config.model_color_space,
        )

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
        self._transform = TransformParams(
            original_size=(float(orig_w), float(orig_h)),
            original_roi=(0.0, 0.0, float(orig_w), float(orig_h)),
            preprocessed_roi_scale=float(r),
            preprocessed_roi_padding=(float(left), float(top), 0.0, 0.0),
            sw_preprocess=True,
            processed=True,
        )

        return data

    def _dfl_mode(self) -> int:
        return int(self.dfl_sigmoid_mode)

    def _map_points_to_original(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._transform is None:
            return x, y
        return map_coordinates_to_original(x, y, self._transform)

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values.astype(np.float32, copy=False)
        v = values.astype(np.float32, copy=False)
        v = np.clip(v, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-v))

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
            ang_sig = self._sigmoid(ang_flat)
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

    def _expected_num_classes(self) -> int:
        label_map = getattr(self, "label_map", None)
        if isinstance(label_map, dict):
            return len(label_map)
        if isinstance(self.model_metadata, dict):
            lm = self.model_metadata.get("label_map")
            if isinstance(lm, dict):
                return len(lm)
        return 0

    @staticmethod
    def _schema_probe_enabled() -> bool:
        v = str(os.environ.get("DEBUG", "")).strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        for a in sys.argv[1:]:
            if "=" in a:
                k, val = a.split("=", 1)
                if k.upper() == "DEBUG" and str(val).strip().lower() in ("1", "true", "yes", "on"):
                    return True
        return False

    @staticmethod
    def _schema_probe_line(index: int, role: str, c: int, h: int, w: int) -> None:
        print(f"drpai.debug:yolov8_obb:schema:output[{index}] role={role} c={c} h={h} w={w} hw=({h},{w})")

    @staticmethod
    def _empty_obb() -> OBBDetections:
        return OBBDetections(
            centers=np.zeros((0, 2), dtype=np.float32),
            sizes=np.zeros((0, 2), dtype=np.float32),
            angles=np.zeros((0,), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
            labels=np.zeros((0,), dtype=np.int64),
        )

    def _normalize_model_output(self, model_output: Any) -> list[np.ndarray]:
        if isinstance(model_output, (list, tuple)):
            return [np.asarray(x) for x in model_output]
        try:
            arr = np.asarray(model_output)
        except Exception as e:
            raise ValueError(f"YOLOv8 OBB unsupported output type: {type(model_output)}") from e
        return [arr]

    def _try_decode_flat_output(self, outputs: list[np.ndarray]) -> tuple[Optional[np.ndarray], Optional[int]]:
        expected_nc = self._expected_num_classes()
        probe_enabled = self._schema_probe_enabled()

        for i, arr0 in enumerate(outputs):
            arr = arr0
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2:
                continue

            c0, c1 = int(arr.shape[0]), int(arr.shape[1])
            candidate: Optional[np.ndarray] = None

            if expected_nc > 0:
                expected_ch = expected_nc + 5
                if c0 == expected_ch:
                    candidate = arr
                elif c1 == expected_ch:
                    candidate = arr.T
            else:
                if c0 >= 6 and c1 > c0:
                    candidate = arr
                elif c1 >= 6 and c0 > c1:
                    candidate = arr.T

            if candidate is None:
                continue

            ch = int(candidate.shape[0])
            nc = ch - 5
            if nc <= 0:
                continue
            if bool(getattr(self.post_config, "strict_output_schema", True)) and expected_nc > 0 and nc != expected_nc:
                raise ValueError(
                    f"Flat OBB output class count mismatch: got {nc}, expected {expected_nc}. "
                    f"flat_shape={tuple(arr.shape)}"
                )

            if probe_enabled:
                print(
                    "drpai.debug:yolov8_obb:schema:"
                    f"output[{i}] role=flat_obb c={ch} n={int(candidate.shape[1])} shape={tuple(arr.shape)}"
                )

            preds = candidate.T.astype(np.float32, copy=False)  # (N, nc+5)
            log_tensor_debug(
                "obb_phase_flat_collect",
                np.asarray([preds.shape[0], nc], dtype=np.float32),
                model="yolov8_obb",
                task="postprocess",
                max_elements=2,
            )
            return preds, nc

        return None, None

    def _collect_and_validate_outputs(
        self, model_output: list[Any] | tuple[Any, ...]
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
        pred_by_hw: dict[tuple[int, int], np.ndarray] = {}
        dfl_by_hw: dict[tuple[int, int], np.ndarray] = {}
        angle_by_hw: dict[tuple[int, int], np.ndarray] = {}
        probe_enabled = self._schema_probe_enabled()

        expected_nc = self._expected_num_classes()

        for i, t in enumerate(model_output):
            arr = np.asarray(t)
            if arr.ndim != 4 or arr.shape[0] != 1:
                raise ValueError(f"YOLOv8 OBB output[{i}] must have shape [1,C,H,W], got {arr.shape}")

            c, h, w = int(arr.shape[1]), int(arr.shape[2]), int(arr.shape[3])
            hw = (h, w)
            if c == 4 * REG_MAX:
                if probe_enabled:
                    self._schema_probe_line(i, "dfl", c, h, w)
                if hw in dfl_by_hw:
                    raise ValueError(f"Duplicate DFL tensor for feature size {hw}")
                dfl_by_hw[hw] = arr
            elif c == 1:
                if probe_enabled:
                    self._schema_probe_line(i, "angle", c, h, w)
                if hw in angle_by_hw:
                    raise ValueError(f"Duplicate angle tensor for feature size {hw}")
                angle_by_hw[hw] = arr
            else:
                if probe_enabled:
                    self._schema_probe_line(i, "prediction", c, h, w)
                if hw in pred_by_hw:
                    raise ValueError(f"Duplicate prediction tensor for feature size {hw}")
                pred_by_hw[hw] = arr

        common_hw = sorted(set(pred_by_hw) & set(dfl_by_hw), reverse=True)
        if not common_hw:
            raise ValueError(
                "Failed to match prediction and DFL tensors by feature-map size. "
                f"pred={sorted(pred_by_hw)}, dfl={sorted(dfl_by_hw)}"
            )

        if bool(getattr(self.post_config, "require_angle_head", True)):
            common_hw = [hw for hw in common_hw if hw in angle_by_hw]
            if not common_hw:
                raise ValueError(
                    "Angle head is required but no matching angle tensor was found for prediction/DFL scales. "
                    f"pred={sorted(pred_by_hw)}, dfl={sorted(dfl_by_hw)}, angle={sorted(angle_by_hw)}"
                )
            missing = sorted(set(pred_by_hw) - set(angle_by_hw))
            if missing:
                raise ValueError(f"Angle tensor missing for feature sizes: {missing}")
        else:
            for hw in common_hw:
                if hw not in angle_by_hw:
                    angle_by_hw[hw] = np.zeros((1, 1, hw[0], hw[1]), dtype=pred_by_hw[hw].dtype)

        strict_schema = bool(getattr(self.post_config, "strict_output_schema", True))
        if strict_schema and expected_nc > 0:
            for hw in common_hw:
                nc = int(pred_by_hw[hw].shape[1])
                if nc != expected_nc:
                    raise ValueError(
                        f"Prediction class channel mismatch at {hw}: got {nc}, expected {expected_nc}. "
                        "Please verify model export and label_map configuration."
                    )

        prediction_tensors = [pred_by_hw[hw] for hw in common_hw]
        dfl_tensors = [dfl_by_hw[hw] for hw in common_hw]
        angles_tensors = [angle_by_hw[hw] for hw in common_hw]
        if not prediction_tensors:
            raise ValueError("No prediction tensors available after schema validation.")

        num_classes = int(prediction_tensors[0].shape[1])
        for i, pred in enumerate(prediction_tensors):
            if int(pred.shape[1]) != num_classes:
                raise ValueError(f"Inconsistent prediction class channels across scales at index {i}: {pred.shape}")
        for i, dfl in enumerate(dfl_tensors):
            if int(dfl.shape[1]) != 4 * REG_MAX:
                raise ValueError(
                    f"DFL tensor at index {i} has invalid channels {int(dfl.shape[1])}; expected {4 * REG_MAX}"
                )
        for i, ang in enumerate(angles_tensors):
            if int(ang.shape[1]) != 1:
                raise ValueError(f"Angle tensor at index {i} must have one channel, got {int(ang.shape[1])}")

        log_tensor_debug(
            "obb_phase_collect",
            np.asarray([len(common_hw), num_classes], dtype=np.float32),
            model="yolov8_obb",
            task="postprocess",
            max_elements=2,
        )
        return prediction_tensors, dfl_tensors, angles_tensors, num_classes

    def _score_and_threshold(
        self, class_scores: np.ndarray, pred_class: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        max_pred = class_scores[np.arange(class_scores.shape[0]), pred_class]

        if self._dfl_mode() == 0:
            probabilities = max_pred.astype(np.float32, copy=False)
            keep_idx = np.where(probabilities > float(self.post_config.score_threshold))[0]
        elif self._dfl_mode() == 1:
            probabilities = self._sigmoid(max_pred.astype(np.float32, copy=False))
            keep_idx = np.where(probabilities > float(self.post_config.score_threshold))[0]
        else:
            max_pred_f = max_pred.astype(np.float32, copy=False)
            use_prob_domain = False
            if getattr(self.post_config, "auto_detect_score_domain", True) and max_pred_f.size > 0:
                smin = float(np.min(max_pred_f))
                smax = float(np.max(max_pred_f))
                use_prob_domain = (smin >= 0.0) and (smax <= 1.0)

            if use_prob_domain:
                probabilities = max_pred_f
                keep_idx = np.where(probabilities > float(self.post_config.score_threshold))[0]
            else:
                th = float(self.post_config.score_threshold)
                if th <= 0.0:
                    th_logit = -np.finfo(np.float32).max
                elif th >= 1.0:
                    th_logit = np.finfo(np.float32).max
                else:
                    th_logit = np.log(th / (1.0 - th))
                keep_idx = np.where(max_pred_f > th_logit)[0]
                probabilities = self._sigmoid(max_pred_f)

        log_tensor_debug(
            "obb_phase_score",
            np.asarray([class_scores.shape[0], keep_idx.size], dtype=np.float32),
            model="yolov8_obb",
            task="postprocess",
            max_elements=2,
        )
        return probabilities.astype(np.float32, copy=False), keep_idx

    def postprocess(self, model_output: Any) -> OBBDetections:
        outputs = self._normalize_model_output(model_output)

        preds, num_classes = self._try_decode_flat_output(outputs)
        if preds is None or num_classes is None:
            prediction_tensors, dfl_tensors, angles_tensors, num_classes = self._collect_and_validate_outputs(outputs)
            dfl_all_out, sigmoid_all_out, angle_all_out = self._postprocess_dfl_predictions_obb(
                prediction_tensors, dfl_tensors, angles_tensors
            )
            # Build predictions matrix: dfl(4) + classes + angle(1) -> (num_grid, num_classes+5)
            preds = np.vstack([dfl_all_out, sigmoid_all_out, angle_all_out.reshape(1, -1)]).T
            if int(sigmoid_all_out.shape[0]) != int(num_classes):
                raise ValueError(
                    f"Decoded class count mismatch: expected {num_classes}, got {int(sigmoid_all_out.shape[0])}"
                )
        num_grid_points = preds.shape[0]
        if num_grid_points == 0:
            return self._empty_obb()

        class_scores = preds[:, 4 : 4 + num_classes]

        pred_class = np.argmax(class_scores, axis=1)
        probabilities, keep_idx = self._score_and_threshold(class_scores, pred_class)

        if keep_idx.size == 0:
            return self._empty_obb()

        centers_x = preds[keep_idx, 0]
        centers_y = preds[keep_idx, 1]
        widths = preds[keep_idx, 2]
        heights = preds[keep_idx, 3]
        angles_rad = preds[keep_idx, 4 + num_classes]

        labels = pred_class[keep_idx].astype(np.int64)
        scores = probabilities[keep_idx].astype(np.float32)

        # map centers and sizes back to original image space
        cx_orig, cy_orig = self._map_points_to_original(centers_x, centers_y)
        r = self._transform.preprocessed_roi_scale if self._transform is not None else 1.0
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
                    kept_local.append(int(oi))
            # Map local kept indexes to global kept indices
            for loc in kept_local:
                final_keep.append(int(idxs[int(loc)]))

        if len(final_keep) == 0:
            return self._empty_obb()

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
