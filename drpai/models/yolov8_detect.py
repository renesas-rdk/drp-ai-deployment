from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import cv2
import os

from ..drp_model import BaseModel
from ..types import Detections
from ..debug import log_tensor_debug
from ..utils import TransformParams, map_coordinates_to_original


@dataclass
class YOLOv8PreprocessConfig:
    input_size: Optional[Tuple[int, int]] = (640, 640)
    to_rgb: bool = False
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0
    pad_value: float = 114.0


@dataclass
class YOLOv8PostprocessConfig:
    score_threshold: float = 0.5
    nms_iou_threshold: float = 0.45
    # Softmax fallback controls: enable only when helpful; cap candidates
    softmax_fallback_enabled: bool = False
    softmax_fallback_topk: int = 300
    # If None, fallback uses max(self.score_threshold*0.5, 0.05)
    softmax_fallback_score_threshold: Optional[float] = None
    # Per-class pre-NMS top-k
    pre_nms_topk: Optional[int] = None
    # Global top-k cap after NMS to keep output practical.
    max_detections: Optional[int] = 100
    # If no candidates after thresholding, optionally keep top-k sigmoid
    # candidates (only for non-log-softmax outputs) to avoid empty results on
    # low-logit deployments.
    sigmoid_empty_fallback_topk: Optional[int] = None
    sigmoid_empty_fallback_min_score: float = 0.02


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

        # Optional runtime overrides for quick preprocessing diagnostics.
        # Examples:
        #   DRPAI_YOLOV8_SCALE=1
        #   DRPAI_YOLOV8_TO_RGB=1
        env_scale = os.environ.get("DRPAI_YOLOV8_SCALE")
        if env_scale is not None:
            try:
                self.config.scale = float(env_scale)
            except Exception:
                pass
        env_to_rgb = os.environ.get("DRPAI_YOLOV8_TO_RGB")
        if env_to_rgb is not None:
            v = str(env_to_rgb).strip().lower()
            if v in ("1", "true", "yes", "on"):
                self.config.to_rgb = True
            elif v in ("0", "false", "no", "off"):
                self.config.to_rgb = False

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
        # Parse multi-output tensors (prediction + DFL). Older exports may return
        # strict alternating order, while others return grouped outputs.
        if not isinstance(model_output, (list, tuple)):
            return self._fallback_postprocess(model_output)

        parsed_outputs: list[np.ndarray] = []
        for t in model_output:
            arr = np.asarray(t)
            parsed_outputs.append(arr)

        prediction_tensors: list[np.ndarray] = []
        dfl_tensors: list[np.ndarray] = []

        # Preferred path: classify by channel count (DFL channels are typically
        # 4 * REG_MAX == 64 for YOLOv8 detect).
        for arr in parsed_outputs:
            ch = None
            if arr.ndim == 4 and arr.shape[0] == 1:
                ch = int(arr.shape[1])
            elif arr.ndim == 3:
                ch = int(arr.shape[0])

            if ch == 4 * REG_MAX:
                dfl_tensors.append(arr)
            elif ch is not None and ch > 0:
                prediction_tensors.append(arr)

        # Backward compatibility: if channel-based parsing fails, use legacy
        # alternating split.
        if len(prediction_tensors) == 0 or len(dfl_tensors) == 0:
            prediction_tensors = []
            dfl_tensors = []
            for i, arr in enumerate(parsed_outputs):
                if i % 2 == 0:
                    prediction_tensors.append(arr)
                else:
                    dfl_tensors.append(arr)

        pred_ids = {id(x) for x in prediction_tensors}
        for i, arr in enumerate(parsed_outputs):
            try:
                if id(arr) in pred_ids:
                    log_tensor_debug("prediction_tensor", arr, model="yolov8", task="prediction", max_elements=12)
                else:
                    log_tensor_debug("dfl_tensor", arr, model="yolov8", task="dfl", max_elements=12)
            except Exception:
                pass

        if len(prediction_tensors) == 0 or len(dfl_tensors) == 0:
            return self._fallback_postprocess(model_output)

        dfl_all_out, sigmoid_all_out = self._postprocess_dfl_predictions(prediction_tensors, dfl_tensors)

        preds = np.vstack([dfl_all_out, sigmoid_all_out]).T
        num_grid_points = preds.shape[0]
        num_classes = int(sigmoid_all_out.shape[0])

        class_scores = preds[:, 4 : 4 + num_classes]

        # Heuristic: detect if `class_scores` contains log-softmax (log-prob)
        # outputs. If so, convert using exp() when computing probabilities
        # rather than using sigmoid/logit math. This handles models that
        # emit log-probabilities instead of logits.
        pred_is_log_softmax = False
        try:
            if num_grid_points > 0 and num_classes > 0:
                # sample up to 256 rows across grid points for efficiency
                sample_n = min(256, num_grid_points)
                idx = np.linspace(0, num_grid_points - 1, num=sample_n, dtype=int)
                rows = class_scores[idx].astype(np.float64, copy=False)
                # compute log-sum-exp per row in a stable way
                row_max = np.max(rows, axis=1, keepdims=True)
                lse = (row_max.ravel() + np.log(np.sum(np.exp(rows - row_max), axis=1) + 1e-12))
                # for log-softmax outputs, lse should be close to 0 (log(1))
                if float(np.median(np.abs(lse))) < 0.1:
                    pred_is_log_softmax = True
        except Exception:
            pred_is_log_softmax = False

        try:
            log_tensor_debug("pred_is_log_softmax", np.array([1.0 if pred_is_log_softmax else 0.0], dtype=np.float32), model="yolov8", task="detection", max_elements=1)
        except Exception:
            pass

        # Heuristic: if scores already look like probabilities in [0, 1], do
        # not apply sigmoid again.
        scores_are_probabilities = False
        try:
            cs_min = float(np.min(class_scores))
            cs_max = float(np.max(class_scores))
            if cs_min >= -1e-4 and cs_max <= 1.0 + 1e-4:
                scores_are_probabilities = True
        except Exception:
            scores_are_probabilities = False

        try:
            log_tensor_debug(
                "scores_are_probabilities",
                np.array([1.0 if scores_are_probabilities else 0.0], dtype=np.float32),
                model="yolov8",
                task="detection",
                max_elements=1,
            )
        except Exception:
            pass

        # Determine predicted class per grid and compute detection probabilities
        pred_class = np.argmax(class_scores, axis=1)
        max_pred = class_scores[np.arange(num_grid_points), pred_class]

        if pred_is_log_softmax:
            # class_scores are log-probabilities -> use exp to get probability
            try:
                probabilities = np.exp(max_pred.astype(np.float32, copy=False))
            except Exception:
                probabilities = np.exp(max_pred.astype(np.float64)).astype(np.float32)
            mask = probabilities > self.post_config.score_threshold
        else:
            if scores_are_probabilities:
                probabilities = max_pred.astype(np.float32, copy=False)
                mask = probabilities > self.post_config.score_threshold
            elif self._dfl_mode() == 0:
                probabilities = max_pred
                mask = probabilities > self.post_config.score_threshold
            elif self._dfl_mode() == 1:
                probabilities = 1.0 / (1.0 + np.exp(-max_pred))
                mask = probabilities > self.post_config.score_threshold
            else:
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

        # For common YOLOv8 logit outputs, some deployments produce globally
        # low logits. If thresholding yields nothing, keep a bounded top-k by
        # sigmoid probability rather than using softmax over classes.
        if keep_idx.size == 0 and not pred_is_log_softmax:
            try:
                topk = getattr(self.post_config, "sigmoid_empty_fallback_topk", None)
                if topk is not None:
                    k = int(topk)
                    if k > 0 and probabilities.size > 0:
                        min_score = float(getattr(self.post_config, "sigmoid_empty_fallback_min_score", 0.02))
                        order_all = np.argsort(probabilities)[::-1]
                        chosen = order_all[:k]
                        chosen_scores = probabilities[chosen]
                        chosen = chosen[chosen_scores >= min_score]
                        if chosen.size > 0:
                            # Guard against synthetic constant-confidence output:
                            # if all selected scores are nearly identical, do not
                            # force detections from fallback.
                            if float(np.std(chosen_scores)) < 1e-6:
                                chosen = np.zeros((0,), dtype=np.int64)
                        if chosen.size > 0:
                            keep_idx = chosen.astype(np.int64, copy=False)
                            mask = np.zeros_like(mask, dtype=bool)
                            mask[keep_idx] = True
            except Exception:
                pass

        # If no candidates survived thresholding, perform a guarded softmax-per-row
        # fallback. The fallback is capped and tunable via the post_config to
        # avoid producing thousands of noisy candidates on some exports.
        # Only use softmax fallback when explicitly enabled and the tensor is
        # detected as log-softmax output. For standard YOLOv8 logits, forcing
        # softmax creates overconfident, repetitive labels.
        if (
            keep_idx.size == 0
            and pred_is_log_softmax
            and getattr(self.post_config, "softmax_fallback_enabled", False)
        ):
            try:
                # compute per-row softmax probability for the predicted class
                rows = class_scores.astype(np.float64, copy=False)
                row_max = np.max(rows, axis=1, keepdims=True)
                exps = np.exp(rows - row_max)
                sum_exps = np.sum(exps, axis=1) + 1e-12
                probs_softmax = (exps[np.arange(rows.shape[0]), pred_class] / sum_exps).astype(np.float32)

                # determine fallback threshold (configurable)
                fb_th = getattr(self.post_config, "softmax_fallback_score_threshold", None)
                if fb_th is None:
                    fb_th = max(self.post_config.score_threshold * 0.5, 0.05)

                mask2 = probs_softmax > float(fb_th)
                try:
                    log_tensor_debug("softmax_fallback_mask_sum", np.array([float(np.sum(mask2))], dtype=np.float32), model="yolov8", task="detection", max_elements=1)
                except Exception:
                    pass

                # enforce a top-k cap to limit explosion of candidates
                topk = int(getattr(self.post_config, "softmax_fallback_topk", 300))
                if not np.any(mask2):
                    order_all = np.argsort(probs_softmax)[::-1]
                    chosen = order_all[:topk]
                    mask2 = np.zeros_like(mask2, dtype=bool)
                    mask2[chosen] = True
                else:
                    idxs = np.where(mask2)[0]
                    if idxs.size > topk:
                        order = np.argsort(probs_softmax[idxs])[::-1]
                        keep_selected = idxs[order[:topk]]
                        mask_new = np.zeros_like(mask2, dtype=bool)
                        mask_new[keep_selected] = True
                        mask2 = mask_new

                if np.any(mask2):
                    probabilities = probs_softmax
                    mask = mask2
                    keep_idx = np.where(mask)[0]
                    try:
                        log_tensor_debug("softmax_fallback_used", np.array([1.0], dtype=np.float32), model="yolov8", task="detection", max_elements=1)
                    except Exception:
                        pass
                else:
                    try:
                        log_tensor_debug("softmax_fallback_used", np.array([0.0], dtype=np.float32), model="yolov8", task="detection", max_elements=1)
                    except Exception:
                        pass
            except Exception:
                # fallback failed silently; keep original empty result
                pass

        # Apply optional per-class pre-NMS top-k filtering to limit candidates
        pre_nms_topk = getattr(self.post_config, "pre_nms_topk", None)
        if pre_nms_topk is not None and keep_idx.size > 0:
            try:
                k = int(pre_nms_topk)
                if k > 0:
                    pred_classes_keep = pred_class[keep_idx]
                    probs_keep = probabilities[keep_idx]
                    chosen_local: list[int] = []
                    for cls in np.unique(pred_classes_keep):
                        cls_idxs = np.where(pred_classes_keep == cls)[0]
                        if cls_idxs.size > k:
                            cls_probs = probs_keep[cls_idxs]
                            order = np.argsort(cls_probs)[::-1][:k]
                            sel = cls_idxs[order]
                            chosen_local.extend(sel.tolist())
                        else:
                            chosen_local.extend(cls_idxs.tolist())
                    if len(chosen_local) < keep_idx.size:
                        keep_idx = keep_idx[np.array(chosen_local, dtype=np.int64)]
            except Exception:
                # If pre-NMS filtering fails, continue with original keep_idx
                pass

        centers_x = preds[keep_idx, 0]
        centers_y = preds[keep_idx, 1]
        widths = preds[keep_idx, 2]
        heights = preds[keep_idx, 3]

        cx_orig, cy_orig = self._map_points_to_original(centers_x, centers_y)
        r = self._transform.preprocessed_roi_scale if self._transform is not None else 1.0
        widths_orig = widths / r
        heights_orig = heights / r

        x1 = cx_orig - widths_orig / 2.0
        y1 = cy_orig - heights_orig / 2.0
        x2 = x1 + widths_orig
        y2 = y1 + heights_orig

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        pred_class_sub = pred_class[keep_idx].astype(np.int64)
        scores_sub = probabilities[keep_idx].astype(np.float32)

        # Debug: log pre-NMS candidate count and a top-k sample (x1,y1,x2,y2,score,label)
        try:
            cand_count = int(scores_sub.shape[0])
            log_tensor_debug("pre_nms_candidate_count", np.array([float(cand_count)], dtype=np.float32), model="yolov8", task="pre_nms", max_elements=1)
            if cand_count > 0:
                top_n = min(50, cand_count)
                order = scores_sub.argsort()[::-1]
                sel = order[:top_n]
                cand_arr = np.hstack([
                    boxes_xyxy[sel],
                    scores_sub[sel].reshape(-1, 1),
                    pred_class_sub[sel].reshape(-1, 1).astype(np.float32),
                ]).astype(np.float32)
                log_tensor_debug("pre_nms_candidates", cand_arr, model="yolov8", task="pre_nms", max_elements=top_n * 6)
        except Exception:
            pass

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

        # Apply optional global post-NMS top-k cap.
        max_det = getattr(self.post_config, "max_detections", None)
        if max_det is not None and scores_final.shape[0] > int(max_det):
            try:
                k = int(max_det)
                ordk = np.argsort(scores_final)[::-1][:k]
                boxes_final = boxes_final[ordk]
                scores_final = scores_final[ordk]
                labels_final = labels_final[ordk]
            except Exception:
                pass

        # Clip final boxes to original image bounds and remove degenerate boxes
        if boxes_final.shape[0] > 0 and self._transform is not None:
            ow = float(self._transform.original_size[0])
            oh = float(self._transform.original_size[1])
            boxes_final[:, 0] = np.clip(boxes_final[:, 0], 0.0, max(0.0, ow - 1.0))
            boxes_final[:, 1] = np.clip(boxes_final[:, 1], 0.0, max(0.0, oh - 1.0))
            boxes_final[:, 2] = np.clip(boxes_final[:, 2], 0.0, max(0.0, ow - 1.0))
            boxes_final[:, 3] = np.clip(boxes_final[:, 3], 0.0, max(0.0, oh - 1.0))

        # Filter out boxes that are too small or degenerate (width/height < 1px)
        if boxes_final.shape[0] > 0:
            widths = boxes_final[:, 2] - boxes_final[:, 0]
            heights = boxes_final[:, 3] - boxes_final[:, 1]
            good_mask = np.logical_and(widths >= 1.0, heights >= 1.0)
            if not np.all(good_mask):
                boxes_final = boxes_final[good_mask]
                scores_final = scores_final[good_mask]
                labels_final = labels_final[good_mask]

        # Debug: log post-NMS kept count and a top-k sample (x1,y1,x2,y2,score,label)
        try:
            kept_count = int(scores_final.shape[0])
            log_tensor_debug("post_nms_kept_count", np.array([float(kept_count)], dtype=np.float32), model="yolov8", task="post_nms", max_elements=1)
            if kept_count > 0:
                top_n2 = min(50, kept_count)
                ord2 = scores_final.argsort()[::-1]
                sel2 = ord2[:top_n2]
                kept_arr = np.hstack([
                    boxes_final[sel2],
                    scores_final[sel2].reshape(-1, 1),
                    labels_final[sel2].reshape(-1, 1).astype(np.float32),
                ]).astype(np.float32)
                log_tensor_debug("post_nms_kept", kept_arr, model="yolov8", task="post_nms", max_elements=top_n2 * 6)
        except Exception:
            pass

        return Detections(boxes=boxes_final, scores=scores_final, labels=labels_final)
