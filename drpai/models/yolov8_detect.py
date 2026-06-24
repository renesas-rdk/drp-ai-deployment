from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from ..drp_model import BaseModel
from ..types import Detections
from ..debug import log_tensor_debug
from ..utils import TransformParams, map_coordinates_to_original
from ..ops import clip_boxes_xyxy, filter_boxes_min_size, nms_xyxy, score_threshold_with_mode, softmax
from ..preprocess import build_letterbox_transform, ensure_numpy_array, format_image_for_model, letterbox_resize


@dataclass
class YOLOv8PreprocessConfig:
    input_size: Optional[Tuple[int, int]] = (640, 640)
    input_color_space: str = "rgb"
    model_color_space: str = "rgb"
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0 / 255.0
    pad_value: float = 114.0


@dataclass
class YOLOv8PostprocessConfig:
    score_threshold: float = 0.7
    nms_iou_threshold: float = 0.45
    # Softmax fallback controls: enable only when helpful; cap candidates
    softmax_fallback_enabled: bool = False
    softmax_fallback_topk: int = 300
    # If None, fallback uses max(self.score_threshold*0.5, 0.05)
    softmax_fallback_score_threshold: Optional[float] = None
    # Per-class pre-NMS top-k
    pre_nms_topk: Optional[int] = 300
    # Global top-k cap after NMS to keep output practical.
    max_detections: Optional[int] = 30
    # Drop tiny boxes in original-image space to reduce low-quality clutter.
    min_box_size: float = 4.0
    # If no candidates after thresholding, optionally keep top-k sigmoid
    # candidates (only for non-log-softmax outputs) to avoid empty results on
    # low-logit deployments.
    sigmoid_empty_fallback_topk: Optional[int] = None
    sigmoid_empty_fallback_min_score: float = 0.02
    # Auto-detect whether class scores are probabilities ([0,1]) or logits.
    auto_detect_score_domain: bool = True


REG_MAX = 16
_DFL_WEIGHTS = np.arange(REG_MAX, dtype=np.float32)


class YOLOv8Model(BaseModel):
    """YOLOv8 Detect model (DFL) - postprocessing.

    This implementation expects the runtime to return a list/tuple of 6 numpy arrays
    where outputs alternate: prediction, dfl, prediction, dfl, prediction, dfl.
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
        self._transform: Optional[TransformParams] = None

        # Image size used by the DFL math; default to preprocess input_size if present
        self.image_size = int(self.config.input_size[0]) if self.config.input_size is not None else 0

        # DFL sigmoid mode: 0=InDfl,1=AfterArgmax,2=AfterThreshold
        self.dfl_sigmoid_mode = 2

    def preprocess(self, input_data: Any) -> np.ndarray:
        input_arr = ensure_numpy_array(input_data)

        if self.config.input_size is None:
            raise ValueError("YOLOv8PreprocessConfig.input_size must be set")

        target_h, target_w = self.config.input_size
        orig_h, orig_w = input_arr.shape[0], input_arr.shape[1]
        lb = letterbox_resize(input_arr, (target_h, target_w), pad_value=float(self.config.pad_value))

        data = format_image_for_model(
            lb.image,
            scale=self.config.scale,
            to_chw=bool(self.config.to_chw),
            add_batch_dim=bool(self.config.add_batch_dim),
            input_color_space=self.config.input_color_space,
            model_color_space=self.config.model_color_space,
        )

        # Save transform params for postprocess mapping
        self._transform = build_letterbox_transform(orig_w, orig_h, scale=lb.scale, left=lb.left, top=lb.top)

        return data

    def _dfl_mode(self) -> int:
        return int(self.dfl_sigmoid_mode)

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
            soft = softmax(dfl_groups, axis=-1)

            # resulting staged shape: (H, W, coords)
            staged = np.tensordot(soft, _DFL_WEIGHTS, axes=([3], [0]))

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

    @staticmethod
    def _empty_detection() -> Detections:
        return Detections(
            boxes=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
            labels=np.zeros((0,), dtype=np.int64),
        )

    def _prediction_scores_for_scale(self, pred_t: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
        pred = np.asarray(pred_t)
        if pred.ndim == 4 and pred.shape[0] == 1:
            pred = pred[0]
        c, h, w = pred.shape

        class_scores = pred.reshape(c, h * w)
        if self._dfl_mode() == 0:
            class_scores = 1.0 / (1.0 + np.exp(-class_scores))

        pred_class = np.argmax(class_scores, axis=0).astype(np.int64, copy=False)
        max_pred = class_scores[pred_class, np.arange(h * w)].astype(np.float32, copy=False)
        return pred_class, max_pred, h, w

    def _decode_dfl_selected(
        self,
        dfl_t: np.ndarray,
        *,
        h: int,
        w: int,
        local_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if local_idx.size == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty

        dfl = np.asarray(dfl_t)
        if dfl.ndim == 4 and dfl.shape[0] == 1:
            dfl = dfl[0]

        c = int(dfl.shape[0])
        coords = int(c // REG_MAX)
        dfl_points = dfl.reshape(c, h * w)[:, local_idx].T.reshape(local_idx.size, coords, REG_MAX)
        soft = softmax(dfl_points, axis=-1)
        staged = np.tensordot(soft, _DFL_WEIGHTS, axes=([2], [0]))

        s0 = staged[:, 0]
        s1 = staged[:, 1]
        s2 = staged[:, 2]
        s3 = staged[:, 3]

        xs = (local_idx % w).astype(np.float32, copy=False) + 0.5
        ys = (local_idx // w).astype(np.float32, copy=False) + 0.5

        sub0 = xs - s0
        sub1 = ys - s1
        add0 = s2 + xs
        add1 = s3 + ys

        mul_val = float(self.image_size) / float(h) if h > 0 else 1.0
        centers_x = (sub0 + add0) * (mul_val / 2.0)
        centers_y = (sub1 + add1) * (mul_val / 2.0)
        widths = (add0 - sub0) * mul_val
        heights = (add1 - sub1) * mul_val
        return (
            centers_x.astype(np.float32, copy=False),
            centers_y.astype(np.float32, copy=False),
            widths.astype(np.float32, copy=False),
            heights.astype(np.float32, copy=False),
        )

    def postprocess(self, model_output: Any) -> Detections:
        if not isinstance(model_output, (list, tuple)):
            raise ValueError("YOLOv8 Detect expects list/tuple outputs with 6 tensors (pred,dfl)x3")
        if len(model_output) != 6:
            raise ValueError(f"YOLOv8 Detect expects exactly 6 output tensors, got {len(model_output)}")

        prediction_tensors: list[np.ndarray] = []
        dfl_tensors: list[np.ndarray] = []
        for i, t in enumerate(model_output):
            arr = np.asarray(t)
            if arr.ndim != 4 or arr.shape[0] != 1:
                raise ValueError(f"YOLOv8 Detect output[{i}] must have shape [1,C,H,W], got {arr.shape}")
            if i % 2 == 0:
                prediction_tensors.append(arr)
                log_tensor_debug("prediction_tensor", arr, model="yolov8", task="prediction", max_elements=12)
            else:
                if int(arr.shape[1]) != 4 * REG_MAX:
                    raise ValueError(f"YOLOv8 Detect DFL output[{i}] expected channel {4 * REG_MAX}, got {arr.shape[1]}")
                dfl_tensors.append(arr)
                log_tensor_debug("dfl_tensor", arr, model="yolov8", task="dfl", max_elements=12)

        log_tensor_debug(
            "tensor_split_counts",
            np.asarray([len(prediction_tensors), len(dfl_tensors)], dtype=np.float32),
            model="yolov8",
            task="postprocess",
            max_elements=2,
        )

        pred_classes_by_scale: list[np.ndarray] = []
        max_scores_by_scale: list[np.ndarray] = []
        scale_ranges: list[tuple[int, int, int, int]] = []
        offset = 0
        num_classes = int(np.asarray(prediction_tensors[0]).shape[1])
        for pred_t in prediction_tensors:
            pred_class_scale, max_score_scale, h, w = self._prediction_scores_for_scale(pred_t)
            if int(np.asarray(pred_t).shape[1]) != num_classes:
                raise ValueError(
                    f"Inconsistent YOLOv8 Detect class channels: got {np.asarray(pred_t).shape[1]}, "
                    f"expected {num_classes}"
                )
            pred_classes_by_scale.append(pred_class_scale)
            max_scores_by_scale.append(max_score_scale)
            next_offset = offset + int(max_score_scale.shape[0])
            scale_ranges.append((offset, next_offset, h, w))
            offset = next_offset

        pred_class = np.concatenate(pred_classes_by_scale, axis=0)
        max_pred = np.concatenate(max_scores_by_scale, axis=0)

        probabilities, keep_idx = score_threshold_with_mode(
            max_pred,
            score_threshold=float(self.post_config.score_threshold),
            mode=self._dfl_mode(),
            auto_detect_score_domain=bool(self.post_config.auto_detect_score_domain),
        )

        if keep_idx.size == 0:
            return self._empty_detection()

        pred_class_sub = pred_class[keep_idx].astype(np.int64, copy=False)
        scores_sub = probabilities[keep_idx].astype(np.float32, copy=False)
        if (
            self.post_config.pre_nms_topk is not None
            and self.post_config.pre_nms_topk > 0
            and scores_sub.size > self.post_config.pre_nms_topk
        ):
            topk = int(self.post_config.pre_nms_topk)
            ord_pre = scores_sub.argsort()[::-1][:topk]
            keep_idx = keep_idx[ord_pre]
            pred_class_sub = pred_class_sub[ord_pre]
            scores_sub = scores_sub[ord_pre]

        centers_x = np.empty((keep_idx.size,), dtype=np.float32)
        centers_y = np.empty((keep_idx.size,), dtype=np.float32)
        widths = np.empty((keep_idx.size,), dtype=np.float32)
        heights = np.empty((keep_idx.size,), dtype=np.float32)

        for scale_idx, (start, end, h, w) in enumerate(scale_ranges):
            scale_mask = (keep_idx >= start) & (keep_idx < end)
            if not np.any(scale_mask):
                continue
            out_pos = np.nonzero(scale_mask)[0]
            local_idx = (keep_idx[out_pos] - start).astype(np.int64, copy=False)
            cx, cy, bw, bh = self._decode_dfl_selected(dfl_tensors[scale_idx], h=h, w=w, local_idx=local_idx)
            centers_x[out_pos] = cx
            centers_y[out_pos] = cy
            widths[out_pos] = bw
            heights[out_pos] = bh

        if self._transform is None:
            cx_orig, cy_orig = centers_x, centers_y
        else:
            cx_orig, cy_orig = map_coordinates_to_original(centers_x, centers_y, self._transform)
        r = self._transform.preprocessed_roi_scale if self._transform is not None else 1.0
        widths_orig = widths / r
        heights_orig = heights / r

        x1 = cx_orig - widths_orig / 2.0
        y1 = cy_orig - heights_orig / 2.0
        x2 = x1 + widths_orig
        y2 = y1 + heights_orig

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        cand_count = int(scores_sub.shape[0])
        log_tensor_debug(
            "pre_nms_candidate_count",
            np.array([float(cand_count)], dtype=np.float32),
            model="yolov8",
            task="pre_nms",
            max_elements=1,
        )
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

        # Class-wise NMS
        final_keep: list[int] = []
        for cls in np.unique(pred_class_sub):
            cls_mask = pred_class_sub == cls
            idxs = np.nonzero(cls_mask)[0]
            if idxs.size == 0:
                continue
            boxes_cls = boxes_xyxy[idxs]
            scores_cls = scores_sub[idxs]
            keep_local = nms_xyxy(boxes_cls, scores_cls, self.post_config.nms_iou_threshold)
            for k in keep_local:
                final_keep.append(int(idxs[int(k)]))

        final_keep = np.array(final_keep, dtype=np.int64)
        boxes_final = boxes_xyxy[final_keep]
        scores_final = scores_sub[final_keep]
        labels_final = pred_class_sub[final_keep]
        if self.post_config.max_detections is not None and self.post_config.max_detections > 0 and scores_final.size > self.post_config.max_detections:
            topn = int(self.post_config.max_detections)
            ord_fin = scores_final.argsort()[::-1][:topn]
            boxes_final = boxes_final[ord_fin]
            scores_final = scores_final[ord_fin]
            labels_final = labels_final[ord_fin]

        # Clip final boxes to original image bounds and remove degenerate boxes
        if boxes_final.shape[0] > 0 and self._transform is not None:
            ow = float(self._transform.original_size[0])
            oh = float(self._transform.original_size[1])
            boxes_final = clip_boxes_xyxy(boxes_final, width=ow, height=oh)

        # Filter out boxes that are too small or degenerate
        boxes_final, scores_final, labels_final = filter_boxes_min_size(
            boxes_final,
            scores_final,
            labels_final,
            min_size=float(self.post_config.min_box_size),
        )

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

        return Detections(boxes=boxes_final, scores=scores_final, labels=labels_final)
