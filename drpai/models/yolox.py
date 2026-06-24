from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from ..drp_model import BaseModel
from ..types import Detections
from ..debug import log_tensor_debug
from ..ops import batched_nms_xyxy, clip_boxes_xyxy, sigmoid
from ..preprocess import (
    build_letterbox_transform,
    ensure_numpy_array,
    format_image_for_model,
    letterbox_resize,
)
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
    # Optional per-output-scale cap before box decode/NMS for dense maps.
    candidate_topk_per_scale: Optional[int] = None
    max_detections: Optional[int] = 30
    # Drop tiny boxes early to suppress noisy detections.
    min_box_size: float = 4.0
    # Optional max box area ratio in model-input space. None disables this filter.
    max_box_area_ratio: Optional[float] = None
    # Optional min box area ratio in original-image space. None disables this filter.
    min_box_area_ratio_original: Optional[float] = None
    # Optional max box area ratio in original-image space. None disables this filter.
    max_box_area_ratio_original: Optional[float] = None
    # Optional final selection cap after boxes are mapped back to original-image space.
    final_max_detections: Optional[int] = None
    # Optionally shrink selected boxes above this original-image area ratio.
    final_shrink_area_ratio_max_original: Optional[float] = None
    # Optional recovery for selected boxes anchored on the bottom-right image edge.
    final_edge_recover_margin: float = 0.0
    final_edge_recover_min_x1_ratio: float = 0.0
    final_edge_recover_min_y1_ratio: float = 0.0
    final_edge_recover_expand_left_ratio: float = 0.0
    final_edge_recover_expand_top_ratio: float = 0.0
    final_edge_recover_area_ratio_max_original: Optional[float] = None
    final_edge_recover_aspect_ratio_max: Optional[float] = None
    # Optional trim for selected tall boxes anchored on the top image edge.
    final_top_edge_trim_margin: float = 0.0
    final_top_edge_trim_min_height_ratio: float = 0.0
    final_top_edge_trim_max_height_ratio: float = 1.0
    final_top_edge_trim_top_ratio: float = 0.0
    final_top_edge_trim_bottom_ratio: float = 0.0
    # Optional expansion for selected boxes that are too narrow after ranking.
    final_narrow_box_aspect_ratio_min: Optional[float] = None
    final_narrow_box_expand_x_ratio: float = 0.0
    final_narrow_box_expand_y_ratio: float = 0.0
    # Final ranking mode: "score" or "area_center_prior".
    rank_score_mode: str = "score"
    # Preferred original-image area band for area_center_prior ranking.
    rank_area_ratio_min_original: Optional[float] = None
    rank_area_ratio_max_original: Optional[float] = None
    # Center prior strength for area_center_prior ranking.
    rank_center_prior_weight: float = 0.0
    rank_center_prior_floor: float = 0.1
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
    # For near-single-instance models, optionally fuse to a single best box.
    prefer_single_box_for_single_class: bool = False
    # Tighten fitted boxes by shrinking around center. Keep neutral by default.
    box_shrink_ratio: float = 1.0
    # Fuse nearby high-score boxes for single-class outputs before final selection.
    single_box_fuse_iou_threshold: float = 0.2
    single_box_fuse_score_ratio: float = 0.85
    # Extra border-aware trim when box touches image edge
    edge_trim_ratio: float = 0.0
    # Optional adaptive single-box calibration (disabled by default).
    adaptive_box_calibration: bool = False
    under_coverage_expand_ratio_x: float = 0.0
    under_coverage_expand_ratio_y: float = 0.0
    over_coverage_shrink_ratio_x: float = 0.0
    over_coverage_shrink_ratio_y: float = 0.0
    target_area_ratio_min: float = 0.0
    target_area_ratio_max: float = 1.0
    target_aspect_ratio_min: float = 0.0
    target_aspect_ratio_max: float = 1e6
    # Optional directional adjustments used by specialized profiles.
    wrist_expand_ratio_x_left: float = 0.0
    wrist_expand_ratio_y: float = 0.0
    wrist_expand_max_y_ratio: float = 1.0
    strict_output_structure: bool = True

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
            x1 -= ex
            x2 += ex
            y1 -= ey * 0.25
            y2 += ey * 0.75

        if over or wide:
            sx = w * float(self.post_config.over_coverage_shrink_ratio_x)
            sy = h * float(self.post_config.over_coverage_shrink_ratio_y)
            x1 += sx * 0.35
            x2 -= sx * 0.65
            y1 += sy * 0.55
            y2 -= sy * 0.45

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

    def _rank_final_boxes(self, final_boxes: np.ndarray, scores: np.ndarray, image_w: float, image_h: float) -> np.ndarray:
        mode = str(self.post_config.rank_score_mode or "score").strip().lower()
        if mode == "score":
            return scores.astype(np.float32, copy=False)
        if mode != "area_center_prior":
            raise ValueError(
                "YOLOXPostprocessConfig.rank_score_mode must be 'score' or 'area_center_prior', "
                f"got {self.post_config.rank_score_mode!r}"
            )

        widths = np.maximum(0.0, final_boxes[:, 2] - final_boxes[:, 0])
        heights = np.maximum(0.0, final_boxes[:, 3] - final_boxes[:, 1])
        image_area = max(1.0, float(image_w) * float(image_h))
        area_ratio = (widths * heights) / image_area
        area_weight = np.ones_like(area_ratio, dtype=np.float32)

        min_ratio = self.post_config.rank_area_ratio_min_original
        if min_ratio is not None:
            min_ratio_f = max(1e-12, float(min_ratio))
            area_weight *= np.minimum(1.0, area_ratio / min_ratio_f).astype(np.float32)

        max_ratio = self.post_config.rank_area_ratio_max_original
        if max_ratio is not None:
            max_ratio_f = max(1e-12, float(max_ratio))
            area_weight *= np.minimum(1.0, max_ratio_f / np.maximum(area_ratio, 1e-12)).astype(np.float32)

        center_weight_strength = max(0.0, float(self.post_config.rank_center_prior_weight))
        center_floor = float(np.clip(float(self.post_config.rank_center_prior_floor), 0.0, 1.0))
        if center_weight_strength > 0.0:
            cx = (final_boxes[:, 0] + final_boxes[:, 2]) * 0.5
            cy = (final_boxes[:, 1] + final_boxes[:, 3]) * 0.5
            norm_dx = (cx - (float(image_w) * 0.5)) / max(float(image_w), 1.0)
            norm_dy = (cy - (float(image_h) * 0.5)) / max(float(image_h), 1.0)
            max_center_dist = float(np.hypot(0.5, 0.5))
            center_dist = np.hypot(norm_dx, norm_dy) / max(max_center_dist, 1e-12)
            center_weight = np.maximum(center_floor, 1.0 - center_weight_strength * center_dist)
        else:
            center_weight = np.ones_like(area_ratio, dtype=np.float32)

        rank_scores = scores.astype(np.float32, copy=False) * area_weight.astype(np.float32) * center_weight.astype(np.float32)
        log_tensor_debug("final_rank_scores", rank_scores, model="yolox", task="final", max_elements=12)
        return rank_scores.astype(np.float32, copy=False)

    def _shrink_final_boxes_to_area(self, final_boxes: np.ndarray, image_w: float, image_h: float) -> np.ndarray:
        target_ratio = self.post_config.final_shrink_area_ratio_max_original
        if final_boxes.size == 0 or target_ratio is None:
            return final_boxes

        image_area = max(1.0, float(image_w) * float(image_h))
        target_area = max(1.0, image_area * float(target_ratio))
        out = final_boxes.astype(np.float32, copy=True)
        widths = np.maximum(0.0, out[:, 2] - out[:, 0])
        heights = np.maximum(0.0, out[:, 3] - out[:, 1])
        areas = widths * heights
        shrink_mask = areas > target_area
        if not np.any(shrink_mask):
            return final_boxes

        scale = np.sqrt(target_area / np.maximum(areas[shrink_mask], 1e-12)).astype(np.float32)
        cx = (out[shrink_mask, 0] + out[shrink_mask, 2]) * 0.5
        cy = (out[shrink_mask, 1] + out[shrink_mask, 3]) * 0.5
        half_w = widths[shrink_mask] * scale * 0.5
        half_h = heights[shrink_mask] * scale * 0.5
        out[shrink_mask, 0] = cx - half_w
        out[shrink_mask, 1] = cy - half_h
        out[shrink_mask, 2] = cx + half_w
        out[shrink_mask, 3] = cy + half_h
        out = clip_boxes_xyxy(out, width=image_w, height=image_h)
        log_tensor_debug("final_boxes_pre_area_shrink", final_boxes, model="yolox", task="final", max_elements=12)
        log_tensor_debug("final_boxes_post_area_shrink", out, model="yolox", task="final", max_elements=12)
        return out.astype(np.float32, copy=False)

    def _recover_bottom_right_edge_boxes(self, final_boxes: np.ndarray, image_w: float, image_h: float) -> np.ndarray:
        left_ratio = max(0.0, float(self.post_config.final_edge_recover_expand_left_ratio))
        top_ratio = max(0.0, float(self.post_config.final_edge_recover_expand_top_ratio))
        margin = max(0.0, float(self.post_config.final_edge_recover_margin))
        if final_boxes.size == 0 or margin <= 0.0 or (left_ratio <= 0.0 and top_ratio <= 0.0):
            return final_boxes

        out = final_boxes.astype(np.float32, copy=True)
        widths = np.maximum(0.0, out[:, 2] - out[:, 0])
        heights = np.maximum(0.0, out[:, 3] - out[:, 1])
        min_x1 = float(image_w) * float(self.post_config.final_edge_recover_min_x1_ratio)
        min_y1 = float(image_h) * float(self.post_config.final_edge_recover_min_y1_ratio)
        recover_mask = (
            (out[:, 2] >= (float(image_w) - 1.0 - margin))
            & (out[:, 3] >= (float(image_h) - 1.0 - margin))
            & (out[:, 0] >= min_x1)
            & (out[:, 1] >= min_y1)
        )
        if not np.any(recover_mask):
            return final_boxes

        out[recover_mask, 0] -= widths[recover_mask] * left_ratio
        out[recover_mask, 1] -= heights[recover_mask] * top_ratio

        area_cap = self.post_config.final_edge_recover_area_ratio_max_original
        if area_cap is not None:
            image_area = max(1.0, float(image_w) * float(image_h))
            target_area = max(1.0, image_area * float(area_cap))
            recovered_widths = np.maximum(0.0, out[:, 2] - out[:, 0])
            recovered_heights = np.maximum(0.0, out[:, 3] - out[:, 1])
            recovered_areas = recovered_widths * recovered_heights
            shrink_mask = recover_mask & (recovered_areas > target_area)
            if np.any(shrink_mask):
                scale = np.sqrt(target_area / np.maximum(recovered_areas[shrink_mask], 1e-12)).astype(np.float32)
                cx = (out[shrink_mask, 0] + out[shrink_mask, 2]) * 0.5
                cy = (out[shrink_mask, 1] + out[shrink_mask, 3]) * 0.5
                half_w = recovered_widths[shrink_mask] * scale * 0.5
                half_h = recovered_heights[shrink_mask] * scale * 0.5
                out[shrink_mask, 0] = cx - half_w
                out[shrink_mask, 1] = cy - half_h
                out[shrink_mask, 2] = cx + half_w
                out[shrink_mask, 3] = cy + half_h

        aspect_cap = self.post_config.final_edge_recover_aspect_ratio_max
        if aspect_cap is not None:
            recovered_widths = np.maximum(0.0, out[:, 2] - out[:, 0])
            recovered_heights = np.maximum(0.0, out[:, 3] - out[:, 1])
            aspect = recovered_widths / np.maximum(recovered_heights, 1e-12)
            trim_mask = recover_mask & (aspect > float(aspect_cap))
            if np.any(trim_mask):
                out[trim_mask, 2] = out[trim_mask, 0] + recovered_heights[trim_mask] * float(aspect_cap)

        out = clip_boxes_xyxy(out, width=image_w, height=image_h)
        log_tensor_debug("final_boxes_pre_edge_recover", final_boxes, model="yolox", task="final", max_elements=12)
        log_tensor_debug("final_boxes_post_edge_recover", out, model="yolox", task="final", max_elements=12)
        return out.astype(np.float32, copy=False)

    def _trim_top_edge_boxes(self, final_boxes: np.ndarray, image_w: float, image_h: float) -> np.ndarray:
        margin = max(0.0, float(self.post_config.final_top_edge_trim_margin))
        top_ratio = max(0.0, float(self.post_config.final_top_edge_trim_top_ratio))
        bottom_ratio = max(0.0, float(self.post_config.final_top_edge_trim_bottom_ratio))
        if final_boxes.size == 0 or margin <= 0.0 or (top_ratio <= 0.0 and bottom_ratio <= 0.0):
            return final_boxes

        out = final_boxes.astype(np.float32, copy=True)
        heights = np.maximum(0.0, out[:, 3] - out[:, 1])
        min_h = float(image_h) * float(self.post_config.final_top_edge_trim_min_height_ratio)
        max_h = float(image_h) * float(self.post_config.final_top_edge_trim_max_height_ratio)
        trim_mask = (out[:, 1] <= margin) & (heights >= min_h) & (heights <= max_h)
        if not np.any(trim_mask):
            return final_boxes

        out[trim_mask, 1] += heights[trim_mask] * top_ratio
        out[trim_mask, 3] -= heights[trim_mask] * bottom_ratio
        out = clip_boxes_xyxy(out, width=image_w, height=image_h)
        log_tensor_debug("final_boxes_pre_top_trim", final_boxes, model="yolox", task="final", max_elements=12)
        log_tensor_debug("final_boxes_post_top_trim", out, model="yolox", task="final", max_elements=12)
        return out.astype(np.float32, copy=False)

    def _expand_narrow_final_boxes(self, final_boxes: np.ndarray, image_w: float, image_h: float) -> np.ndarray:
        min_aspect = self.post_config.final_narrow_box_aspect_ratio_min
        expand_x = max(0.0, float(self.post_config.final_narrow_box_expand_x_ratio))
        expand_y = max(0.0, float(self.post_config.final_narrow_box_expand_y_ratio))
        if final_boxes.size == 0 or min_aspect is None or (expand_x <= 0.0 and expand_y <= 0.0):
            return final_boxes

        out = final_boxes.astype(np.float32, copy=True)
        widths = np.maximum(0.0, out[:, 2] - out[:, 0])
        heights = np.maximum(0.0, out[:, 3] - out[:, 1])
        aspect = widths / np.maximum(heights, 1e-12)
        expand_mask = aspect < float(min_aspect)
        if not np.any(expand_mask):
            return final_boxes

        out[expand_mask, 0] -= widths[expand_mask] * expand_x
        out[expand_mask, 2] += widths[expand_mask] * expand_x
        out[expand_mask, 1] -= heights[expand_mask] * expand_y
        out[expand_mask, 3] += heights[expand_mask] * expand_y
        out = clip_boxes_xyxy(out, width=image_w, height=image_h)
        log_tensor_debug("final_boxes_pre_narrow_expand", final_boxes, model="yolox", task="final", max_elements=12)
        log_tensor_debug("final_boxes_post_narrow_expand", out, model="yolox", task="final", max_elements=12)
        return out.astype(np.float32, copy=False)

    def preprocess(self, input_data: Any) -> np.ndarray:
        input_arr = ensure_numpy_array(input_data)

        if self.config.input_size is None:
            raise ValueError("YOLOXPreprocessConfig.input_size must be set")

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

        self._transform = build_letterbox_transform(orig_w, orig_h, scale=lb.scale, left=lb.left, top=lb.top)

        return data

    def _decode_candidates(
        self, outputs: list[Any] | tuple[Any, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        bboxes: list[np.ndarray] = []
        confidences: list[np.ndarray] = []
        class_ids: list[np.ndarray] = []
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
                    q50 = float(np.median(wh_sample))
                    # Compare linear-vs-exp median widths in input-pixel space.
                    w_lin = q50 * stride
                    w_exp = float(np.exp(np.clip(q50, -20.0, 20.0))) * stride
                    # If exp decode yields implausibly large boxes relative to input, use linear.
                    use_exp_for_wh = not (w_exp > 0.6 * float(target_w) and w_lin < 0.35 * float(target_w))
                else:
                    use_exp_for_wh = True

            obj_map = view[4, :, :].reshape(-1)
            if self.post_config.apply_sigmoid_to_objectness:
                obj_map = sigmoid(obj_map)
            cls_map = view[5:channels, :, :].reshape(channels - 5, -1)
            if self.post_config.apply_sigmoid_to_classes:
                cls_map = sigmoid(cls_map)

            max_class_conf_map = np.max(cls_map, axis=0)
            max_class_id_map = np.argmax(cls_map, axis=0).astype(np.int64)
            use_objectness = self.post_config.use_objectness
            obj_max = float(np.max(obj_map)) if obj_map.size else 0.0
            obj_mean = float(np.mean(obj_map)) if obj_map.size else 0.0
            cls_max = float(np.max(max_class_conf_map)) if max_class_conf_map.size else 0.0
            if use_objectness is None:
                # Auto mode: some compiled single-class YOLOX variants leave
                # objectness as all-zero or sparse weak noise on a scale. If the
                # objectness-gated score cannot pass threshold, use class score
                # directly so that scale still contributes candidates.
                objectness_present = not (obj_max <= 1e-6 and abs(obj_mean) <= 1e-6)
                objectness_can_pass = (obj_max * cls_max) >= float(self.post_config.score_threshold)
                use_objectness = objectness_present and objectness_can_pass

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
                        obj_max,
                        obj_mean,
                        cls_max,
                        float(np.mean(max_class_conf_map)),
                    ],
                    dtype=np.float32,
                ),
                model="yolox",
                task="detection",
            )

            candidate_mask = conf_map >= float(self.post_config.score_threshold)
            if peak_mask is not None:
                candidate_mask &= peak_mask.reshape(-1)
            candidate_indices = np.flatnonzero(candidate_mask)
            if candidate_indices.size == 0:
                continue

            topk_per_scale = self.post_config.candidate_topk_per_scale
            if topk_per_scale is not None and int(topk_per_scale) > 0 and candidate_indices.size > int(topk_per_scale):
                topk = int(topk_per_scale)
                candidate_scores = conf_map[candidate_indices]
                top_local = np.argpartition(candidate_scores, -topk)[-topk:]
                candidate_indices = candidate_indices[top_local]

            yy, xx = np.divmod(candidate_indices, width)
            xx_f = xx.astype(np.float32, copy=False)
            yy_f = yy.astype(np.float32, copy=False)

            x_raw = view[0, :, :].reshape(-1)[candidate_indices]
            y_raw = view[1, :, :].reshape(-1)[candidate_indices]
            w_raw = view[2, :, :].reshape(-1)[candidate_indices]
            h_raw = view[3, :, :].reshape(-1)[candidate_indices]

            cx = (x_raw + xx_f) * stride
            cy = (y_raw + yy_f) * stride
            if use_exp_for_wh:
                widths = np.exp(np.clip(w_raw, -20.0, 20.0)).astype(np.float32, copy=False) * stride
                heights = np.exp(np.clip(h_raw, -20.0, 20.0)).astype(np.float32, copy=False) * stride
            else:
                widths = w_raw * stride
                heights = h_raw * stride

            size_mask = (widths >= float(self.post_config.min_box_size)) & (
                heights >= float(self.post_config.min_box_size)
            )
            if not np.any(size_mask):
                continue

            cx = cx[size_mask]
            cy = cy[size_mask]
            widths = widths[size_mask]
            heights = heights[size_mask]
            selected_indices = candidate_indices[size_mask]

            x1 = cx - widths * 0.5
            y1 = cy - heights * 0.5
            x2 = x1 + widths
            y2 = y1 + heights

            bboxes.append(np.stack([x1, y1, x2, y2], axis=1).astype(np.float32, copy=False))
            confidences.append(conf_map[selected_indices].astype(np.float32, copy=False))
            class_ids.append(max_class_id_map[selected_indices].astype(np.int64, copy=False))

        candidate_count = int(sum(boxes.shape[0] for boxes in bboxes))
        log_tensor_debug(
            "decoded_candidate_count",
            np.asarray([candidate_count], dtype=np.float32),
            model="yolox",
            task="detection",
            max_elements=1,
        )
        if not bboxes:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                int(target_h),
                int(target_w),
            )
        return (
            np.concatenate(bboxes, axis=0).astype(np.float32, copy=False),
            np.concatenate(confidences, axis=0).astype(np.float32, copy=False),
            np.concatenate(class_ids, axis=0).astype(np.int64, copy=False),
            int(target_h),
            int(target_w),
        )

    def postprocess(self, model_output: Any) -> Detections:
        outputs = model_output
        if not isinstance(outputs, (list, tuple)):
            raise ValueError("YOLOX expects list/tuple outputs with multi-scale tensors [1,C,H,W]")

        boxes_np, scores_np, labels_np, target_h, target_w = self._decode_candidates(outputs)
        if boxes_np.shape[0] == 0:
            return Detections(boxes=boxes_np, scores=scores_np, labels=labels_np)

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

        log_tensor_debug("boxes_pre_nms", boxes_np, model="yolox", task="pre_nms", max_elements=12)
        log_tensor_debug("scores_pre_nms", scores_np, model="yolox", task="pre_nms", max_elements=12)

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
        keep_indices = batched_nms_xyxy(boxes_np, scores_np, labels_np, float(self.post_config.iou_threshold))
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

        log_tensor_debug("kept_boxes_pre_map", kept_boxes, model="yolox", task="post_nms", max_elements=12)
        log_tensor_debug("kept_scores_pre_map", kept_scores, model="yolox", task="post_nms", max_elements=12)
        log_tensor_debug("kept_labels_pre_map", kept_labels, model="yolox", task="post_nms", max_elements=12)

        # Map kept boxes back to original image coordinates if letterbox used
        if self._transform is not None and kept_boxes.size > 0:
            x1 = kept_boxes[:, 0]
            y1 = kept_boxes[:, 1]
            x2 = kept_boxes[:, 2]
            y2 = kept_boxes[:, 3]
            x1o, y1o = map_coordinates_to_original(x1, y1, self._transform)
            x2o, y2o = map_coordinates_to_original(x2, y2, self._transform)
            final_boxes = np.stack([x1o, y1o, x2o, y2o], axis=1).astype(np.float32)

            # Clip to original image bounds and remove degenerate boxes
            orig_w = float(self._transform.original_size[0])
            orig_h = float(self._transform.original_size[1])
            final_boxes = clip_boxes_xyxy(final_boxes, width=orig_w, height=orig_h)

            widths_o = final_boxes[:, 2] - final_boxes[:, 0]
            heights_o = final_boxes[:, 3] - final_boxes[:, 1]
            valid_o = (widths_o >= 1.0) & (heights_o >= 1.0)
            if not np.any(valid_o):
                return Detections(boxes=np.zeros((0, 4), dtype=np.float32), scores=np.zeros((0,), dtype=np.float32), labels=np.zeros((0,), dtype=np.int64))
            if not np.all(valid_o):
                final_boxes = final_boxes[valid_o]
                kept_scores = kept_scores[valid_o]
                kept_labels = kept_labels[valid_o]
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
            log_tensor_debug("pre_calibration_boxes", pre_calibration, model="yolox", task="calibration", max_elements=12)
            log_tensor_debug("post_calibration_boxes", final_boxes, model="yolox", task="calibration", max_elements=12)
            log_tensor_debug("calibration_flags", calibration_flags, model="yolox", task="calibration", max_elements=12)

        image_w = float(self._transform.original_size[0]) if self._transform is not None else float(target_w)
        image_h = float(self._transform.original_size[1]) if self._transform is not None else float(target_h)

        if final_boxes.size > 0 and (
            self.post_config.min_box_area_ratio_original is not None
            or self.post_config.max_box_area_ratio_original is not None
        ):
            image_area = max(1.0, image_w * image_h)
            fw = final_boxes[:, 2] - final_boxes[:, 0]
            fh = final_boxes[:, 3] - final_boxes[:, 1]
            area = fw * fh
            keep_area = np.ones((final_boxes.shape[0],), dtype=bool)
            if self.post_config.min_box_area_ratio_original is not None:
                min_area = max(1.0, image_area * float(self.post_config.min_box_area_ratio_original))
                keep_area &= area >= min_area
            if self.post_config.max_box_area_ratio_original is not None:
                max_area = max(1.0, image_area * float(self.post_config.max_box_area_ratio_original))
                keep_area &= area <= max_area
            if np.any(keep_area):
                final_boxes = final_boxes[keep_area]
                kept_scores = kept_scores[keep_area]
                kept_labels = kept_labels[keep_area]
            else:
                return Detections(
                    boxes=np.zeros((0, 4), dtype=np.float32),
                    scores=np.zeros((0,), dtype=np.float32),
                    labels=np.zeros((0,), dtype=np.int64),
                )

        if final_boxes.size > 0:
            rank_scores = self._rank_final_boxes(final_boxes, kept_scores, image_w, image_h)
            order = np.argsort(rank_scores)[::-1]
            if self.post_config.final_max_detections is not None:
                final_top = int(self.post_config.final_max_detections)
                if final_top <= 0:
                    return Detections(
                        boxes=np.zeros((0, 4), dtype=np.float32),
                        scores=np.zeros((0,), dtype=np.float32),
                        labels=np.zeros((0,), dtype=np.int64),
                    )
                order = order[:final_top]
            final_boxes = final_boxes[order]
            kept_scores = kept_scores[order]
            kept_labels = kept_labels[order]
            final_boxes = self._shrink_final_boxes_to_area(final_boxes, image_w, image_h)
            final_boxes = self._recover_bottom_right_edge_boxes(final_boxes, image_w, image_h)
            final_boxes = self._trim_top_edge_boxes(final_boxes, image_w, image_h)
            final_boxes = self._expand_narrow_final_boxes(final_boxes, image_w, image_h)

        log_tensor_debug("final_boxes", final_boxes, model="yolox", task="final", max_elements=12)
        log_tensor_debug("final_scores", kept_scores, model="yolox", task="final", max_elements=12)
        log_tensor_debug("final_labels", kept_labels, model="yolox", task="final", max_elements=12)

        return Detections(boxes=final_boxes, scores=kept_scores.astype(np.float32), labels=kept_labels.astype(np.int64))
