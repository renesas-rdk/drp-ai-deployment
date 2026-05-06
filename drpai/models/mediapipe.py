from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import cv2

from ..debug import log_tensor_debug

from ..drp_model import BaseModel
from ..types import Keypoints


@dataclass
class MediaPipePreprocessConfig:
    input_size: Optional[Tuple[int, int]] = (224, 224)
    input_color_space: str = "rgb"
    model_color_space: str = "rgb"
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0 / 255.0
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    imagenet_normalize: bool = False
    # Standalone refinement pass: rerun landmark model on a square ROI inferred
    # from first-pass landmarks when confidence is weak.
    enable_refine_pass: bool = True
    refine_conf_threshold: float = 0.6
    refine_expand_ratio: float = 1.35
    refine_min_side: int = 128
    # Trigger refine even with high confidence when the inferred hand region
    # is small or touches image borders (common standalone failure mode).
    refine_small_hand_area_ratio: float = 0.15
    refine_border_margin: int = 8
    # Refine acceptance policy: avoid replacing a stable first pass with a
    # weaker candidate unless geometry is clearly improved.
    refine_max_conf_drop: float = 0.05
    refine_min_conf_gain: float = 0.02
    refine_penalty_tolerance: float = 2.0
    # Helps stabilize small drift while preserving the model's directionality.
    enable_ulnar_finger_regularization: bool = True
    ulnar_regularization_strength: float = 0.30
    # Additional directional correction to reduce outward drift of ring/pinky.
    ring_inward_pull: float = 0.12
    little_inward_pull: float = 0.12


@dataclass
class MediaPipePostprocessConfig:
    score_threshold: float = 0.0


class MediaPipeHandLandmarkModel(BaseModel):
    """Python port of the MediaPipe hand landmark postprocessor.

    Returns `Keypoints` with landmark coordinates in model input pixel space.
    """

    def __init__(
        self,
        *,
        runtime: Optional[Any] = None,
        config: Optional[MediaPipePreprocessConfig] = None,
        post_config: Optional[MediaPipePostprocessConfig] = None,
        model_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config or MediaPipePreprocessConfig()
        self.post_config = post_config or MediaPipePostprocessConfig()
        self.num_keypoints = 21
        self._orig_size: Optional[Tuple[int, int]] = None  # (h, w)
        self._orig_image: Optional[np.ndarray] = None
        self.last_handedness: float = 0.5
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)

    def _debug_tensor(self, name: str, arr: Any, *, max_elements: int) -> None:
        log_tensor_debug(name, arr, model="mediapipe", task="keypoints", max_elements=max_elements)

    def preprocess(self, input_data: Any) -> np.ndarray:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")

        src_h, src_w = self._infer_hw(input_data)
        self._orig_size = (int(src_h), int(src_w))
        self._orig_image = input_data.copy()

        if self.config.input_size is not None:
            target_h, target_w = self.config.input_size

            try:
                resized = cv2.resize(input_data, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)
            except cv2.error:
                # If resize fails, fall back to validating original input
                self._validate_size(input_data)
                resized = input_data
            data = resized.astype(np.float32, copy=False)
        else:
            self._validate_size(input_data)
            data = input_data.astype(np.float32, copy=False)

        data = self._convert_color_space(
            data,
            input_color_space=self.config.input_color_space,
            model_color_space=self.config.model_color_space,
        )

        if self.config.scale is not None:
            data = data * float(self.config.scale)

        if self.config.imagenet_normalize and data.ndim == 3 and data.shape[-1] == 3:
            mean = np.asarray(self.config.mean, dtype=np.float32).reshape(1, 1, 3)
            std = np.asarray(self.config.std, dtype=np.float32).reshape(1, 1, 3)
            data = (data - mean) / std

        data = self._to_chw_if_needed(data)
        data = self._add_batch_if_needed(data)
        return data

    def postprocess(self, model_output: Any) -> Keypoints:
        # Dict passthrough
        if isinstance(model_output, dict):
            landmarks = np.asarray(model_output.get("landmarks"))
            scores = model_output.get("scores")
            scores = np.asarray(scores) if scores is not None else None
            return Keypoints(keypoints=landmarks, scores=scores)

        tensors = model_output if isinstance(model_output, (list, tuple)) else [model_output]

        if not tensors:
            return Keypoints(keypoints=np.zeros((0, 0, 2), dtype=np.float32), scores=None)

        self._debug_tensor("landmarks_tensor", tensors[0], max_elements=24)

        landmarks_tensor = np.asarray(tensors[0]).flatten()

        if landmarks_tensor.size < self.num_keypoints * 3:
            # Unexpected size
            return Keypoints(keypoints=np.zeros((0, 0, 2), dtype=np.float32), scores=None)

        input_h, input_w = (self.config.input_size if self.config.input_size is not None else (self.num_keypoints, self.num_keypoints))

        kp_array = np.zeros((1, self.num_keypoints, 2), dtype=np.float32)

        # Confidence scalar
        confidence = 0.0
        handedness = 0.5
        if len(tensors) > 1:
            conf_tensor = np.asarray(tensors[1]).flatten()
            if conf_tensor.size:
                confidence = float(conf_tensor[0])
        if len(tensors) > 2:
            hand_tensor = np.asarray(tensors[2]).flatten()
            if hand_tensor.size:
                handedness = float(hand_tensor[0])
        self.last_handedness = handedness

        # First-pass mapping from full frame
        first_pass = self._map_to_original(
            landmarks_tensor=landmarks_tensor,
            in_h=input_h,
            in_w=input_w,
            roi_xywh=None,
        )
        kp_array[0, :, :] = first_pass

        # Second pass on inferred ROI for standalone accuracy.
        if self._should_run_refine(first_pass, confidence):
            bbox_ratio, touches_border = self._bbox_stats(first_pass)
            self._debug_tensor(
                "refine_trigger",
                np.asarray([confidence, bbox_ratio, float(touches_border)], dtype=np.float32),
                max_elements=3,
            )
            refined = self._refine_from_first_pass(first_pass)
            if refined is not None:
                kp_refined, conf_refined, hand_refined = refined
                if self._should_accept_refine(first_pass, confidence, kp_refined, conf_refined):
                    kp_array[0, :, :] = kp_refined
                    confidence = conf_refined
                    handedness = hand_refined
                    self._debug_tensor("refine_accept", np.asarray([conf_refined], dtype=np.float32), max_elements=1)
                else:
                    self._debug_tensor(
                        "refine_reject",
                        np.asarray([confidence, conf_refined], dtype=np.float32),
                        max_elements=2,
                    )

        if self.config.enable_ulnar_finger_regularization:
            kp_array[0, :, :] = self._regularize_ulnar_fingers(kp_array[0, :, :])

        scores = np.full((1, self.num_keypoints), confidence, dtype=np.float32)
        return Keypoints(keypoints=kp_array, scores=scores)

    def _map_to_original(
        self,
        *,
        landmarks_tensor: np.ndarray,
        in_h: int,
        in_w: int,
        roi_xywh: Optional[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        coords = np.zeros((self.num_keypoints, 2), dtype=np.float32)
        if self._orig_size is None:
            return coords
        orig_h, orig_w = self._orig_size

        for i in range(self.num_keypoints):
            x = float(landmarks_tensor[i * 3 + 0])
            y = float(landmarks_tensor[i * 3 + 1])

            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                px = x * float(in_w)
                py = y * float(in_h)
            else:
                px = x
                py = y

            if roi_xywh is None:
                px = px * (float(orig_w) / float(in_w))
                py = py * (float(orig_h) / float(in_h))
            else:
                rx, ry, rw, rh = roi_xywh
                px = float(rx) + px * (float(rw) / float(in_w))
                py = float(ry) + py * (float(rh) / float(in_h))

            coords[i, 0] = float(np.clip(px, 0.0, max(0.0, float(orig_w - 1))))
            coords[i, 1] = float(np.clip(py, 0.0, max(0.0, float(orig_h - 1))))

        return coords

    def _should_run_refine(self, first_pass: np.ndarray, confidence: float) -> bool:
        if not self.config.enable_refine_pass:
            return False
        if self.runtime is None or self._orig_image is None or self._orig_size is None:
            return False

        if confidence < float(self.config.refine_conf_threshold):
            return True

        bbox_ratio, touches_border = self._bbox_stats(first_pass)
        if bbox_ratio < float(self.config.refine_small_hand_area_ratio):
            return True
        if touches_border:
            return True
        return False

    def _should_accept_refine(
        self,
        base_kp: np.ndarray,
        base_conf: float,
        refined_kp: np.ndarray,
        refined_conf: float,
    ) -> bool:
        # Strong confidence gain: accept as long as geometry is not much worse.
        base_pen = self._pose_penalty(base_kp)
        ref_pen = self._pose_penalty(refined_kp)

        if refined_conf >= base_conf + float(self.config.refine_min_conf_gain):
            return ref_pen <= base_pen + float(self.config.refine_penalty_tolerance)

        # Slight confidence drop is allowed only when geometry improves.
        if refined_conf >= base_conf - float(self.config.refine_max_conf_drop):
            return ref_pen + 1e-6 < base_pen

        return False

    def _bbox_stats(self, keypoints: np.ndarray) -> Tuple[float, bool]:
        if self._orig_size is None:
            return 1.0, False
        orig_h, orig_w = self._orig_size
        xs = keypoints[:, 0]
        ys = keypoints[:, 1]
        x0 = float(np.min(xs))
        y0 = float(np.min(ys))
        x1 = float(np.max(xs))
        y1 = float(np.max(ys))
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        area_ratio = (bw * bh) / max(1.0, float(orig_w * orig_h))
        m = float(self.config.refine_border_margin)
        touches_border = x0 <= m or y0 <= m or x1 >= float(orig_w - 1) - m or y1 >= float(orig_h - 1) - m
        return float(area_ratio), bool(touches_border)

    def _pose_penalty(self, keypoints: np.ndarray) -> float:
        if self._orig_size is None:
            return 0.0
        orig_h, orig_w = self._orig_size
        wrist = keypoints[0]
        penalty = 0.0

        # Penalize non-monotonic fingertip progression from wrist along each finger.
        finger_chains = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
        for chain in finger_chains:
            d = [float(np.hypot(*(keypoints[i] - wrist))) for i in chain]
            for j in range(len(d) - 1):
                if d[j + 1] < d[j]:
                    penalty += (d[j] - d[j + 1])

        # Penalize points glued near image border.
        margin = float(self.config.refine_border_margin)
        edge_hits = (
            (keypoints[:, 0] <= margin)
            | (keypoints[:, 0] >= float(orig_w - 1) - margin)
            | (keypoints[:, 1] <= margin)
            | (keypoints[:, 1] >= float(orig_h - 1) - margin)
        )
        penalty += float(np.count_nonzero(edge_hits)) * 5.0
        return penalty

    def _regularize_ulnar_fingers(self, keypoints: np.ndarray) -> np.ndarray:
        kp = keypoints.copy()
        s = float(np.clip(self.config.ulnar_regularization_strength, 0.0, 1.0))
        if s <= 1e-6:
            return kp

        # Reference segment lengths from index and middle fingers.
        ref_pairs = ((5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12))
        ref_lens = []
        for a, b in ref_pairs:
            ref_lens.append(float(np.hypot(*(kp[b] - kp[a]))))
        if any(v <= 1e-6 for v in ref_lens):
            return kp
        ref_seg = (
            0.5 * (ref_lens[0] + ref_lens[3]),
            0.5 * (ref_lens[1] + ref_lens[4]),
            0.5 * (ref_lens[2] + ref_lens[5]),
        )

        def _apply_chain(chain: Tuple[int, int, int, int]) -> None:
            nonlocal kp
            for j, (p_idx, c_idx) in enumerate(((chain[0], chain[1]), (chain[1], chain[2]), (chain[2], chain[3]))):
                parent = kp[p_idx]
                child = kp[c_idx]
                v = child - parent
                cur = float(np.hypot(v[0], v[1]))
                if cur <= 1e-6:
                    # fallback direction: from wrist to parent
                    wrist_v = parent - kp[0]
                    cur = float(np.hypot(wrist_v[0], wrist_v[1]))
                    if cur <= 1e-6:
                        continue
                    u = wrist_v / cur
                    cur = ref_seg[j]
                else:
                    u = v / cur

                target_len = (1.0 - s) * cur + s * ref_seg[j]
                kp[c_idx] = parent + u * target_len

        _apply_chain((13, 14, 15, 16))
        _apply_chain((17, 18, 19, 20))

        # Directional inward pull to counter recurring outward bias on ulnar fingers in standalone mode.
        ring_pull = float(np.clip(self.config.ring_inward_pull, 0.0, 0.5))
        little_pull = float(np.clip(self.config.little_inward_pull, 0.0, 0.6))

        # Joint-wise scaling.
        scales = (0.6, 0.9, 1.1, 1.2)
        ring_ids = (13, 14, 15, 16)
        little_ids = (17, 18, 19, 20)
        middle_ids = (9, 10, 11, 12)

        for t, (r_i, l_i, m_i) in enumerate(zip(ring_ids, little_ids, middle_ids)):
            rs = ring_pull * scales[t]
            ls = little_pull * scales[t]

            kp[r_i] = kp[r_i] + rs * (kp[m_i] - kp[r_i])
            kp[l_i] = kp[l_i] + ls * (kp[r_i] - kp[l_i])

        if self._orig_size is not None:
            oh, ow = self._orig_size
            kp[:, 0] = np.clip(kp[:, 0], 0.0, max(0.0, float(ow - 1)))
            kp[:, 1] = np.clip(kp[:, 1], 0.0, max(0.0, float(oh - 1)))
        return kp

    def _refine_from_first_pass(
        self, first_pass: np.ndarray
    ) -> Optional[Tuple[np.ndarray, float, float]]:
        if self._orig_image is None or self._orig_size is None or self.config.input_size is None:
            return None
        orig_h, orig_w = self._orig_size

        xs = first_pass[:, 0]
        ys = first_pass[:, 1]
        x0 = float(np.min(xs))
        y0 = float(np.min(ys))
        x1 = float(np.max(xs))
        y1 = float(np.max(ys))
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        side = max(bw, bh) * float(self.config.refine_expand_ratio)
        side = max(side, float(self.config.refine_min_side))

        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        rx = int(round(cx - 0.5 * side))
        ry = int(round(cy - 0.5 * side))
        rw = int(round(side))
        rh = int(round(side))

        if rx < 0:
            rw += rx
            rx = 0
        if ry < 0:
            rh += ry
            ry = 0
        rw = min(rw, orig_w - rx)
        rh = min(rh, orig_h - ry)
        if rw <= 8 or rh <= 8:
            return None

        roi = self._orig_image[ry : ry + rh, rx : rx + rw]
        if roi.size == 0:
            return None

        target_h, target_w = self.config.input_size
        roi_resized = cv2.resize(roi, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR).astype(
            np.float32, copy=False
        )
        roi_resized = self._convert_color_space(
            roi_resized,
            input_color_space=self.config.input_color_space,
            model_color_space=self.config.model_color_space,
        )
        if self.config.scale is not None:
            roi_resized = roi_resized * float(self.config.scale)
        if self.config.imagenet_normalize and roi_resized.ndim == 3 and roi_resized.shape[-1] == 3:
            mean = np.asarray(self.config.mean, dtype=np.float32).reshape(1, 1, 3)
            std = np.asarray(self.config.std, dtype=np.float32).reshape(1, 1, 3)
            roi_resized = (roi_resized - mean) / std

        model_input = self._to_chw_if_needed(roi_resized)
        model_input = self._add_batch_if_needed(model_input)

        tensors2 = self.runtime.infer(model_input)
        tensors2 = tensors2 if isinstance(tensors2, (list, tuple)) else [tensors2]
        if not tensors2:
            return None
        lm2 = np.asarray(tensors2[0]).flatten()
        if lm2.size < self.num_keypoints * 3:
            return None

        conf2 = 0.0
        hand2 = 0.5
        if len(tensors2) > 1:
            c2 = np.asarray(tensors2[1]).flatten()
            if c2.size:
                conf2 = float(c2[0])
        if len(tensors2) > 2:
            h2 = np.asarray(tensors2[2]).flatten()
            if h2.size:
                hand2 = float(h2[0])

        mapped2 = self._map_to_original(landmarks_tensor=lm2, in_h=target_h, in_w=target_w, roi_xywh=(rx, ry, rw, rh))
        return mapped2, conf2, hand2

    # Reuse helpers
    def _to_chw_if_needed(self, data: np.ndarray) -> np.ndarray:
        if not self.config.to_chw:
            return data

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
        if self.config.add_batch_dim and data.ndim == 3:
            return np.expand_dims(data, axis=0)
        return data

    def _validate_size(self, data: np.ndarray) -> None:
        if self.config.input_size is None:
            return
        target_h, target_w = self.config.input_size
        height, width = self._infer_hw(data)
        if (height, width) != (target_h, target_w):
            raise ValueError(
                f"Expected input size {(target_h, target_w)}, got {(height, width)}. "
                "Provide pre-resized input or override the preprocessor."
            )

    def _infer_hw(self, data: np.ndarray) -> tuple[int, int]:
        if data.ndim == 2:
            return data.shape[0], data.shape[1]
        if data.ndim == 3:
            if data.shape[-1] in (1, 3):
                return data.shape[0], data.shape[1]
            return data.shape[1], data.shape[2]
        if data.ndim == 4:
            if data.shape[-1] in (1, 3):
                return data.shape[1], data.shape[2]
            return data.shape[2], data.shape[3]
        raise ValueError("Unsupported input shape for size inference")
