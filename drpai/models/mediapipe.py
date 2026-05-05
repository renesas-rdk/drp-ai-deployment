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
    to_rgb: bool = True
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

    def preprocess(self, input_data: Any) -> np.ndarray:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")

        src_h, src_w = self._infer_hw(input_data)
        self._orig_size = (int(src_h), int(src_w))
        self._orig_image = input_data.copy()

        if self.config.input_size is not None and cv2 is not None:
            target_h, target_w = self.config.input_size

            try:
                resized = cv2.resize(input_data, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)
            except Exception:
                # If resize fails, fall back to validating original input
                self._validate_size(input_data)
                resized = input_data
            data = resized.astype(np.float32, copy=False)
        else:
            self._validate_size(input_data)
            data = input_data.astype(np.float32, copy=False)

        if self.config.to_rgb and data.ndim >= 3 and data.shape[-1] == 3:
            data = data[..., ::-1]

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

        try:
            log_tensor_debug("landmarks_tensor", tensors[0], model="mediapipe", task="keypoints", max_elements=24)
        except Exception:
            pass

        landmarks_tensor = np.asarray(tensors[0]).flatten()

        if landmarks_tensor.size < self.num_keypoints * 3:
            # Unexpected size
            return Keypoints(keypoints=np.zeros((0, 0, 2), dtype=np.float32), scores=None)

        input_h, input_w = (self.config.input_size if self.config.input_size is not None else (self.num_keypoints, self.num_keypoints))

        kp_array = np.zeros((1, self.num_keypoints, 2), dtype=np.float32)

        # Confidence scalar (optional)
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

        # Optional second pass on inferred ROI for standalone accuracy (no YOLOX dependency).
        if (
            self.config.enable_refine_pass
            and self.runtime is not None
            and self._orig_image is not None
            and confidence < float(self.config.refine_conf_threshold)
        ):
            refined = self._refine_from_first_pass(first_pass)
            if refined is not None:
                kp_refined, conf_refined, hand_refined = refined
                kp_array[0, :, :] = kp_refined
                confidence = conf_refined
                handedness = hand_refined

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
        if self.config.to_rgb and roi_resized.ndim >= 3 and roi_resized.shape[-1] == 3:
            roi_resized = roi_resized[..., ::-1]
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
