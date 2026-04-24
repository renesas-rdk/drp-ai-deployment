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
    to_rgb: bool = False
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0 / 255.0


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
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)

    def preprocess(self, input_data: Any) -> np.ndarray:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")

        # Resize to configured input size when possible to avoid callers
        # having to pre-resize images. If OpenCV is not available, fall
        # back to validating the input size.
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
        if len(tensors) > 1:
            conf_tensor = np.asarray(tensors[1]).flatten()
            if conf_tensor.size:
                confidence = float(conf_tensor[0])

        for i in range(self.num_keypoints):
            x = float(landmarks_tensor[i * 3 + 0])
            y = float(landmarks_tensor[i * 3 + 1])
            # z = float(landmarks_tensor[i * 3 + 2])  # depth if needed

            # If normalized (0-1), convert to pixel space
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                px = x * float(input_w)
                py = y * float(input_h)
            else:
                px = x
                py = y

            kp_array[0, i, 0] = px
            kp_array[0, i, 1] = py

        scores = np.full((1, self.num_keypoints), confidence, dtype=np.float32)
        return Keypoints(keypoints=kp_array, scores=scores)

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
