from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import cv2

from ..drp_model import BaseModel
from ..types import Keypoints
from ..debug import log_tensor_debug
from ..utils import TransformParams, map_coordinates_to_original


@dataclass
class HRNetV2PreprocessConfig:
    input_size: Optional[Tuple[int, int]] = (256, 256)
    to_rgb: bool = False
    to_chw: bool = True
    add_batch_dim: bool = True
    scale: float = 1.0 / 255.0


@dataclass
class HRNetV2PostprocessConfig:
    score_threshold: float = 0.0


class HRNetV2Model(BaseModel):
    """Single-class HRNetV2 model encapsulating preprocess/postprocess logic."""

    def __init__(
        self,
        *,
        runtime: Optional[Any] = None,
        config: Optional[HRNetV2PreprocessConfig] = None,
        post_config: Optional[HRNetV2PostprocessConfig] = None,
        model_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config or HRNetV2PreprocessConfig()
        self.post_config = post_config or HRNetV2PostprocessConfig()
        self._transform: Optional[TransformParams] = None
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)

    def preprocess(self, input_data: Any) -> np.ndarray:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")
        src_h, src_w = self._infer_hw(input_data)
        self._transform = TransformParams(
            original_size=(float(src_w), float(src_h)),
            original_roi=(0.0, 0.0, float(src_w), float(src_h)),
            preprocessed_roi_scale=1.0,
            preprocessed_roi_padding=(0.0, 0.0, 0.0, 0.0),
            sw_preprocess=True,
            processed=True,
        )

        data = self._resize_if_needed(input_data)
        self._validate_size(data)

        data = data.astype(np.float32, copy=False)

        if self.config.to_rgb and data.ndim >= 3 and data.shape[-1] == 3:
            data = data[..., ::-1]

        if self.config.scale is not None:
            data = data * float(self.config.scale)

        data = self._to_chw_if_needed(data)
        data = self._add_batch_if_needed(data)
        return data

    def postprocess(self, model_output: Any) -> Keypoints:
        keypoints, scores = self._extract_keypoints(model_output)
        if self._transform is not None and keypoints.size:
            x_m, y_m = map_coordinates_to_original(keypoints[..., 0], keypoints[..., 1], self._transform)
            keypoints = keypoints.copy()
            keypoints[..., 0] = x_m
            keypoints[..., 1] = y_m
        if scores is not None and scores.size:
            mask = scores >= self.post_config.score_threshold
            if scores.ndim == 2:
                keypoints = keypoints * mask[..., None]
            else:
                keypoints = keypoints[mask]
                scores = scores[mask]
        return Keypoints(keypoints=keypoints, scores=scores)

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

    def _resize_if_needed(self, data: np.ndarray) -> np.ndarray:
        if self.config.input_size is None:
            return data
        if cv2 is None:
            return data

        target_h, target_w = self.config.input_size
        src_h, src_w = self._infer_hw(data)
        if (src_h, src_w) == (target_h, target_w):
            return data

        if data.ndim == 2:
            src = data
        elif data.ndim == 3 and data.shape[-1] in (1, 3):
            src = data
        else:
            return data

        r = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
        new_w = int(round(src_w * r))
        new_h = int(round(src_h * r))
        pad_w = int(target_w - new_w)
        pad_h = int(target_h - new_h)
        left = pad_w // 2
        top = pad_h // 2

        resized = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if src.ndim == 3:
            result = np.full((target_h, target_w, src.shape[2]), 114, dtype=src.dtype)
            result[top : top + new_h, left : left + new_w, :] = resized
        else:
            result = np.full((target_h, target_w), 114, dtype=src.dtype)
            result[top : top + new_h, left : left + new_w] = resized

        self._transform = TransformParams(
            original_size=(float(src_w), float(src_h)),
            original_roi=(0.0, 0.0, float(src_w), float(src_h)),
            preprocessed_roi_scale=float(r),
            preprocessed_roi_padding=(float(left), float(top), 0.0, 0.0),
            sw_preprocess=True,
            processed=True,
        )
        return result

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

    def _extract_keypoints(self, model_output: Any) -> tuple[np.ndarray, Optional[np.ndarray]]:
        # Accept common container wrappers
        if isinstance(model_output, dict):
            keypoints = np.asarray(model_output.get("keypoints"))
            scores = model_output.get("scores")
            scores_arr = np.asarray(scores) if scores is not None else None
            return keypoints, scores_arr

        if isinstance(model_output, (list, tuple)):
            if len(model_output) == 0:
                raise ValueError("HRNetV2 postprocess received empty output list/tuple")
            # Prefer the first output if runtime returned multiple tensors
            model_output = model_output[0]

        data = np.asarray(model_output)

        # Already-provided coordinates: (K,2/3) -> (1,K,2) or (N,K,2/3)
        if data.ndim == 2 and data.shape[1] in (2, 3):
            keypoints = data[:, :2]
            scores = data[:, 2] if data.shape[1] == 3 else None
            return keypoints[None, ...], scores[None, ...] if scores is not None else None
        if data.ndim == 3 and data.shape[2] in (2, 3):
            keypoints = data[..., :2]
            scores = data[..., 2] if data.shape[2] == 3 else None
            return keypoints, scores

        # Heatmap-like outputs: try to decode (K,H,W), (H,W,K), (N,K,H,W), (N,H,W,K)
        if data.ndim in (3, 4):
            try:
                keypoints, scores = self._heatmap_to_keypoints(data)
                return keypoints, scores
            except Exception:
                # fall through to a clearer error below
                pass

        raise ValueError(
            f"HRNetV2 postprocess expects shape (K,2/3) or (N,K,2/3) or dict/heatmap-like; got array shape {getattr(data, 'shape', None)}, dtype {getattr(data, 'dtype', None)}"
        )

    def _heatmap_to_keypoints(self, heatmaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert heatmap tensor(s) to keypoint coordinates and scores.

        Supports (K,H,W), (H,W,K), (N,K,H,W) and (N,H,W,K). Returns keypoints as
        `(N,K,2)` and scores as `(N,K)` (N==1 for non-batched inputs).
        """
        arr = np.asarray(heatmaps)
        try:
            log_tensor_debug("heatmap_tensor", arr, model="hrnetv2", task="keypoints", max_elements=16)
        except Exception:
            pass
        if arr.ndim == 3:
            # Prefer layout by shape heuristic when unambiguous:
            # (K,H,W) usually has H==W and K!=H.
            if arr.shape[1] == arr.shape[2] and arr.shape[0] != arr.shape[1]:
                return self._heatmap_flat_to_coords(arr)
            # (H,W,K) usually has H==W and K!=H.
            if arr.shape[0] == arr.shape[1] and arr.shape[2] != arr.shape[0]:
                return self._heatmap_flat_to_coords(np.transpose(arr, (2, 0, 1)))

            # Try (K,H,W)
            try:
                coords1, scores1 = self._heatmap_flat_to_coords(arr)
            except Exception:
                coords1, scores1 = None, None

            # Try (H,W,K) -> transpose to (K,H,W)
            try:
                trans = np.transpose(arr, (2, 0, 1))
                coords2, scores2 = self._heatmap_flat_to_coords(trans)
            except Exception:
                coords2, scores2 = None, None

            # Choose the candidate with higher total confidence when available
            sum1 = float(np.nansum(scores1)) if scores1 is not None else -np.inf
            sum2 = float(np.nansum(scores2)) if scores2 is not None else -np.inf
            if sum2 > sum1:
                return coords2, scores2
            if sum1 > -np.inf:
                return coords1, scores1
            raise ValueError("Unable to interpret 3D output as heatmaps or keypoints")

        if arr.ndim == 4:
            # Prefer layout by shape heuristic when unambiguous:
            # (N,K,H,W) usually has H==W and K!=H.
            if arr.shape[2] == arr.shape[3] and arr.shape[1] != arr.shape[2]:
                return self._heatmap_batch_flat_to_coords(arr)
            # (N,H,W,K) usually has H==W and K!=H.
            if arr.shape[1] == arr.shape[2] and arr.shape[3] != arr.shape[1]:
                return self._heatmap_batch_flat_to_coords(np.transpose(arr, (0, 3, 1, 2)))

            # Try (N,K,H,W)
            try:
                coords1, scores1 = self._heatmap_batch_flat_to_coords(arr)
            except Exception:
                coords1, scores1 = None, None

            # Try (N,H,W,K) -> transpose to (N,K,H,W)
            try:
                trans = np.transpose(arr, (0, 3, 1, 2))
                coords2, scores2 = self._heatmap_batch_flat_to_coords(trans)
            except Exception:
                coords2, scores2 = None, None

            sum1 = float(np.nansum(scores1)) if scores1 is not None else -np.inf
            sum2 = float(np.nansum(scores2)) if scores2 is not None else -np.inf
            if sum2 > sum1:
                return coords2, scores2
            if sum1 > -np.inf:
                return coords1, scores1
            raise ValueError("Unable to interpret 4D output as heatmaps or keypoints")

        raise ValueError("Heatmap conversion expects a 3D or 4D tensor")

    def _heatmap_flat_to_coords(self, hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert (K,H,W) heatmaps to (1,K,2) coords and (1,K) scores.

        Uses hard argmax per keypoint channel. This is more stable for sparse
        quantized heatmaps than spatial soft-argmax, which can collapse
        coordinates toward the heatmap center when activations are near-uniform.
        """
        if hm.ndim != 3:
            raise ValueError("Expected 3D heatmap (K,H,W)")
        K, H, W = hm.shape
        flat = hm.reshape(K, -1).astype(np.float32)
        idx = np.argmax(flat, axis=1).astype(np.int64)
        scores = flat[np.arange(K), idx].astype(np.float32)
        xs = (idx % W).astype(np.float32)
        ys = (idx // W).astype(np.float32)
        coords = np.stack([xs, ys], axis=1).astype(np.float32)

        # Map heatmap coordinates to model-input pixel space.
        if self.config.input_size is not None:
            in_h, in_w = self.config.input_size
            sx = float(in_w) / float(W)
            sy = float(in_h) / float(H)
            coords[:, 0] *= sx
            coords[:, 1] *= sy

        return coords[None, ...], scores[None, ...]

    def _heatmap_batch_flat_to_coords(self, hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert (N,K,H,W) heatmaps to (N,K,2) coords and (N,K) scores."""
        if hm.ndim != 4:
            raise ValueError("Expected 4D heatmap (N,K,H,W)")
        N, K, H, W = hm.shape
        flat = hm.reshape(N, K, -1).astype(np.float32)
        idx = np.argmax(flat, axis=2).astype(np.int64)
        n_idx = np.arange(N)[:, None]
        k_idx = np.arange(K)[None, :]
        scores = flat[n_idx, k_idx, idx].astype(np.float32)
        xs = (idx % W).astype(np.float32)
        ys = (idx // W).astype(np.float32)
        coords = np.stack([xs, ys], axis=2).astype(np.float32)

        # Map heatmap coordinates to model-input pixel space.
        if self.config.input_size is not None:
            in_h, in_w = self.config.input_size
            sx = float(in_w) / float(W)
            sy = float(in_h) / float(H)
            coords[..., 0] *= sx
            coords[..., 1] *= sy

        return coords, scores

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
