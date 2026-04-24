from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from ..drp_model import BaseModel
from ..types import Keypoints
from ..debug import log_tensor_debug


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
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)

    def preprocess(self, input_data: Any) -> np.ndarray:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")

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
        keypoints, scores = self._extract_keypoints(model_output)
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

        Uses a soft-argmax (expectation) over the spatial softmax to produce
        sub-pixel (floating) coordinates rather than integer argmaxes.
        """
        if hm.ndim != 3:
            raise ValueError("Expected 3D heatmap (K,H,W)")
        K, H, W = hm.shape
        # Flatten spatial dims for vectorised processing
        flat = hm.reshape(K, -1).astype(np.float64)

        # Peak scores (pre-softmax) - keep as a simple confidence measure
        scores = np.max(flat, axis=1).astype(np.float32)

        # Softmax for each keypoint over spatial locations (numerically stable)
        max_per_k = np.max(flat, axis=1, keepdims=True)
        exps = np.exp(flat - max_per_k)
        sums = np.sum(exps, axis=1, keepdims=True)
        probs = exps / (sums + 1e-12)

        # Spatial coordinate vectors for flattened indices (row-major: y*W + x)
        xs_flat = np.tile(np.arange(W, dtype=np.float64), H)
        ys_flat = np.repeat(np.arange(H, dtype=np.float64), W)

        xs = probs.dot(xs_flat)
        ys = probs.dot(ys_flat)

        coords = np.stack([xs, ys], axis=1).astype(np.float32)
        return coords[None, ...], scores[None, ...]

    def _heatmap_batch_flat_to_coords(self, hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert (N,K,H,W) heatmaps to (N,K,2) coords and (N,K) scores.

        Uses soft-argmax per (N,K) heatmap to obtain sub-pixel coordinates.
        """
        if hm.ndim != 4:
            raise ValueError("Expected 4D heatmap (N,K,H,W)")
        N, K, H, W = hm.shape
        flat = hm.reshape(N, K, -1).astype(np.float64)

        # Peak scores
        scores = np.max(flat, axis=2).astype(np.float32)

        # Softmax per (n,k)
        max_per = np.max(flat, axis=2, keepdims=True)
        exps = np.exp(flat - max_per)
        sums = np.sum(exps, axis=2, keepdims=True)
        probs = exps / (sums + 1e-12)

        xs_flat = np.tile(np.arange(W, dtype=np.float64), H)
        ys_flat = np.repeat(np.arange(H, dtype=np.float64), W)

        # Compute expectation over spatial positions
        xs = np.einsum('nkw,w->nk', probs, xs_flat).astype(np.float32)
        ys = np.einsum('nkw,w->nk', probs, ys_flat).astype(np.float32)

        coords = np.stack([xs, ys], axis=2)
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
