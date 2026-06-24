from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import cv2

from .utils import TransformParams


@dataclass(frozen=True)
class LetterboxResult:
    image: np.ndarray
    scale: float
    left: int
    top: int
    new_size: Tuple[int, int]


def ensure_numpy_array(input_data: object, *, name: str = "input_data") -> np.ndarray:
    if not isinstance(input_data, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")
    return input_data


def infer_hw(data: np.ndarray) -> tuple[int, int]:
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


def validate_input_size(data: np.ndarray, input_size: Optional[Tuple[int, int]]) -> None:
    if input_size is None:
        return
    target_h, target_w = input_size
    height, width = infer_hw(data)
    if (height, width) != (target_h, target_w):
        raise ValueError(f"Expected input size {(target_h, target_w)}, got {(height, width)}")


def letterbox_resize(input_data: np.ndarray, target_size: Tuple[int, int], *, pad_value: float = 114.0) -> LetterboxResult:
    target_h, target_w = target_size
    orig_h, orig_w = input_data.shape[0], input_data.shape[1]

    r = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * r))
    new_h = int(round(orig_h * r))
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    left = pad_w // 2
    top = pad_h // 2

    if (new_h, new_w) == (orig_h, orig_w):
        resized = input_data
    else:
        resized = cv2.resize(input_data, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    if pad_w == 0 and pad_h == 0:
        return LetterboxResult(
            image=resized,
            scale=float(r),
            left=int(left),
            top=int(top),
            new_size=(int(new_h), int(new_w)),
        )

    if input_data.ndim == 3:
        result = np.full((target_h, target_w, input_data.shape[2]), pad_value, dtype=resized.dtype)
        result[top : top + new_h, left : left + new_w, :] = resized
    else:
        result = np.full((target_h, target_w), pad_value, dtype=resized.dtype)
        result[top : top + new_h, left : left + new_w] = resized

    return LetterboxResult(image=result, scale=float(r), left=int(left), top=int(top), new_size=(int(new_h), int(new_w)))


def format_image_for_model(
    image: np.ndarray,
    *,
    scale: Optional[float],
    to_chw: bool,
    add_batch_dim: bool,
    input_color_space: str = "rgb",
    model_color_space: str = "rgb",
) -> np.ndarray:
    """Convert an HWC image to the model tensor layout with fewer temporaries."""

    src = str(input_color_space).strip().lower()
    dst = str(model_color_space).strip().lower()
    if src not in ("rgb", "bgr"):
        raise ValueError(f"Unsupported input_color_space '{input_color_space}', expected 'rgb' or 'bgr'")
    if dst not in ("rgb", "bgr"):
        raise ValueError(f"Unsupported model_color_space '{model_color_space}', expected 'rgb' or 'bgr'")

    scale_f = None if scale is None else float(scale)
    if to_chw and image.ndim == 3 and image.shape[-1] in (1, 3):
        h, w, c = image.shape
        out = np.empty((c, h, w), dtype=np.float32)
        if c == 3:
            channel_order = (2, 1, 0) if src != dst else (0, 1, 2)
        else:
            channel_order = (0,)

        for out_channel, in_channel in enumerate(channel_order):
            src_plane = image[:, :, in_channel]
            if scale_f is None or scale_f == 1.0:
                out[out_channel, :, :] = src_plane
            else:
                np.multiply(src_plane, np.float32(scale_f), out=out[out_channel, :, :], casting="unsafe")
        data: np.ndarray = out
    else:
        data = image.astype(np.float32, copy=False)
        if image.ndim == 3 and image.shape[-1] == 3 and src != dst:
            data = data[..., ::-1]
        if scale_f is not None and scale_f != 1.0:
            data = data * scale_f
        if to_chw:
            data = convert_to_chw_if_needed(data, enabled=True)

    if add_batch_dim and data.ndim == 3:
        data = np.expand_dims(data, axis=0)
    return data


def direct_resize_if_needed(input_data: np.ndarray, input_size: Optional[Tuple[int, int]]) -> np.ndarray:
    if input_size is None:
        return input_data
    if cv2 is None:
        return input_data

    target_h, target_w = input_size
    src_h, src_w = infer_hw(input_data)
    if (src_h, src_w) == (target_h, target_w):
        return input_data

    if input_data.ndim == 2:
        return cv2.resize(input_data, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)
    if input_data.ndim == 3 and input_data.shape[-1] in (1, 3):
        return cv2.resize(input_data, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)
    return input_data


def convert_to_chw_if_needed(data: np.ndarray, *, enabled: bool = True) -> np.ndarray:
    if not enabled:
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


def add_batch_dim_if_needed(data: np.ndarray, *, enabled: bool = True) -> np.ndarray:
    if enabled and data.ndim == 3:
        return np.expand_dims(data, axis=0)
    return data


def build_letterbox_transform(orig_w: int, orig_h: int, *, scale: float, left: int, top: int) -> TransformParams:
    return TransformParams(
        original_size=(float(orig_w), float(orig_h)),
        original_roi=(0.0, 0.0, float(orig_w), float(orig_h)),
        preprocessed_roi_scale=float(scale),
        preprocessed_roi_padding=(float(left), float(top), 0.0, 0.0),
        sw_preprocess=True,
        processed=True,
    )
