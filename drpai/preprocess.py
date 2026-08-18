from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import cv2

from .utils import TransformParams


@dataclass(frozen=True)
class LetterboxResult:
    """Output of `letterbox_resize`, including the geometry to invert it.

    Attributes:
        image: The resized and padded image at the target size.
        scale: Isotropic factor applied to the source image.
        left: Padding added on the left, in target pixels.
        top: Padding added on the top, in target pixels.
        new_size: Size of the resized content before padding, as (height, width).
    """

    image: np.ndarray
    scale: float
    left: int
    top: int
    new_size: Tuple[int, int]


def ensure_numpy_array(input_data: object, *, name: str = "input_data") -> np.ndarray:
    """Assert that the input is a numpy array and return it unchanged.

    Models should call this at the top of `preprocess`. The board runner invokes
    `preprocess` directly rather than through `BaseModel.run`, so the base
    class's own input validation never fires in the orchestrated flow.

    Args:
        input_data: Value to check.
        name: Name used in the error message.

    Returns:
        The same object, typed as `np.ndarray`.

    Raises:
        TypeError: If `input_data` is not a numpy array.
    """
    if not isinstance(input_data, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")
    return input_data


def infer_hw(data: np.ndarray) -> tuple[int, int]:
    """Infer the height and width of an image tensor of unknown layout.

    Handles HW, HWC, CHW, NHWC and NCHW by treating a trailing extent of 1 or 3
    as a channel axis. A 3-channel image whose spatial size is also 3 would be
    ambiguous, but that does not occur in practice.

    Args:
        data: Image tensor with 2, 3 or 4 dimensions.

    Returns:
        Tuple of `(height, width)`.

    Raises:
        ValueError: If the array has an unsupported number of dimensions.
    """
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
    """Check that a tensor's spatial size matches the model's input size.

    Args:
        data: Image tensor in any supported layout.
        input_size: Expected size as (height, width). `None` skips the check.

    Raises:
        ValueError: If the inferred size differs from `input_size`.
    """
    if input_size is None:
        return
    target_h, target_w = input_size
    height, width = infer_hw(data)
    if (height, width) != (target_h, target_w):
        raise ValueError(f"Expected input size {(target_h, target_w)}, got {(height, width)}")


def letterbox_resize(input_data: np.ndarray, target_size: Tuple[int, int], *, pad_value: float = 114.0) -> LetterboxResult:
    """Resize an image to the target size preserving aspect ratio, then pad.

    The content is scaled by a single factor and centered, with the remaining
    border filled with `pad_value`. Because the scale is isotropic, the result
    can be inverted through `TransformParams` — see `build_letterbox_transform`.
    This is the usual choice for detection models, which are trained this way.

    Args:
        input_data: Source image, HW or HWC.
        target_size: Output size as (height, width).
        pad_value: Fill value for the border. 114 is the YOLO convention.

    Returns:
        A `LetterboxResult` holding the padded image plus the scale and offsets
        needed to map coordinates back. Padding is skipped when the aspect ratio
        already matches, and the resize is skipped when the size already
        matches.
    """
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
    """Convert an HWC image to the model tensor layout with fewer temporaries.

    Combines colour-space swap, float32 cast, scaling, CHW transpose and batch
    dimension into a single pass, writing directly into one preallocated output
    buffer on the common HWC-to-CHW path. Prefer this over a hand-rolled
    `astype`/`transpose`/multiply chain: preprocessing runs inside the measured
    latency window, where the intermediate copies show up.

    Args:
        image: Source image, HWC with 1 or 3 channels, or an already-CHW tensor.
        scale: Multiplicative factor, e.g. `1.0 / 255.0` for a model compiled
            with normalized input. `None` or `1.0` skips the multiply.
        to_chw: Transpose to channel-first layout.
        add_batch_dim: Prepend a batch axis of 1 to a 3-D result.
        input_color_space: Channel order of `image`, `"rgb"` or `"bgr"`. Images
            loaded by the board runner are RGB.
        model_color_space: Channel order the compiled model expects. Channels
            are reversed when it differs from `input_color_space`.

    Returns:
        A float32 tensor in the requested layout.

    Raises:
        ValueError: If either colour space is not `"rgb"` or `"bgr"`.
    """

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
    """Resize an image to the target size, ignoring aspect ratio.

    A squash resize: x and y are scaled independently, so the result cannot be
    inverted through `TransformParams`. Models using this must map coordinates
    back themselves with separate x and y factors, as `hrnetv2` does. Use it
    when the model was calibrated on squashed input.

    Args:
        input_data: Source image, HW or HWC.
        input_size: Target size as (height, width). `None` returns the input
            unchanged.

    Returns:
        The resized image, or the input unchanged when it is already the right
        size, when `cv2` is unavailable, or when the layout is not a plain
        2-D/3-D image.
    """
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
    """Transpose an image tensor to channel-first layout if it is not already.

    Detects the current layout from which axis has extent 3, so calling it on an
    already-CHW tensor is a no-op rather than a corruption.

    Args:
        data: Image tensor, 3-D (HWC or CHW) or 4-D (NHWC or NCHW).
        enabled: When `False`, return the input untouched.

    Returns:
        The tensor in CHW or NCHW layout.

    Raises:
        ValueError: If the layout cannot be identified, e.g. a channel count
            that is neither 3 nor in a recognizable position.
    """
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
    """Prepend a batch axis of 1 to a 3-D tensor.

    Args:
        data: Image tensor. Only a 3-D tensor is modified.
        enabled: When `False`, return the input untouched.

    Returns:
        A 4-D tensor, or the input unchanged if it was not 3-D.
    """
    if enabled and data.ndim == 3:
        return np.expand_dims(data, axis=0)
    return data


def build_letterbox_transform(orig_w: int, orig_h: int, *, scale: float, left: int, top: int) -> TransformParams:
    """Build the inverse-mapping parameters for a letterbox preprocess.

    Call this in `preprocess` with the fields of the `LetterboxResult`, store the
    return value on the model instance, and pass it to
    `map_coordinates_to_original` in `postprocess`.

    Args:
        orig_w: Source image width in pixels.
        orig_h: Source image height in pixels.
        scale: Isotropic resize factor from `LetterboxResult.scale`.
        left: Left padding from `LetterboxResult.left`.
        top: Top padding from `LetterboxResult.top`.

    Returns:
        A `TransformParams` describing a whole-frame software letterbox, with the
        ROI covering the full source image.
    """
    return TransformParams(
        original_size=(float(orig_w), float(orig_h)),
        original_roi=(0.0, 0.0, float(orig_w), float(orig_h)),
        preprocessed_roi_scale=float(scale),
        preprocessed_roi_padding=(float(left), float(top), 0.0, 0.0),
        sw_preprocess=True,
        processed=True,
    )
