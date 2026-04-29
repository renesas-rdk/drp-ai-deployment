"""Demo application that requires the MERA runtime.

This demo assumes the EdgeCortix `mera` Python package is available and that
MERA deployments exist at the provided paths. It intentionally does not fall
back to any fake runtime — failures to import or initialise MERA will surface
as errors so they can be caught during packaging/deployment for embedded use.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Optional
import numpy as np
import sys
import re

from drpai.model_registry import ModelRegistry
from drpai.types import Keypoints
from drpai.debug import log_tensor_debug
import cv2
from utility import draw_result

# Allow env-style `DEBUG=1` argv token to enable debug; keep other tokens.
_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
if len(sys.argv) > 1:
    _new_args = [sys.argv[0]]
    for _a in sys.argv[1:]:
        m = _ASSIGNMENT_RE.match(_a)
        if m and not _a.startswith("-"):
            k = m.group(1)
            v = m.group(2)
            if k.upper() == "DEBUG":
                try:
                    os.environ.setdefault("DEBUG", v)
                except Exception:
                    pass
            else:
                _new_args.append(_a)
        else:
            _new_args.append(_a)
    # replace in-place to keep references
    sys.argv[:] = _new_args

def _load_image(path: str) -> np.ndarray:
    """Load an image file (JPEG/PNG) and return an HxWx3 uint8 array.

    Uses Pillow; raises a helpful error if it's not installed.
    """
    try:
        from PIL import Image
    except Exception:
        raise RuntimeError("Pillow is required to load images. Install it with 'pip install pillow'.")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im)


def _run_model(name: str, model_path: str, image_path: str) -> None:
    """Create the model by name, attach the default runtime and run inference on the provided image.

    The image (JPEG/PNG) path is provided by the CLI and will be loaded and
    converted to an HxWx3 uint8 numpy array before preprocessing.
    """
    model = ModelRegistry.create(name)
    model.load(model_path)

    img = _load_image(image_path)

    # Preprocess
    t0 = time.perf_counter()
    model_input = model.preprocess(img)
    t1 = time.perf_counter()

    # Inference
    t2 = time.perf_counter()
    raw_output = model.inference(model_input)
    t3 = time.perf_counter()

    # Postprocess
    t4 = time.perf_counter()
    result = model.postprocess(raw_output)
    t5 = time.perf_counter()

    preprocess_ms = (t1 - t0) * 1000.0
    inference_ms = (t3 - t2) * 1000.0
    postprocess_ms = (t5 - t4) * 1000.0
    total_ms = (t5 - t0) * 1000.0

    print(f"{name} result:", result)
    print(f"  Preprocess latency:  {preprocess_ms:.3f} ms")
    print(f"  Inference latency:   {inference_ms:.3f} ms")
    print(f"  Postprocess latency: {postprocess_ms:.3f} ms")
    print(f"  Total process time: {total_ms:.3f} ms")
    try:
        options = {"is_rgb": True, "display_scores": False, "label_map": getattr(model, "label_map", None)}
        draw_img = img.copy()
        # If the model produced keypoints in model input pixel space, resize
        # the input image to the model input size before drawing so coordinates align.
        if isinstance(result, Keypoints):
            target_size = None
            # Prefer model-specific config.input_size when available
            if hasattr(model, "config") and getattr(model.config, "input_size", None) is not None:
                target_size = model.config.input_size
            else:
                try:
                    si = model.get_shape_info().input_shape
                    if si and len(si) >= 2:
                        # heuristics: take last two dims as (H, W)
                        target_size = (int(si[-2]), int(si[-1]))
                except Exception:
                    target_size = None
            if target_size is not None:
                try:
                    # Log the target visualization size for debugging purposes
                    log_tensor_debug("visual_target_size", np.asarray(target_size, dtype=np.int32), model=name, task="visualization")
                except Exception:
                    pass
                th, tw = int(target_size[0]), int(target_size[1])
                try:
                    draw_img = cv2.resize(img.copy(), (tw, th), interpolation=cv2.INTER_LINEAR)
                except Exception:
                    # fallback to original image if resize fails
                    draw_img = img.copy()

        vis = draw_result(draw_img, name, result, options=options)
        base, ext = os.path.splitext(os.path.basename(image_path))
        out_name = f"{base}_{name}_vis{ext}"
        out_path = os.path.join(os.path.dirname(image_path) or ".", out_name)
        if not cv2.imwrite(out_path, vis):
            print(f"Failed to save visualization: {out_path}")
        else:
            print(f"Saved visualization: {out_path}")
    except Exception as e:
        print(f"Visualization failed: {e}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="DRP-AI generic demo")
    parser.add_argument("--model", help="Registered model name (e.g. hrnetv2, yolov8)", required=True)
    parser.add_argument("--model_path", help="Path to model pre-compiled deployment folder", required=True)
    parser.add_argument("--image", help="Path to input image (jpg/png)", required=True)
    args = parser.parse_args(argv)

    _run_model(args.model, args.model_path, args.image)


if __name__ == "__main__":
    main()
