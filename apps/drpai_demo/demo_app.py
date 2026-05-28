"""Demo application that requires the MERA runtime.

This demo assumes the EdgeCortix `mera` Python package is available and that
MERA deployments exist at the provided paths. It intentionally does not fall
back to any fake runtime — failures to import or initialise MERA will surface
as errors so they can be caught during packaging/deployment for embedded use.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional


def _ensure_repo_root_on_sys_path() -> None:
    """Allow running this file directly without breaking `drpai` imports."""
    if __package__:
        return
    repo_root = Path(__file__).resolve().parents[2]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


_ensure_repo_root_on_sys_path()

def _load_model_entry(model_key: str, models_config: Optional[str]):
    try:
        from .model_config_loader import load_model_entry
    except ImportError:
        from apps.drpai_demo.model_config_loader import load_model_entry
    return load_model_entry(model_key, models_config)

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
                os.environ.setdefault("DEBUG", v)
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
    import numpy as np
    from PIL import Image

    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im)


def _apply_config_overrides(model_name: str, scope: str, cfg_obj: Any, overrides: Optional[dict[str, Any]]) -> None:
    if not overrides:
        return
    if cfg_obj is None:
        raise ValueError(f"Model '{model_name}' does not expose a '{scope}' config object")

    unknown_keys = sorted([k for k in overrides.keys() if not hasattr(cfg_obj, k)])
    if unknown_keys:
        valid_keys = sorted(vars(cfg_obj).keys()) if hasattr(cfg_obj, "__dict__") else []
        valid_text = ", ".join(valid_keys) if valid_keys else "<unknown>"
        raise ValueError(
            f"Unknown {scope} override key(s) for model '{model_name}': {', '.join(unknown_keys)}. "
            f"Valid keys: {valid_text}"
        )

    for key, value in overrides.items():
        setattr(cfg_obj, key, value)


def _run_model(
    name: str,
    model_path: str,
    image_path: str,*,
    label_map: Optional[dict[int, str]] = None,
    model_key: Optional[str] = None,
    preprocess_overrides: Optional[dict[str, Any]] = None,
    postprocess_overrides: Optional[dict[str, Any]] = None,
) -> None:
    """Create the model by name, attach the default runtime and run inference on the provided image.

    The image (JPEG/PNG) path is provided by the CLI and will be loaded and
    converted to an HxWx3 uint8 numpy array before preprocessing.
    """
    import numpy as np
    from drpai.debug import log_tensor_debug
    from drpai.model_registry import ModelRegistry
    from drpai.types import Keypoints

    model_metadata = {"model_key": model_key} if model_key else None
    model = ModelRegistry.create(name, model_metadata=model_metadata)
    _apply_config_overrides(name, "preprocess", getattr(model, "config", None), preprocess_overrides)
    _apply_config_overrides(name, "postprocess", getattr(model, "post_config", None), postprocess_overrides)

    if label_map:
        model.label_map = dict(label_map)
        if getattr(model, "model_metadata", None) is None:
            model.model_metadata = {}
        model.model_metadata["label_map"] = dict(label_map)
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
        import cv2
        try:
            from .utility import draw_result
        except ImportError:
            from apps.drpai_demo.utility import draw_result

        options = {"is_rgb": True, "display_scores": False, "label_map": getattr(model, "label_map", None)}
        draw_img = img.copy()
        # Postprocess should map results back to original image space.
        # Keep visualization on original image coordinates.
        if isinstance(result, Keypoints):
            log_tensor_debug("visual_target_size", np.asarray(img.shape[:2], dtype=np.int32), model=name, task="visualization")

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
    parser.add_argument(
        "--model",
        help="Registered model name (one of: hrnetv2, mediapipe, yolov8_detect, yolov8_obb, yolox)",
        required=True,
    )
    parser.add_argument("--model_path", help="Path to model pre-compiled deployment folder", required=True)
    parser.add_argument("--model_key", help="Model key in models_config.yaml (e.g. yolox_hand)")
    parser.add_argument(
        "--models_config",
        help="Path to models_config.yaml. Defaults to apps/drpai_demo/models_config.yaml",
    )
    parser.add_argument("--image", help="Path to input image (jpg/png)", required=True)
    args = parser.parse_args(argv)

    resolved_model_path = args.model_path
    resolved_label_map: Optional[dict[int, str]] = None
    resolved_preprocess_overrides: Optional[dict[str, Any]] = None
    resolved_postprocess_overrides: Optional[dict[str, Any]] = None
    if args.model_key:
        entry = _load_model_entry(args.model_key, args.models_config)
        resolved_label_map = entry.label_map
        resolved_preprocess_overrides = entry.preprocess_overrides or None
        resolved_postprocess_overrides = entry.postprocess_overrides or None

    _run_model(
        args.model,
        resolved_model_path,
        args.image,
        label_map=resolved_label_map,
        model_key=args.model_key,
        preprocess_overrides=resolved_preprocess_overrides,
        postprocess_overrides=resolved_postprocess_overrides,
    )


if __name__ == "__main__":
    main()
