from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from drpai import ModelRegistry
from drpai.types import Detections, Keypoints, OBBDetections

from apps.board_runner.model_config_loader import load_model_entry
from apps.board_runner.resource_profiler import ResourceProfiler


@dataclass(frozen=True)
class TimedInferenceResult:
    result: Any
    latency_ms: dict[str, float]
    image_rgb: Any


def load_image(path: str | Path) -> Any:
    import numpy as np
    from PIL import Image

    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        return np.asarray(im)


def apply_config_overrides(model_name: str, scope: str, cfg_obj: Any, overrides: Optional[dict[str, Any]]) -> None:
    if not overrides:
        return
    if cfg_obj is None:
        raise ValueError(f"Model '{model_name}' does not expose a '{scope}' config object")

    unknown_keys = sorted([key for key in overrides if not hasattr(cfg_obj, key)])
    if unknown_keys:
        valid_keys = sorted(vars(cfg_obj).keys()) if hasattr(cfg_obj, "__dict__") else []
        valid_text = ", ".join(valid_keys) if valid_keys else "<unknown>"
        raise ValueError(
            f"Unknown {scope} override key(s) for model '{model_name}': {', '.join(unknown_keys)}. "
            f"Valid keys: {valid_text}"
        )

    for key, value in overrides.items():
        setattr(cfg_obj, key, value)


def normalize_label_map(raw: Optional[dict[Any, Any]]) -> dict[int, str]:
    if not raw:
        return {}
    return {int(key): str(value) for key, value in raw.items()}


def result_to_payload(result: Any) -> dict[str, Any]:
    import numpy as np

    if isinstance(result, Detections):
        return {
            "boxes_xyxy": np.asarray(result.boxes, dtype=np.float32).tolist(),
            "scores": np.asarray(result.scores, dtype=np.float32).tolist(),
            "labels": np.asarray(result.labels, dtype=np.int64).tolist(),
        }
    if isinstance(result, OBBDetections):
        return {
            "centers_xy": np.asarray(result.centers, dtype=np.float32).tolist(),
            "sizes_wh": np.asarray(result.sizes, dtype=np.float32).tolist(),
            "angles_deg": np.asarray(result.angles, dtype=np.float32).tolist(),
            "scores": np.asarray(result.scores, dtype=np.float32).tolist(),
            "labels": np.asarray(result.labels, dtype=np.int64).tolist(),
        }
    if isinstance(result, Keypoints):
        scores = None if result.scores is None else np.asarray(result.scores, dtype=np.float32).tolist()
        return {
            "keypoints_xy": np.asarray(result.keypoints, dtype=np.float32).tolist(),
            "scores": scores,
        }
    raise ValueError(f"Unsupported result object: {type(result).__name__}")


class InferenceRunner:
    def __init__(
        self,
        *,
        model_name: str,
        model_path: str,
        model_key: str | None = None,
        models_config: str | None = None,
        label_map: Optional[dict[Any, Any]] = None,
        resource_profiler: ResourceProfiler | None = None,
    ) -> None:
        resolved_label_map = normalize_label_map(label_map)
        preprocess_overrides: dict[str, Any] | None = None
        postprocess_overrides: dict[str, Any] | None = None

        if model_key:
            entry = load_model_entry(model_key, models_config)
            if not resolved_label_map:
                resolved_label_map = dict(entry.label_map)
            preprocess_overrides = entry.preprocess_overrides or None
            postprocess_overrides = entry.postprocess_overrides or None

        model_metadata = {"model_key": model_key} if model_key else None
        self.model = ModelRegistry.create(model_name, model_metadata=model_metadata)
        apply_config_overrides(model_name, "preprocess", getattr(self.model, "config", None), preprocess_overrides)
        apply_config_overrides(model_name, "postprocess", getattr(self.model, "post_config", None), postprocess_overrides)

        if resolved_label_map:
            self.model.label_map = dict(resolved_label_map)
            if getattr(self.model, "model_metadata", None) is None:
                self.model.model_metadata = {}
            self.model.model_metadata["label_map"] = dict(resolved_label_map)

        self.model.load(model_path)
        self.model_name = model_name
        self.model_path = model_path
        self.model_key = model_key
        self.label_map = resolved_label_map
        self.resource_profiler = resource_profiler

    def close(self) -> None:
        model = getattr(self, "model", None)
        self.model = None
        if model is not None:
            close = getattr(model, "close", None)
            try:
                if callable(close):
                    close()
            finally:
                gc.collect()

    def warmup(self, image_path: str | Path, *, runs: int) -> None:
        """Run the full pipeline `runs` times without timing or profiling.

        The first passes after model load are slower than steady state, for example 18 ms against 10.5 ms for the
        MediaPipe example, because of one-time initialization in the runtime and in OpenCV. Running them here keeps
        that cost out of every measured sample, including a single-image detection run.
        """
        if self.model is None:
            raise RuntimeError("Inference runner is closed")
        image_rgb = load_image(image_path)
        for _ in range(runs):
            self.model.postprocess(self.model.inference(self.model.preprocess(image_rgb)))

    def run(self, image_path: str | Path, *, prediction_id: str) -> TimedInferenceResult:
        if self.model is None:
            raise RuntimeError("Inference runner is closed")
        image_rgb = load_image(image_path)
        profile_sample = self.resource_profiler.begin_sample(prediction_id) if self.resource_profiler is not None else None

        t0 = time.perf_counter()
        model_input = self.model.preprocess(image_rgb)
        t1 = time.perf_counter()

        t2 = time.perf_counter()
        raw_output = self.model.inference(model_input)
        t3 = time.perf_counter()

        t4 = time.perf_counter()
        result = self.model.postprocess(raw_output)
        t5 = time.perf_counter()

        if profile_sample is not None:
            self.resource_profiler.end_sample(profile_sample)

        latency_ms = {
            "preprocess": round((t1 - t0) * 1000.0, 3),
            "inference": round((t3 - t2) * 1000.0, 3),
            "postprocess": round((t5 - t4) * 1000.0, 3),
            "total": round((t5 - t0) * 1000.0, 3),
        }
        return TimedInferenceResult(result=result, latency_ms=latency_ms, image_rgb=image_rgb)
