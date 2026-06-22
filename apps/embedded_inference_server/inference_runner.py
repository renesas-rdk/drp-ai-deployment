from __future__ import annotations

import gc
import multiprocessing as mp
import os
import queue
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from drpai import ModelRegistry
from drpai.types import Detections, Keypoints, OBBDetections

from apps.embedded_inference_server.model_config_loader import load_model_entry
from apps.embedded_inference_server.resource_profiler import ResourceProfiler


TASK_TO_RESULT_TYPE = {
    "detection": "Detections",
    "obb_detection": "OBBDetections",
    "keypoint_2d": "Keypoints",
}


MODEL_TO_TASK = {
    "hrnetv2": "keypoint_2d",
    "mediapipe": "keypoint_2d",
    "yolov8_detect": "detection",
    "yolov8_obb": "obb_detection",
    "yolox": "detection",
}


@dataclass(frozen=True)
class TimedInferenceResult:
    result: Any
    latency_ms: dict[str, float]
    image_rgb: Any


DEFAULT_WORKER_START_TIMEOUT_SEC = 55.0
DEFAULT_WORKER_REQUEST_TIMEOUT_SEC = 55.0
DEFAULT_WORKER_STOP_TIMEOUT_SEC = 5.0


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


def result_type_for_task(task: str) -> str:
    try:
        return TASK_TO_RESULT_TYPE[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported task: {task}") from exc


def task_for_model(model_name: str) -> str:
    try:
        return MODEL_TO_TASK[model_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported model: {model_name}") from exc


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


def _worker_error_payload(exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "error": str(exc),
        "detail": traceback.format_exc(),
    }


def _inference_worker_main(
    request_queue: Any,
    response_queue: Any,
    runner_kwargs: dict[str, Any],
) -> None:
    runner: InferenceRunner | None = None
    resource_profiler: ResourceProfiler | None = None
    try:
        resource_profiler = ResourceProfiler()
        runner = InferenceRunner(**runner_kwargs, resource_profiler=resource_profiler)
        resource_profiler.mark_model_loaded()
        response_queue.put({"ok": True, "label_map": runner.label_map})
    except Exception as exc:
        response_queue.put(_worker_error_payload(exc))
        return

    try:
        while True:
            request = request_queue.get()
            if not isinstance(request, dict):
                continue
            command = request.get("command")
            if command == "close":
                return
            if command == "run":
                try:
                    result = runner.run(request["image_path"], prediction_id=request["prediction_id"])
                    response_queue.put({"ok": True, "result": result})
                except Exception as exc:
                    response_queue.put(_worker_error_payload(exc))
                continue
            if command == "finalize_profile":
                try:
                    response_queue.put({"ok": True, "profiling": resource_profiler.finalize()})
                except Exception as exc:
                    response_queue.put(_worker_error_payload(exc))
                continue
            response_queue.put({"ok": False, "error": f"Unknown worker command: {command}", "detail": ""})
    finally:
        if runner is not None:
            runner.close()
        if resource_profiler is not None:
            resource_profiler.close()


class ProcessInferenceRunner:
    """Run MERA in a child process so model switches get OS-level cleanup."""

    def __init__(
        self,
        *,
        model_name: str,
        model_path: str,
        model_key: str | None = None,
        models_config: str | None = None,
        label_map: Optional[dict[Any, Any]] = None,
        start_timeout: float = DEFAULT_WORKER_START_TIMEOUT_SEC,
        request_timeout: float = DEFAULT_WORKER_REQUEST_TIMEOUT_SEC,
        stop_timeout: float = DEFAULT_WORKER_STOP_TIMEOUT_SEC,
    ) -> None:
        self.model_name = model_name
        self.model_path = model_path
        self.model_key = model_key
        self._request_timeout = float(request_timeout)
        self._stop_timeout = float(stop_timeout)
        self._closed = False
        self._profile_finalized = False

        ctx = mp.get_context("spawn")
        self._request_queue = ctx.Queue(maxsize=1)
        self._response_queue = ctx.Queue(maxsize=1)
        runner_kwargs = {
            "model_name": model_name,
            "model_path": model_path,
            "model_key": model_key,
            "models_config": models_config,
            "label_map": label_map,
        }
        self._process = ctx.Process(
            target=_inference_worker_main,
            args=(self._request_queue, self._response_queue, runner_kwargs),
            daemon=False,
        )
        self._process.start()

        response = self._get_response(timeout=float(start_timeout), command="worker_start")
        if response.get("ok") is not True:
            self.close()
            raise RuntimeError(self._format_worker_error("worker_start", response))
        self.label_map = normalize_label_map(response.get("label_map"))

    def run(self, image_path: str | Path, *, prediction_id: str) -> TimedInferenceResult:
        if self._closed:
            raise RuntimeError("Inference worker is closed")
        if self._profile_finalized:
            raise RuntimeError("Inference worker profile is finalized")
        self._request_queue.put(
            {"command": "run", "image_path": os.fspath(image_path), "prediction_id": prediction_id}
        )
        response = self._get_response(timeout=self._request_timeout, command="run")
        if response.get("ok") is not True:
            raise RuntimeError(self._format_worker_error("run", response))
        result = response.get("result")
        if not isinstance(result, TimedInferenceResult):
            raise RuntimeError(f"Malformed inference worker response from run: {type(result).__name__}")
        return result

    def finalize_profile(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Inference worker is closed")
        if self._profile_finalized:
            raise RuntimeError("Inference worker profile is already finalized")
        self._request_queue.put({"command": "finalize_profile"})
        response = self._get_response(timeout=self._request_timeout, command="finalize_profile")
        if response.get("ok") is not True:
            raise RuntimeError(self._format_worker_error("finalize_profile", response))
        profiling = response.get("profiling")
        if not isinstance(profiling, dict):
            raise RuntimeError("Malformed inference worker profiling response")
        self._profile_finalized = True
        return profiling

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process.is_alive():
            try:
                self._request_queue.put({"command": "close"}, timeout=0.2)
                process.join(timeout=self._stop_timeout)
            except Exception:
                pass
        if process.is_alive():
            process.terminate()
            process.join(timeout=self._stop_timeout)
        if process.is_alive():
            process.kill()
            process.join(timeout=self._stop_timeout)
        self._close_queue(self._request_queue)
        self._close_queue(self._response_queue)

    def _get_response(self, *, timeout: float, command: str) -> dict[str, Any]:
        try:
            response = self._response_queue.get(timeout=timeout)
        except queue.Empty as exc:
            exitcode = self._process.exitcode
            if exitcode is None:
                raise RuntimeError(f"Timed out waiting for inference worker response to {command}") from exc
            raise RuntimeError(f"Inference worker exited during {command} with code {exitcode}") from exc
        if not isinstance(response, dict):
            raise RuntimeError(f"Malformed inference worker response from {command}: {type(response).__name__}")
        return response

    @staticmethod
    def _format_worker_error(command: str, response: dict[str, Any]) -> str:
        detail = response.get("detail")
        message = str(response.get("error", "<unknown>"))
        if detail:
            return f"Inference worker error from {command}: {message}: {detail}"
        return f"Inference worker error from {command}: {message}"

    @staticmethod
    def _close_queue(q: Any) -> None:
        close = getattr(q, "close", None)
        join_thread = getattr(q, "join_thread", None)
        try:
            if callable(close):
                close()
            if callable(join_thread):
                join_thread()
        except Exception:
            pass


def save_visualization(
    *,
    image_rgb: Any,
    model_name: str,
    result: Any,
    output_path: str | Path,
    label_map: Optional[dict[int, str]] = None,
) -> None:
    import cv2

    from apps.drpai_demo.utility import draw_result

    options = {"is_rgb": True, "display_scores": False, "label_map": label_map}
    vis = draw_result(image_rgb.copy(), model_name, result, options=options)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(os.fspath(out_path), vis):
        raise OSError(f"Failed to save visualization: {out_path}")
