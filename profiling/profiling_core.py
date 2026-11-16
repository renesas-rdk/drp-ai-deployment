from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any


PREDICTION_SCHEMA_VERSION = "drpai_embedded_prediction"
PROFILE_SCHEMA_VERSION = "drpai_model_profiling_v1"
LATENCY_FIELDS = ("preprocess", "inference", "postprocess", "total")
WORKER_CPU_NORMALIZATIONS = frozenset({"all_cores", "single_core_equivalent"})
SESSION_MEMORY_FIELDS = (
    "worker_baseline_rss",
    "worker_after_model_load_rss",
    "worker_peak_rss",
    "board_baseline_used",
    "board_after_model_load_used",
    "board_peak_used",
)
SAMPLE_PROFILE_FIELDS = (
    "worker_cpu_percent",
    "board_cpu_percent",
    "worker_rss_mib",
    "board_memory_used_mib",
)


class ProfilingError(RuntimeError):
    pass


def load_prediction_set(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise ProfilingError(f"Prediction report not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProfilingError(f"Invalid JSON in prediction report: {path}") from exc
    if not isinstance(data, dict):
        raise ProfilingError("Prediction report must be a JSON object")
    return data


def _number(value: Any, context: str, *, upper: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProfilingError(f"{context} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ProfilingError(f"{context} must be a finite non-negative number")
    if upper is not None and number > upper:
        raise ProfilingError(f"{context} must be <= {upper}")
    return number


def _positive_integer(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProfilingError(f"{context} must be an integer")
    if value <= 0:
        raise ProfilingError(f"{context} must be > 0")
    return value


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ProfilingError("Cannot calculate a percentile from an empty value set")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        raise ProfilingError("Cannot summarize an empty value set")
    return {
        "min": min(values),
        "mean": statistics.fmean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def _validate_prediction_entries(prediction_set: dict[str, Any]) -> list[dict[str, Any]]:
    if prediction_set.get("schema_version") != PREDICTION_SCHEMA_VERSION:
        raise ProfilingError(
            f"Unsupported prediction schema_version: {prediction_set.get('schema_version')!r}; "
            f"expected {PREDICTION_SCHEMA_VERSION!r}"
        )
    inference = prediction_set.get("inference")
    if not isinstance(inference, dict):
        raise ProfilingError("Prediction report is missing the inference object")
    for field in ("model_name", "task"):
        if not isinstance(inference.get(field), str) or not inference[field]:
            raise ProfilingError(f"Prediction inference.{field} must be a non-empty string")

    entries = prediction_set.get("predictions")
    if not isinstance(entries, list) or not entries:
        raise ProfilingError("Prediction report must contain a non-empty predictions array")
    prediction_count = prediction_set.get("prediction_count")
    if isinstance(prediction_count, bool) or not isinstance(prediction_count, int):
        raise ProfilingError("prediction_count must be an integer")
    if prediction_count != len(entries):
        raise ProfilingError("prediction_count does not match the predictions array length")

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ProfilingError(f"Prediction entry #{index} must be an object")
        prediction_id = entry.get("prediction_id")
        if not isinstance(prediction_id, str) or not prediction_id:
            raise ProfilingError(f"Prediction entry #{index} has an invalid prediction_id")
        if prediction_id in seen:
            raise ProfilingError(f"Duplicate prediction_id: {prediction_id}")
        seen.add(prediction_id)
        latency = entry.get("latency_ms")
        if not isinstance(latency, dict):
            raise ProfilingError(f"Prediction '{prediction_id}' is missing latency_ms")
        for field in LATENCY_FIELDS:
            _number(latency.get(field), f"Prediction '{prediction_id}' latency_ms.{field}")
        validated.append(entry)
    return validated


def _validate_profile(prediction_set: dict[str, Any], prediction_ids: set[str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    profile = prediction_set.get("profiling")
    if not isinstance(profile, dict):
        raise ProfilingError("Prediction report is missing the profiling object")
    if profile.get("schema_version") != PROFILE_SCHEMA_VERSION:
        raise ProfilingError(
            f"Unsupported profiling schema_version: {profile.get('schema_version')!r}; "
            f"expected {PROFILE_SCHEMA_VERSION!r}"
        )
    measurement = profile.get("measurement")
    if not isinstance(measurement, dict):
        raise ProfilingError("Profiling measurement metadata is missing")
    expected_measurement = {
        "cpu_window": "preprocess_inference_postprocess",
        "memory_window": "worker_session_including_model_load",
        "board_cpu_normalization": "all_cores",
    }
    for field, expected in expected_measurement.items():
        if measurement.get(field) != expected:
            raise ProfilingError(f"profiling.measurement.{field} must be {expected!r}")
    sample_interval = _number(
        measurement.get("board_memory_sample_interval_ms"),
        "profiling.measurement.board_memory_sample_interval_ms",
    )
    if sample_interval <= 0.0:
        raise ProfilingError("profiling.measurement.board_memory_sample_interval_ms must be > 0")
    _positive_integer(measurement.get("board_cpu_count"), "profiling.measurement.board_cpu_count")
    if measurement.get("worker_cpu_normalization") not in WORKER_CPU_NORMALIZATIONS:
        raise ProfilingError(
            f"profiling.measurement.worker_cpu_normalization must be one of {sorted(WORKER_CPU_NORMALIZATIONS)}"
        )

    session_memory = profile.get("session_memory_mib")
    if not isinstance(session_memory, dict):
        raise ProfilingError("Profiling session_memory_mib is missing")
    for field in SESSION_MEMORY_FIELDS:
        _number(session_memory.get(field), f"profiling.session_memory_mib.{field}")
    if float(session_memory["worker_peak_rss"]) < float(session_memory["worker_baseline_rss"]):
        raise ProfilingError("Worker peak RSS is lower than its session baseline")
    if float(session_memory["board_peak_used"]) < float(session_memory["board_baseline_used"]):
        raise ProfilingError("Board peak used memory is lower than its session baseline")

    samples = profile.get("samples")
    if not isinstance(samples, list):
        raise ProfilingError("Profiling samples must be an array")
    by_id: dict[str, dict[str, Any]] = {}
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ProfilingError(f"Profiling sample #{index} must be an object")
        prediction_id = sample.get("prediction_id")
        if not isinstance(prediction_id, str) or not prediction_id:
            raise ProfilingError(f"Profiling sample #{index} has an invalid prediction_id")
        if prediction_id in by_id:
            raise ProfilingError(f"Duplicate profiling prediction_id: {prediction_id}")
        _number(sample.get("worker_cpu_percent"), f"Profiling sample '{prediction_id}' worker_cpu_percent")
        _number(sample.get("board_cpu_percent"), f"Profiling sample '{prediction_id}' board_cpu_percent", upper=100.0)
        _number(sample.get("worker_rss_mib"), f"Profiling sample '{prediction_id}' worker_rss_mib")
        _number(sample.get("board_memory_used_mib"), f"Profiling sample '{prediction_id}' board_memory_used_mib")
        by_id[prediction_id] = sample

    profile_ids = set(by_id)
    if profile_ids != prediction_ids:
        missing = sorted(prediction_ids - profile_ids)
        unexpected = sorted(profile_ids - prediction_ids)
        raise ProfilingError(
            f"Profiling sample IDs do not match predictions: missing={missing}, unexpected={unexpected}"
        )
    return profile, by_id


def build_profile_report(
    prediction_set: dict[str, Any],
    *,
    prediction_path: Path,
    warmup_samples: int = 0,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    entries = _validate_prediction_entries(prediction_set)
    if warmup_samples < 0:
        raise ProfilingError("--warmup-samples must be >= 0")
    if warmup_samples >= len(entries):
        raise ProfilingError("--warmup-samples must leave at least one measured sample")

    prediction_ids = {str(entry["prediction_id"]) for entry in entries}
    profile, profile_by_id = _validate_profile(prediction_set, prediction_ids)
    measurement = dict(profile["measurement"])
    worker_cpu_scale = 1.0
    if measurement["worker_cpu_normalization"] == "single_core_equivalent":
        worker_cpu_scale = 1.0 / int(measurement["board_cpu_count"])
        measurement["worker_cpu_normalization"] = "all_cores"
    rows: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        prediction_id = str(entry["prediction_id"])
        latency = entry["latency_ms"]
        sample = profile_by_id[prediction_id]
        total_ms = float(latency["total"])
        rows.append(
            {
                "prediction_id": prediction_id,
                "warmup": index < warmup_samples,
                "preprocess_ms": float(latency["preprocess"]),
                "inference_ms": float(latency["inference"]),
                "postprocess_ms": float(latency["postprocess"]),
                "total_ms": total_ms,
                "effective_fps": 0.0 if total_ms <= 0.0 else 1000.0 / total_ms,
                "worker_cpu_percent": min(100.0, float(sample["worker_cpu_percent"]) * worker_cpu_scale),
                "board_cpu_percent": float(sample["board_cpu_percent"]),
                "worker_rss_mib": float(sample["worker_rss_mib"]),
                "board_memory_used_mib": float(sample["board_memory_used_mib"]),
            }
        )

    measured_rows = rows[warmup_samples:]
    latency_stats = {
        field: summarize([float(row[f"{field}_ms"]) for row in measured_rows]) for field in LATENCY_FIELDS
    }
    cpu_stats = {
        "worker": summarize([float(row["worker_cpu_percent"]) for row in measured_rows]),
        "board": summarize([float(row["board_cpu_percent"]) for row in measured_rows]),
    }
    session_memory = profile["session_memory_mib"]
    worker_peak = float(session_memory["worker_peak_rss"])
    board_peak = float(session_memory["board_peak_used"])
    inference = prediction_set.get("inference") if isinstance(prediction_set.get("inference"), dict) else {}

    return {
        "metadata": {
            "prediction_file": str(prediction_path),
            "prediction_id": prediction_set.get("prediction_id"),
            "model_name": inference.get("model_name"),
            "model_key": inference.get("model_key"),
            "task": inference.get("task"),
            "board_cpu_count": measurement.get("board_cpu_count"),
            "sample_count": len(rows),
            "measured_sample_count": len(measured_rows),
            "warmup_samples": warmup_samples,
        },
        "measurement": measurement,
        "latency_ms": latency_stats,
        "pipeline_fps": 0.0 if latency_stats["total"]["mean"] <= 0.0 else 1000.0 / latency_stats["total"]["mean"],
        "cpu_percent": cpu_stats,
        "memory_mib": {
            "worker_baseline_rss": float(session_memory["worker_baseline_rss"]),
            "worker_after_model_load_rss": float(session_memory["worker_after_model_load_rss"]),
            "worker_peak_rss": worker_peak,
            "worker_growth_from_baseline": worker_peak - float(session_memory["worker_baseline_rss"]),
            "board_baseline_used": float(session_memory["board_baseline_used"]),
            "board_after_model_load_used": float(session_memory["board_after_model_load_used"]),
            "board_peak_used": board_peak,
            "board_growth_from_baseline": board_peak - float(session_memory["board_baseline_used"]),
        },
        "samples": rows,
    }
