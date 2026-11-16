from __future__ import annotations

import resource
import threading
import time
from pathlib import Path
from typing import Any


PROFILE_SCHEMA_VERSION = "drpai_model_profiling_v1"
RESOURCE_SAMPLE_INTERVAL_SEC = 0.01


def parse_proc_stat(text: str) -> tuple[int, int]:
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] == "cpu":
            if len(fields) < 5:
                break
            values = [int(value) for value in fields[1:]]
            total = sum(values)
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            return total, idle
    raise RuntimeError("Unable to read aggregate CPU counters from /proc/stat")


def parse_proc_stat_cpu_count(text: str) -> int:
    count = 0
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0].startswith("cpu") and fields[0][3:].isdigit():
            count += 1
    if count <= 0:
        raise RuntimeError("Unable to read logical CPU count from /proc/stat")
    return count


def parse_meminfo_used_kib(text: str) -> int:
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, separator, raw_value = line.partition(":")
        if not separator:
            continue
        fields = raw_value.split()
        if fields and fields[0].isdigit():
            values[key] = int(fields[0])
    if "MemTotal" not in values or "MemAvailable" not in values:
        raise RuntimeError("Unable to read MemTotal and MemAvailable from /proc/meminfo")
    return max(0, values["MemTotal"] - values["MemAvailable"])


def parse_process_status_kib(text: str, field: str) -> int:
    prefix = f"{field}:"
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        fields = line[len(prefix) :].split()
        if fields and fields[0].isdigit():
            return int(fields[0])
    raise RuntimeError(f"Unable to read {field} from /proc/self/status")


def calculate_board_cpu_percent(before: tuple[int, int], after: tuple[int, int]) -> float:
    total_delta = after[0] - before[0]
    idle_delta = after[1] - before[1]
    if total_delta <= 0:
        return 0.0
    busy_delta = max(0, total_delta - max(0, idle_delta))
    return round(min(100.0, (busy_delta / total_delta) * 100.0), 3)


def read_board_cpu_snapshot(path: Path = Path("/proc/stat")) -> tuple[int, int]:
    return parse_proc_stat(path.read_text(encoding="utf-8"))


def read_board_cpu_count(path: Path = Path("/proc/stat")) -> int:
    return parse_proc_stat_cpu_count(path.read_text(encoding="utf-8"))


def read_board_memory_used_mib(path: Path = Path("/proc/meminfo")) -> float:
    used_kib = parse_meminfo_used_kib(path.read_text(encoding="utf-8"))
    return round(used_kib / 1024.0, 3)


def read_process_memory_mib(field: str, path: Path = Path("/proc/self/status")) -> float:
    value_kib = parse_process_status_kib(path.read_text(encoding="utf-8"), field)
    return round(value_kib / 1024.0, 3)


def read_worker_cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


class BoardMemorySampler:
    def __init__(self, interval_sec: float = RESOURCE_SAMPLE_INTERVAL_SEC) -> None:
        self.interval_sec = float(interval_sec)
        if self.interval_sec <= 0.0:
            raise ValueError("Board memory sample interval must be positive")
        self.baseline_mib = read_board_memory_used_mib()
        self.peak_mib = self.baseline_mib
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._sample_loop, name="drpai-board-memory-profiler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def sample(self) -> float:
        value = read_board_memory_used_mib()
        with self._lock:
            self.peak_mib = max(self.peak_mib, value)
        return value

    def stop(self) -> float:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.interval_sec * 5.0))
        self.sample()
        with self._lock:
            return self.peak_mib

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            self.sample()


class ResourceProfiler:
    def __init__(self, sample_interval_sec: float = RESOURCE_SAMPLE_INTERVAL_SEC) -> None:
        self._board_cpu_count = read_board_cpu_count()
        self._worker_baseline_rss_mib = read_process_memory_mib("VmRSS")
        self._sampler = BoardMemorySampler(sample_interval_sec)
        self._sampler.start()
        self._worker_after_model_load_rss_mib: float | None = None
        self._board_after_model_load_used_mib: float | None = None
        self._samples: list[dict[str, Any]] = []
        self._sample_ids: set[str] = set()
        self._final_payload: dict[str, Any] | None = None

    def mark_model_loaded(self) -> None:
        self._worker_after_model_load_rss_mib = read_process_memory_mib("VmRSS")
        self._board_after_model_load_used_mib = self._sampler.sample()

    def begin_sample(self, prediction_id: str) -> dict[str, Any]:
        if self._final_payload is not None:
            raise RuntimeError("Profiling session is already finalized")
        if prediction_id in self._sample_ids:
            raise ValueError(f"Duplicate profiling prediction_id: {prediction_id}")
        return {
            "prediction_id": prediction_id,
            "worker_cpu_seconds": read_worker_cpu_seconds(),
            "board_cpu": read_board_cpu_snapshot(),
            "wall_time": time.perf_counter(),
        }

    def end_sample(self, sample: dict[str, Any]) -> None:
        wall_seconds = max(0.0, time.perf_counter() - float(sample["wall_time"]))
        worker_cpu_seconds = max(0.0, read_worker_cpu_seconds() - float(sample["worker_cpu_seconds"]))
        worker_cpu_percent = (
            0.0
            if wall_seconds <= 0.0
            else min(100.0, (worker_cpu_seconds / wall_seconds) * 100.0 / self._board_cpu_count)
        )
        board_cpu_percent = calculate_board_cpu_percent(sample["board_cpu"], read_board_cpu_snapshot())
        prediction_id = str(sample["prediction_id"])

        self._samples.append(
            {
                "prediction_id": prediction_id,
                "worker_cpu_percent": round(worker_cpu_percent, 3),
                "board_cpu_percent": board_cpu_percent,
                "worker_rss_mib": read_process_memory_mib("VmRSS"),
                "board_memory_used_mib": self._sampler.sample(),
            }
        )
        self._sample_ids.add(prediction_id)

    def finalize(self) -> dict[str, Any]:
        if self._final_payload is not None:
            return self._final_payload
        if self._worker_after_model_load_rss_mib is None or self._board_after_model_load_used_mib is None:
            raise RuntimeError("Model-load profiling snapshot is missing")

        board_peak_mib = self._sampler.stop()
        self._final_payload = {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "measurement": {
                "cpu_window": "preprocess_inference_postprocess",
                "memory_window": "worker_session_including_model_load",
                "worker_cpu_normalization": "all_cores",
                "board_cpu_normalization": "all_cores",
                "board_cpu_count": self._board_cpu_count,
                "board_memory_sample_interval_ms": round(self._sampler.interval_sec * 1000.0, 3),
            },
            "session_memory_mib": {
                "worker_baseline_rss": self._worker_baseline_rss_mib,
                "worker_after_model_load_rss": self._worker_after_model_load_rss_mib,
                "worker_peak_rss": read_process_memory_mib("VmHWM"),
                "board_baseline_used": self._sampler.baseline_mib,
                "board_after_model_load_used": self._board_after_model_load_used_mib,
                "board_peak_used": board_peak_mib,
            },
            "samples": list(self._samples),
        }
        return self._final_payload

    def close(self) -> None:
        if self._final_payload is None:
            self._sampler.stop()
