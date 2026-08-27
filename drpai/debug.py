"""Small runtime helper to log detailed information about numpy tensors.

Use `log_tensor_debug` from model postprocess hooks to get shape/dtype
and numeric summaries (min/max/mean/std/percentiles), plus a small sample
of values. Designed to be safe and not raise while gathering diagnostics.
"""
from __future__ import annotations

from typing import Any, Optional
import logging
import numpy as np
import os
import sys

logger = logging.getLogger("drpai.debug")


# Determine whether debug logging is enabled. This checks, in order:
#  - environment variable `DEBUG` (values: 1/true/on/yes)
def _parse_bool(s: Optional[str]) -> Optional[bool]:
    if s is None:
        return None
    v = str(s).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return None


def _detect_debug_enabled() -> bool:
    # Check environment variable `DEBUG` first (no loop needed for a single name)
    v = os.environ.get("DEBUG")
    b = _parse_bool(v)
    if b is True:
        return True
    if b is False:
        return False

    # Check argv for patterns like DEBUG=1 (handles `python demo_app.py DEBUG=1`)
    for a in sys.argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            if k.upper() == "DEBUG":
                b = _parse_bool(v)
                if b is True:
                    return True
                if b is False:
                    return False

    return False


# Global flag that controls whether `log_tensor_debug` prints/logs anything.
# Users can enable it with an env var or by passing `DEBUG=1` on the command
# line when invoking the script.
_DEBUG_ENABLED = _detect_debug_enabled()


def set_debug_enabled(enabled: bool) -> None:
    """Programmatically enable/disable debug logging at runtime."""
    global _DEBUG_ENABLED
    _DEBUG_ENABLED = bool(enabled)


def is_debug_enabled() -> bool:
    global _DEBUG_ENABLED
    if _DEBUG_ENABLED:
        return True
    if _detect_debug_enabled():
        _DEBUG_ENABLED = True
        return True
    return False


def _emit_debug(msg: str) -> None:
    logger.debug(msg)
    print(msg)


def log_debug_message(message: str) -> None:
    if not is_debug_enabled():
        return
    _emit_debug(str(message))


def _safe_asarray(x: Any) -> Optional[np.ndarray]:
    try:
        return np.asarray(x)
    except Exception:
        return None


def log_tensor_debug(name: str, arr: Any, *, model: Optional[str] = None, task: Optional[str] = None, max_elements: int = 8, decimals: int = 4) -> None:
    """Log a compact diagnostic summary for a numpy-like tensor.

    Prints and logs at DEBUG level so users can enable viewing via the
    standard `logging` module. The function never raises; failures are
    caught and reported to the logger.
    """
    # Respect global debug enable flag. Re-check environment/argv in case
    # debug was enabled after this module was imported (helps when callers
    # set DEBUG via `demo_app.py` argv-processing).
    if not is_debug_enabled():
        return

    a = _safe_asarray(arr)
    header = f"drpai.debug:{model or 'unknown'}:{task or 'unknown'}:{name}"
    if a is None:
        msg = f"{header} - unable to convert object to numpy array"
        _emit_debug(msg)
        return

    try:
        shape = getattr(a, "shape", None)
        dtype = getattr(a, "dtype", None)
        ndim = getattr(a, "ndim", None)
        size = getattr(a, "size", None)

        parts = [f"{header}", f"shape={shape}", f"dtype={dtype}", f"ndim={ndim}", f"size={size}"]

        if size and size > 0 and np.issubdtype(a.dtype, np.number):
            # sanitize decimals
            try:
                decimals = int(decimals)
            except Exception:
                decimals = 4
            if decimals < 0:
                decimals = 4

            fmt = f"{{:.{decimals}f}}"

            # Use a higher-precision view for reductions to avoid overflow
            try:
                a_stats = a.astype(np.float64, copy=False)
            except Exception:
                a_stats = a.astype(np.float64)

            amin = float(np.min(a_stats))
            amax = float(np.max(a_stats))
            mean = float(np.mean(a_stats))
            std = float(np.std(a_stats))
            p1 = float(np.percentile(a_stats, 1))
            p50 = float(np.percentile(a_stats, 50))
            p99 = float(np.percentile(a_stats, 99))
            parts.append(f"min={fmt.format(amin)}")
            parts.append(f"max={fmt.format(amax)}")
            parts.append(f"mean={fmt.format(mean)}")
            parts.append(f"std={fmt.format(std)}")
            parts.append(f"p1={fmt.format(p1)}")
            parts.append(f"p50={fmt.format(p50)}")
            parts.append(f"p99={fmt.format(p99)}")

            # small sample of first elements
            # Use the higher-precision flat view for consistent formatting
            flat = a_stats.ravel()
            sample_n = min(max_elements, flat.size)
            sample = ", ".join(fmt.format(float(x)) for x in flat[:sample_n])
            parts.append(f"sample[:{sample_n}]={sample}")

            # If 4D, report per-channel means assuming channel axis==1 (common)
            if ndim == 4:
                ch_axis = 1
                ch_means = a.mean(axis=tuple(i for i in range(ndim) if i != ch_axis))
                ch_sample = ", ".join(fmt.format(float(x)) for x in np.asarray(ch_means).ravel()[:8])
                parts.append(f"channel_means[:8]={ch_sample}")

        msg = " ".join(parts)
        _emit_debug(msg)
    except Exception as e:
        logger.exception("Failed while computing tensor debug info")
        _emit_debug(f"{header} - debug logging failed: {e}")
