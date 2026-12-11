"""ctypes binding over the `extern "C"` API of `drpai_shim.cpp`.

The shim returns integer codes. This module converts them to exceptions and
passes NumPy buffers to the shim without a copy.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, c_char_p, c_int, c_uint64, c_void_p

import numpy as np

# Order of InOutDataType in DrpAiRuntimeWrapper.h.
DTYPES: dict[int, str] = {0: "float32", 1: "float16", 2: "int32", 3: "int64", 4: "other"}

# Codes defined by `enum DrpaiStatus` in drpai_shim.cpp.
ERRORS: dict[int, str] = {
    -1: "invalid argument",
    -2: "invalid state",
    -3: "model load failed",
    -4: "output read failed",
    -6: "internal exception",
    -7: "unsupported dtype",
}

_SIGNATURES = {
    "drpai_create": ([], c_void_p),
    "drpai_destroy": ([c_void_p], None),
    "drpai_load": ([c_void_p, c_char_p, c_uint64], c_int),
    "drpai_num_inputs": ([c_void_p], c_int),
    "drpai_num_outputs": ([c_void_p], c_int),
    "drpai_input_info": ([c_void_p, c_int, POINTER(c_int), POINTER(c_uint64)], c_int),
    "drpai_output_info": ([c_void_p, c_int, POINTER(c_int), POINTER(c_uint64)], c_int),
    "drpai_set_input": ([c_void_p, c_int, c_void_p, c_uint64], c_int),
    "drpai_run": ([c_void_p, c_int], c_int),
    "drpai_get_output": ([c_void_p, c_int, c_void_p, c_uint64], c_int),
    "drpai_area_start": ([], c_uint64),
}


class NativeError(RuntimeError):
    def __init__(self, func: str, code: int) -> None:
        super().__init__(f"{func} failed: {ERRORS.get(code, 'unknown error')} (code {code})")
        self.func = func
        self.code = code


def configure(lib):
    """Set argument and return types, so ctypes passes 64-bit values and pointers correctly."""
    for name, (argtypes, restype) in _SIGNATURES.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def _buffer(arr: np.ndarray) -> c_void_p:
    if not isinstance(arr, np.ndarray) or not arr.flags["C_CONTIGUOUS"]:
        raise ValueError("buffer must be a C-contiguous numpy array")
    return arr.ctypes.data_as(c_void_p)


class NativeModel:
    """One loaded model, owning one shim handle and one driver file descriptor."""

    def __init__(self, lib) -> None:
        self._lib = lib
        handle = lib.drpai_create()
        if not handle:
            raise NativeError("drpai_create", -6)
        self._handle = handle

    def _check(self, func: str, code: int) -> int:
        if code < 0:
            raise NativeError(func, code)
        return code

    def _h(self):
        if self._handle is None:
            raise RuntimeError("native model is closed")
        return self._handle

    def area_start(self) -> int:
        """Return the start of the DRP-AI memory area that the driver reports."""
        address = int(self._lib.drpai_area_start())
        if address == 0:
            raise NativeError("drpai_area_start", -1)
        return address

    def load(self, model_dir: str, start_address: int) -> None:
        self._check("drpai_load", self._lib.drpai_load(self._h(), str(model_dir).encode("utf-8"), start_address))

    def _info(self, count_func: str, info_func: str) -> list[tuple[str, int]]:
        count = self._check(count_func, getattr(self._lib, count_func)(self._h()))
        result = []
        for idx in range(count):
            dtype, nbytes = c_int(), c_uint64()
            self._check(info_func, getattr(self._lib, info_func)(self._h(), idx, ctypes.byref(dtype), ctypes.byref(nbytes)))
            result.append((DTYPES.get(dtype.value, "other"), int(nbytes.value)))
        return result

    def input_info(self) -> list[tuple[str, int]]:
        """Return `(dtype, nbytes)` for each input in wrapper order."""
        return self._info("drpai_num_inputs", "drpai_input_info")

    def output_info(self) -> list[tuple[str, int]]:
        """Return `(dtype, nbytes)` for each output in wrapper order."""
        return self._info("drpai_num_outputs", "drpai_output_info")

    def set_input(self, idx: int, arr: np.ndarray) -> None:
        ptr = _buffer(arr)
        self._check("drpai_set_input", self._lib.drpai_set_input(self._h(), idx, ptr, arr.nbytes))

    def run(self, freq_index: int) -> None:
        self._check("drpai_run", self._lib.drpai_run(self._h(), freq_index))

    def get_output(self, idx: int, out: np.ndarray) -> None:
        """Copy output `idx` into `out`, whose byte size must equal the output size."""
        ptr = _buffer(out)
        self._check("drpai_get_output", self._lib.drpai_get_output(self._h(), idx, ptr, out.nbytes))

    def close(self) -> None:
        """Release the handle and its driver file descriptor. Safe to call more than once."""
        handle, self._handle = getattr(self, "_handle", None), None
        if handle is not None:
            self._lib.drpai_destroy(handle)

    def __del__(self) -> None:
        # The handle owns a /dev/drpai0 descriptor that garbage collection cannot see, so a
        # model dropped without close() releases it here.
        try:
            self.close()
        except Exception:
            pass
