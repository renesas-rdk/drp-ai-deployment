from __future__ import annotations

import logging
from typing import Any, List, Optional

import numpy as np

from drpai import model_dir
from drpai.native.binding import NativeModel

_LOG = logging.getLogger(__name__)

_DEFAULT_DEVICE = "DRPAI_BUILTIN_MEM"


class DRPAIRuntime:
    """Runtime for models compiled by RUHMI MPU DRP-AI3 v3.0.0 (DRP-AI Translator i8).

    This class is the default runtime used by `BaseModel.load(...)`. It drives
    the vendored `DrpAiRuntimeWrapper` through the ctypes binding in
    `drpai.native`. ``data`` may be a single ``np.ndarray`` or a list/tuple of
    arrays.
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: str = _DEFAULT_DEVICE,
        start_address: Optional[int] = None,
        frequency_index: int = 1,
        target: Optional[str] = None,
    ) -> None:
        """Load a compiled model onto the DRP-AI accelerator.

        Loading happens in the constructor, so a successful instantiation means
        the model is resident in DRP-AI memory and ready to infer.

        Args:
            model_path: Path to the RUHMI 3.0 model folder on the board.
            device: Accepted for compatibility. RUHMI 3.0 models always run from
                DRP-AI memory, so any other value logs a warning and has no effect.
            start_address: Physical address in the DRP-AI memory area at which
                the model is placed. `None` uses the start of the area that the
                driver reports. The wrapper rejects an address that is outside
                the area or not 64-byte aligned.
            frequency_index: DRP-AI clock divider index passed to the driver.
                The wrapper clamps the value to 1 to 127. 1 is the fastest, and
                a larger value lowers the clock and increases latency.
            target: Accepted for compatibility and ignored, with a warning when set.

        Raises:
            drpai.model_dir.ModelDirError: If the folder is not a RUHMI 3.0 model folder.
            RuntimeError: If the shim cannot be built or the model fails to load.
        """
        self.model_path = model_path
        self.device = device
        self.start_address = start_address
        self.frequency_index = frequency_index
        self.target = target
        if device != _DEFAULT_DEVICE:
            _LOG.warning("DRPAIRuntime ignores device=%r: RUHMI 3.0 models run from DRP-AI memory", device)
        if target is not None:
            _LOG.warning("DRPAIRuntime ignores target=%r: RUHMI 3.0 has no runtime target", target)
        self._native: Optional[NativeModel] = None
        self._load()

    def _load(self) -> None:
        # Validate before load_library(), so that a wrong folder never triggers a build.
        model_dir.validate(self.model_path)
        self._inputs = model_dir.read_inputs(self.model_path)
        self._outputs = model_dir.read_outputs(self.model_path)

        # Imported here so that `python3 -m drpai.native.loader` does not find the
        # loader already imported through the drpai package.
        from drpai.native import loader

        native = NativeModel(loader.load_library())
        try:
            start = self.start_address if self.start_address is not None else native.area_start()
            native.load(str(self.model_path), start)
            self._check_info("input", native.input_info(), self._inputs)
            self._check_info("output", native.output_info(), self._outputs)
        except BaseException:
            native.close()
            raise
        self._native = native

    def _check_info(self, kind: str, info: list, specs: list) -> None:
        expected = [(s.dtype, s.nbytes) for s in specs]
        if info != expected:
            raise RuntimeError(
                f"{kind} nodes of the loaded model {info} do not match prepost YAML {expected} "
                f"in {self.model_path}"
            )

    def infer(self, data: Any) -> Any:
        """Run one forward pass on the accelerator.

        Args:
            data: Input tensor, a list/tuple of tensors for a multi-input model,
                or anything `np.asarray` accepts. Only the element count must
                match the model input, so `[1,C,H,W]` and `[C,H,W]` are both
                accepted.

        Returns:
            For a single-output model, the output array itself, **not** a
            one-element list. For a multi-output model, the list of output
            arrays. FP16 outputs are converted to FP32, and CHW outputs get a
            leading batch dimension of 1. Each call returns new arrays.

        Raises:
            ValueError: If the number of inputs or an input size does not match the model.
            RuntimeError: If the runtime is closed or a native call fails.
        """
        if self._native is None:
            raise RuntimeError("DRPAIRuntime is closed")

        if isinstance(data, np.ndarray):
            arrays: List[Any] = [data]
        elif isinstance(data, (list, tuple)) and all(isinstance(x, np.ndarray) for x in data):
            arrays = list(data)
        else:
            arrays = [np.asarray(data)]
        if len(arrays) != len(self._inputs):
            raise ValueError(f"model takes {len(self._inputs)} inputs, got {len(arrays)}")

        prepared = []
        for idx, (spec, arr) in enumerate(zip(self._inputs, arrays)):
            a = np.ascontiguousarray(arr, dtype=spec.np_dtype)
            if a.size != spec.size:
                raise ValueError(
                    f"input {idx} has {a.size} elements, expected {spec.size} for shape {list(spec.shape)}"
                )
            prepared.append(a)

        for idx, a in enumerate(prepared):
            self._native.set_input(idx, a)
        self._native.run(self.frequency_index)

        outputs = []
        for idx, spec in enumerate(self._outputs):
            buf = np.empty(spec.size, dtype=spec.np_dtype)
            self._native.get_output(idx, buf)
            if buf.dtype == np.float16:
                buf = buf.astype(np.float32)
            outputs.append(buf.reshape(spec.result_shape))

        if len(outputs) == 1:
            return outputs[0]
        return outputs

    def close(self) -> None:
        """Release the model and its driver file descriptor.

        Safe to call more than once. After this returns, `infer` raises.
        """
        native, self._native = self._native, None
        if native is not None:
            native.close()
