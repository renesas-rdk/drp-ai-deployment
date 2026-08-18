from __future__ import annotations

import gc
from typing import Any, List, Optional

import numpy as np

import mera


class DRPAIRuntime:
    """Runtime wrapper around EdgeCortix MERA deployment runner.

    This class is the default runtime used by `BaseModel.load(...)` and
    encapsulates all MERA-specific behaviour. ``data`` may be a single
    ``np.ndarray`` or a list/tuple of arrays.
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "DRPAI_BUILTIN_MEM",
        start_address: int = 0x240000000,
        frequency_index: int = 1,
        target: Optional[str] = None,
    ) -> None:
        """Load a compiled MERA deployment and build its runner.

        Loading happens in the constructor, so a successful instantiation means
        the model is resident on the accelerator and ready to infer.

        Args:
            model_path: Path to the compiled MERA deployment directory produced
                by the DRP-AI TVM toolchain.
            device: Memory model for the runner, either `"DRPAI_BUILTIN_MEM"` or
                `"DRPAI_CPU_MEM"`.
            start_address: Physical base address of the DRP-AI reserved memory
                region the deployment should use. The default suits the
                RZ/V2H-RDK; boards whose reserved region differs need this set
                explicitly.
            frequency_index: DRP-AI clock index, where 1 is the fastest
                (1000 MHz) and higher values step down.
            target: MERA target. Defaults to `mera.Target.IP` when `None`.

        Raises:
            RuntimeError: If the `mera` package is not importable.
        """
        self.model_path = model_path
        self.device = device
        self.start_address = start_address
        self.frequency_index = frequency_index
        self.target = target
        self._dep_obj = None
        self._runner = None
        self._load()

    def _get_device_target(self):
        """Resolve the configured device string to a MERA `DeviceTarget`.

        Returns:
            `DeviceTarget.DRPAI_BUILTIN_MEM` when `self.device` requests it,
            otherwise `DeviceTarget.DRPAI_CPU_MEM`.

        Raises:
            RuntimeError: If the `mera` package is not importable.
        """
        if mera is None:
            raise RuntimeError("EdgeCortix MERA package is not available in this environment")
        if self.device == "DRPAI_BUILTIN_MEM":
            return mera.mera_deployment.DeviceTarget.DRPAI_BUILTIN_MEM
        return mera.mera_deployment.DeviceTarget.DRPAI_CPU_MEM

    def _load(self) -> None:
        """Load the deployment and store the runner on the instance.

        Called once from the constructor. Sets `self._dep_obj` and
        `self._runner`, and fills in a default `self.target` if none was given.

        Raises:
            RuntimeError: If the `mera` package is not importable.
        """
        if mera is None:
            raise RuntimeError("EdgeCortix MERA package is not available in this environment")

        # Determine default target lazily
        if self.target is None:
            self.target = mera.Target.IP

        self._dep_obj = mera.load_mera_deployment(self.model_path, target=self.target)
        device_target = self._get_device_target()
        self._runner = self._dep_obj.get_runner(
            device_target=device_target,
            start_address=self.start_address,
            frequency_index=self.frequency_index,
        )

    def infer(self, data: Any) -> Any:
        """Run one forward pass on the accelerator.

        Args:
            data: Input tensor, a list/tuple of tensors for a multi-input model,
                or anything `np.asarray` accepts.

        Returns:
            For a single-output model, the output array itself — **not** a
            one-element list. For a multi-output model, the list of output
            arrays. Callers must handle whichever their model produces.

        Raises:
            RuntimeError: If the runner is not loaded, e.g. after `close()`.
        """
        if self._runner is None:
            raise RuntimeError("MERA runner not loaded")

        # Normalize inputs to a list of numpy arrays
        if isinstance(data, np.ndarray):
            inputs: List[np.ndarray] = [data]
        elif isinstance(data, (list, tuple)) and all(isinstance(x, np.ndarray) for x in data):
            inputs = list(data)
        else:
            inputs = [np.asarray(data)]

        self._runner.set_input(inputs)
        self._runner.run()

        outputs = self._runner.get_outputs()

        if isinstance(outputs, (list, tuple)) and len(outputs) == 1:
            return outputs[0]
        return outputs

    def close(self) -> None:
        """Release MERA runtime references before loading another runner.

        MERA/DRP-AI resources are owned by extension objects, so relying only on
        outer Python objects going out of scope can leave device allocations live
        long enough to break a subsequent runner init in the same process.

        Safe to call more than once. After this returns, `infer` raises.
        """
        runner = self._runner
        dep_obj = self._dep_obj
        self._runner = None
        self._dep_obj = None

        try:
            for obj in (runner, dep_obj):
                if obj is None:
                    continue
                self._call_optional_release(obj)
        finally:
            gc.collect()

    @staticmethod
    def _call_optional_release(obj: Any) -> None:
        """Call the first release-style method the object happens to expose.

        The MERA release API is not guaranteed across versions, so this probes a
        list of plausible names and stops at the first one that accepts a
        no-argument call. Doing nothing is an acceptable outcome.

        Args:
            obj: A MERA deployment or runner object.
        """
        for name in ("close", "Close", "shutdown", "Shutdown", "release", "Release", "destroy", "Destroy"):
            method = getattr(obj, name, None)
            if not callable(method):
                continue
            try:
                method()
            except TypeError:
                continue
            return
