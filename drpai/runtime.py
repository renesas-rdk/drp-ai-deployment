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
        self.model_path = model_path
        self.device = device
        self.start_address = start_address
        self.frequency_index = frequency_index
        self.target = target
        self._dep_obj = None
        self._runner = None
        self._load()

    def _get_device_target(self):
        if mera is None:
            raise RuntimeError("EdgeCortix MERA package is not available in this environment")
        if self.device == "DRPAI_BUILTIN_MEM":
            return mera.mera_deployment.DeviceTarget.DRPAI_BUILTIN_MEM
        return mera.mera_deployment.DeviceTarget.DRPAI_CPU_MEM

    def _load(self) -> None:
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
        for name in ("close", "Close", "shutdown", "Shutdown", "release", "Release", "destroy", "Destroy"):
            method = getattr(obj, name, None)
            if not callable(method):
                continue
            try:
                method()
            except TypeError:
                continue
            return
