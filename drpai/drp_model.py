from __future__ import annotations

from abc import ABC as AbstractBase, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from .runtime import DRPAIRuntime


@dataclass
class ModelInput:
    original_image: np.ndarray
    roi: Tuple[int, int, int, int]


@dataclass
class ModelResult:
    score: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0


@dataclass
class ModelShapeInfo:
    input_shape: Tuple[int, ...] = ()
    input_dtype: str = "float32"
    output_shapes: Tuple[Tuple[int, ...], ...] = ()
    output_dtypes: Tuple[str, ...] = ()


class BaseModel(AbstractBase):
    """Minimal, consolidated base model used by DRP-AI Python models.

    This centralises the common pipeline (validate -> preprocess -> infer -> postprocess)
    while remaining backend-agnostic. Model implementations may override any of the
    methods below (notably `preprocess`, `inference`, and `postprocess`) to provide
    model-specific behaviour.
    """

    def __init__(
        self,
        *,
        preprocessor: Optional[Any] = None,
        postprocessor: Optional[Any] = None,
        runtime: Optional[Any] = None,
        model_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.runtime = runtime
        self.model_metadata = model_metadata or {}
        self._shape_info = ModelShapeInfo()
        self._loaded = False

    def load(
        self,
        model_path: Optional[str] = None,
        *,
        device: str = "DRPAI_BUILTIN_MEM",
        start_address: int = 0x240000000,
        frequency_index: int = 1,
        target: Optional[str] = None,
    ) -> bool:
        """Load model resources and configure the default DRP-AI runtime.

        When `model_path` is provided the default runtime (`DRPAIRuntime`) is
        created and attached to `self.runtime`. If `model_path` is `None` the
        method simply marks the model as loaded (useful for subclasses that
        perform custom loading).
        """
        if model_path is None:
            # Allow subclasses to override load behaviour without requiring MERA
            self._loaded = True
            return True

        # Create the default DRP-AI runtime (MERA-backed) and attach it.
        self.runtime = DRPAIRuntime(
            model_path, device=device, start_address=start_address, frequency_index=frequency_index, target=target
        )
        self._loaded = True
        return True

    def is_loaded(self) -> bool:
        return self._loaded

    def close(self) -> None:
        runtime = self.runtime
        self.runtime = None
        self._loaded = False
        if runtime is None:
            return

        close = getattr(runtime, "close", None)
        if callable(close):
            close()

    def get_shape_info(self) -> ModelShapeInfo:
        return self._shape_info

    def _validate_input(self, input_data: Any) -> None:
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")
        if input_data.size == 0:
            raise ValueError("input_data must be non-empty")

    def run(self, input_data: np.ndarray) -> Any:
        """Run the complete pipeline.

        By default this method delegates to optional `preprocessor`/`postprocessor`
        helpers when they are provided. Model subclasses may override `run` to
        implement self-contained behaviour.
        """
        self._validate_input(input_data)

        # Preprocess
        if self.preprocessor is not None:
            model_input = self.preprocessor.process(input_data)
        else:
            model_input = self.preprocess(input_data)

        # Inference
        raw_output = self.inference(model_input)

        # Postprocess
        if self.postprocessor is not None:
            return self.postprocessor.process(raw_output)
        return self.postprocess(raw_output)

    # Default behaviours that models can override
    def preprocess(self, input_data: np.ndarray) -> np.ndarray:
        return input_data

    def inference(self, model_input: Any) -> Any:
        if self.runtime is None:
            raise RuntimeError("No runtime configured for inference")
        return self.runtime.infer(model_input)

    def _convert_color_space(
        self,
        data: np.ndarray,
        *,
        input_color_space: str = "rgb",
        model_color_space: str = "rgb",
    ) -> np.ndarray:
        """Convert 3-channel image layout between RGB/BGR.
        """
        if data.ndim < 3 or data.shape[-1] != 3:
            return data

        src = str(input_color_space).strip().lower()
        dst = str(model_color_space).strip().lower()
        if src not in ("rgb", "bgr"):
            raise ValueError(f"Unsupported input_color_space '{input_color_space}', expected 'rgb' or 'bgr'")
        if dst not in ("rgb", "bgr"):
            raise ValueError(f"Unsupported model_color_space '{model_color_space}', expected 'rgb' or 'bgr'")
        if src == dst:
            return data
        return data[..., ::-1]

    @abstractmethod
    def postprocess(self, model_output: Any) -> Any:
        raise NotImplementedError()
