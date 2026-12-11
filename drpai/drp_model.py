from __future__ import annotations

from abc import ABC as AbstractBase, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from .runtime import DRPAIRuntime


@dataclass
class ModelInput:
    """An image plus the region of it to run on.

    Attributes:
        original_image: Source image at its original resolution.
        roi: Region of interest as (x, y, width, height) in source pixels.
    """

    original_image: np.ndarray
    roi: Tuple[int, int, int, int]


@dataclass
class ModelResult:
    """Per-stage timing and a summary score.

    The orchestrated flow times the stages itself in
    `apps/board_runner/inference_runner.py`; this is for standalone callers.

    Attributes:
        score: Representative confidence for the result.
        preprocess_ms: Preprocess duration in milliseconds.
        inference_ms: Accelerator duration in milliseconds.
        postprocess_ms: Postprocess duration in milliseconds.
    """

    score: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0


@dataclass
class ModelShapeInfo:
    """Optional description of a model's tensor shapes.

    Nothing in the run flow requires this; populate `self._shape_info` if you
    want shapes introspectable through `get_shape_info`.

    Attributes:
        input_shape: Expected input tensor shape.
        input_dtype: Expected input dtype name.
        output_shapes: Shape of each output tensor, in output order.
        output_dtypes: Dtype name of each output tensor, in output order.
    """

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
        """Initialise the common model state.

        Subclasses own their own `config` and `post_config` dataclasses and
        should assign them *before* calling this, because
        `apps/board_runner/inference_runner.py` resolves them by those exact
        attribute names when applying `models_config.yaml` overrides.

        Args:
            preprocessor: Optional helper with a `process()` method, used by
                `run()` in place of `preprocess()`.
            postprocessor: Optional helper with a `process()` method, used by
                `run()` in place of `postprocess()`.
            runtime: Inference backend. Normally left `None` and populated by
                `load()`.
            model_metadata: Free-form context, e.g. `{"model_key": ...}`. The
                board runner also stores the resolved label map here.
        """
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
        start_address: Optional[int] = None,
        frequency_index: int = 1,
        target: Optional[str] = None,
    ) -> bool:
        """Load model resources and configure the default DRP-AI runtime.

        When `model_path` is provided the default runtime (`DRPAIRuntime`) is
        created and attached to `self.runtime`. If `model_path` is `None` the
        method simply marks the model as loaded (useful for subclasses that
        perform custom loading).

        Args:
            model_path: Path to the RUHMI 3.0 model folder, or `None` to mark
                the model loaded without attaching a runtime.
            device: Accepted for compatibility. Any value other than
                `"DRPAI_BUILTIN_MEM"` logs a warning and has no effect.
            start_address: Physical address in the DRP-AI memory area at which
                the model is placed. `None` uses the start of the area that the
                driver reports.
            frequency_index: DRP-AI clock divider index passed to the driver,
                clamped to 1 to 127. 1 is the fastest, and a larger value lowers
                the clock and increases latency.
            target: Accepted for compatibility and ignored.

        Returns:
            `True` once the model is marked loaded.

        Raises:
            drpai.model_dir.ModelDirError: If the folder is not a RUHMI 3.0
                model folder.
            RuntimeError: If the native runtime cannot be built or the model
                fails to load.
        """
        if model_path is None:
            # Subclasses that load their own resources call load() without a path.
            self._loaded = True
            return True

        # A second load replaces the runtime, so release the driver resources of the first.
        if self.runtime is not None and hasattr(self.runtime, "close"):
            self.runtime.close()
        self.runtime = DRPAIRuntime(
            model_path, device=device, start_address=start_address, frequency_index=frequency_index, target=target
        )
        self._loaded = True
        return True

    def is_loaded(self) -> bool:
        """Report whether `load()` has run and `close()` has not.

        Returns:
            `True` when the model is ready to infer.
        """
        return self._loaded

    def close(self) -> None:
        """Release the runtime and mark the model unloaded.

        Subclasses should not override this. DRP-AI allocations outlive the
        Python objects that reference them, so a model that fails to release
        cleanly breaks the *next* model loaded in the same process rather than
        itself, which makes the failure hard to attribute. Safe to call more
        than once.
        """
        runtime = self.runtime
        self.runtime = None
        self._loaded = False
        if runtime is None:
            return

        close = getattr(runtime, "close", None)
        if callable(close):
            close()

    def get_shape_info(self) -> ModelShapeInfo:
        """Return the model's declared tensor shapes.

        Returns:
            The `ModelShapeInfo` the subclass populated, or an empty one if it
            did not. Nothing in the run flow depends on this being filled in.
        """
        return self._shape_info

    def _validate_input(self, input_data: Any) -> None:
        """Check that the pipeline input is a non-empty numpy array.

        Called only from `run()`. Since the board runner invokes the three stages
        individually rather than through `run()`, this does not execute in the
        orchestrated flow; validate inside your own `preprocess` as well.

        Args:
            input_data: Value to check.

        Raises:
            TypeError: If `input_data` is not a numpy array.
            ValueError: If the array is empty.
        """
        if not isinstance(input_data, np.ndarray):
            raise TypeError("input_data must be a numpy.ndarray")
        if input_data.size == 0:
            raise ValueError("input_data must be non-empty")

    def run(self, input_data: np.ndarray) -> Any:
        """Run the complete pipeline.

        By default this method delegates to optional `preprocessor`/`postprocessor`
        helpers when they are provided. Model subclasses may override `run` to
        implement self-contained behaviour.

        Used by the demo app and by manual callers. The board runner does not
        call this: it invokes `preprocess`, `inference` and `postprocess`
        separately so it can time each stage.

        Args:
            input_data: Source image as a numpy array, HWC and RGB by
                convention.

        Returns:
            The postprocessed result, normally a `Detections`, `OBBDetections`
            or `Keypoints`.

        Raises:
            TypeError: If `input_data` is not a numpy array.
            ValueError: If the array is empty.
            RuntimeError: If no runtime is configured.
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
        """Convert a source image into the model's input tensor.

        The default is identity, which will not match any real compiled model;
        subclasses are expected to override it. Input arrives as an HWC uint8
        RGB array at the image's original resolution.

        Any geometry needed to map results back (resize scale, letterbox
        offsets) must be stored on `self` here, since `postprocess` receives
        only the output tensor.

        Args:
            input_data: Source image, HWC uint8 RGB.

        Returns:
            The tensor to hand to `inference`, in the layout and dtype the model
            was compiled for.
        """
        return input_data

    def inference(self, model_input: Any) -> Any:
        """Run one forward pass through the configured runtime.

        Subclasses rarely need to override this; do so for genuinely multi-pass
        models, bearing in mind that the whole override is reported as a single
        `inference` latency figure.

        Args:
            model_input: Tensor, or list of tensors, from `preprocess`.

        Returns:
            The raw output: a single array for a one-output model, a list of
            arrays otherwise.

        Raises:
            RuntimeError: If no runtime is configured.
        """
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

        Args:
            data: Image array whose last axis is the channel axis.
            input_color_space: Channel order of `data`, `"rgb"` or `"bgr"`.
            model_color_space: Desired channel order.

        Returns:
            A reversed-channel view when the two spaces differ, otherwise the
            input unchanged. Arrays that are not 3-channel are passed through.

        Raises:
            ValueError: If either colour space is not `"rgb"` or `"bgr"`.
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
        """Decode raw model output into a result object.

        The only method a subclass must implement. It has to return one of the
        `drpai.types` dataclasses, with coordinates already mapped to absolute
        pixels in original image space; nothing downstream rescales them.

        Return a valid zero-length result rather than `None` when nothing is
        detected: `None` propagates as an exception and fails the whole job on
        one empty image.

        Args:
            model_output: Raw output from `inference`: a single array for a
                one-output model, a list of arrays otherwise.

        Returns:
            A `Detections`, `OBBDetections` or `Keypoints` instance.

        Raises:
            NotImplementedError: If a subclass does not override this.
        """
        raise NotImplementedError()
