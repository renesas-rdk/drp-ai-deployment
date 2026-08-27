from __future__ import annotations

from typing import Any, Dict, Optional, Type

from .drp_model import BaseModel


class ModelRegistry:
    """Central registry and factory for AI models.

        - `create(name)` returns a model instance with default configs (no runtime).
        - `create_with_runtime(name, model_path, **runtime_kwargs)` creates and
            immediately configures the model's default runtime via `BaseModel.load`.
    """

    _registry: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def register_model(
        cls,
        name: str,
        model_cls: Type[BaseModel],
        preprocess_config_cls: Optional[Type] = None,
        postprocess_config_cls: Optional[Type] = None,
    ) -> None:
        """Register a model class under a short name.

        Called at import time from `drpai/models/__init__.py`, so importing the
        `drpai` package is what populates the registry. Registering the same
        name twice is an error rather than a silent override, which turns a
        copy-pasted registration block into an immediate failure.

        Note that the registered name must also be listed in
        `apps/board_runner/task_map.py` and `cli/config.py` for the orchestrated
        flow to accept it; the host validates settings without importing this
        module, so the lists cannot be derived from the registry.

        Args:
            name: Short model name used in `settings.json` and `job.json`.
            model_cls: A `BaseModel` subclass.
            preprocess_config_cls: Dataclass type for preprocessing options. Its
                fields become the `preprocess:` override surface in
                `models_config.yaml`.
            postprocess_config_cls: Dataclass type for postprocessing options,
                backing the `postprocess:` override surface.

        Raises:
            TypeError: If `model_cls` does not inherit from `BaseModel`.
            KeyError: If `name` is already registered.
        """
        if not issubclass(model_cls, BaseModel):
            raise TypeError(f"Model class '{model_cls.__name__}' must inherit from BaseModel")
        if name in cls._registry:
            raise KeyError(f"Model '{name}' already registered")
        cls._registry[name] = {
            "model_cls": model_cls,
            "preprocess_config_cls": preprocess_config_cls,
            "postprocess_config_cls": postprocess_config_cls,
        }

    @classmethod
    def create(
        cls,
        name: str,
        *,
        config: Optional[Any] = None,
        post_config: Optional[Any] = None,
        model_metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> BaseModel:
        """Create a model instance by name, without attaching a runtime.

        Runtime is intentionally omitted so a model can be constructed and
        configured on a machine with no MERA installation. Use
        `create_with_runtime` or `BaseModel.load` to attach one later.

        Missing configs are filled in with the registered dataclass defaults, so
        the returned model is always usable as compiled.

        Args:
            name: Registered model name.
            config: Preprocess config instance. Defaults to a fresh instance of
                the registered preprocess config class.
            post_config: Postprocess config instance. Defaults to a fresh
                instance of the registered postprocess config class.
            model_metadata: Free-form context passed to the model, e.g.
                `{"model_key": ...}`.
            **kwargs: Forwarded to the model constructor.

        Returns:
            A `BaseModel` instance with `runtime` unset.

        Raises:
            KeyError: If `name` is not registered.
            TypeError: If a supplied config is not an instance of the type
                registered for this model.
        """
        entry = cls._registry.get(name)
        if entry is None:
            raise KeyError(f"Model '{name}' is not registered")

        model_cls = entry["model_cls"]

        # Create default configs when not provided
        if config is None and entry.get("preprocess_config_cls") is not None:
            config = entry["preprocess_config_cls"]()
        if post_config is None and entry.get("postprocess_config_cls") is not None:
            post_config = entry["postprocess_config_cls"]()
        if config is not None and entry.get("preprocess_config_cls") is not None:
            expected = entry["preprocess_config_cls"]
            if not isinstance(config, expected):
                raise TypeError(
                    f"Invalid preprocess config for model '{name}': expected {expected.__name__}, "
                    f"got {type(config).__name__}"
                )
        if post_config is not None and entry.get("postprocess_config_cls") is not None:
            expected = entry["postprocess_config_cls"]
            if not isinstance(post_config, expected):
                raise TypeError(
                    f"Invalid postprocess config for model '{name}': expected {expected.__name__}, "
                    f"got {type(post_config).__name__}"
                )

        # Instantiate without runtime; runtime can be attached later via
        # BaseModel.load(...) or other mechanisms.
        instance: BaseModel = model_cls(config=config, post_config=post_config, model_metadata=model_metadata, **kwargs)
        return instance

    @classmethod
    def create_with_runtime(
        cls,
        name: str,
        model_path: str,
        *,
        runtime_kwargs: Optional[Dict[str, Any]] = None,
        config: Optional[Any] = None,
        post_config: Optional[Any] = None,
        model_metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> BaseModel:
        """Create a model and attach the default DRP-AI runtime.

        Convenience wrapper over `create` plus
        `BaseModel.load(model_path, **runtime_kwargs)`, so application code never
        has to import the runtime class.

        Args:
            name: Registered model name.
            model_path: Path to the compiled MERA deployment directory.
            runtime_kwargs: Keyword arguments forwarded to `BaseModel.load`,
                e.g. `device`, `start_address`, `frequency_index`.
            config: Preprocess config instance, as in `create`.
            post_config: Postprocess config instance, as in `create`.
            model_metadata: Free-form context passed to the model.
            **kwargs: Forwarded to the model constructor.

        Returns:
            A loaded `BaseModel` instance, ready to infer.

        Raises:
            KeyError: If `name` is not registered.
            TypeError: If a supplied config is of the wrong type.
            RuntimeError: If the MERA runtime is unavailable or the deployment
                fails to load.
        """
        runtime_kwargs = runtime_kwargs or {}

        model = cls.create(name, config=config, post_config=post_config, model_metadata=model_metadata, **kwargs)
        # Use the BaseModel convenience method to load the default runtime.
        model.load(model_path, **runtime_kwargs)
        return model

    @classmethod
    def list_models(cls) -> list[str]:
        """List every registered model name.

        Useful as a first check that a new model's registration took effect,
        since it needs no board and no compiled artifacts.

        Returns:
            Registered names, sorted alphabetically.
        """
        return sorted(cls._registry.keys())


__all__ = ["ModelRegistry"]
