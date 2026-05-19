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
        """Create a model instance by name. Runtime is intentionally omitted; use
        `create_with_runtime` or `BaseModel.load` to attach a runtime later.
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
        """Create a model and call `BaseModel.load(model_path, **runtime_kwargs)`
        to attach the default DRP-AI runtime. This avoids exposing the runtime
        class to application code.
        """
        runtime_kwargs = runtime_kwargs or {}

        model = cls.create(name, config=config, post_config=post_config, model_metadata=model_metadata, **kwargs)
        # Use the BaseModel convenience method to load the default runtime.
        model.load(model_path, **runtime_kwargs)
        return model

    @classmethod
    def list_models(cls) -> list[str]:
        return sorted(cls._registry.keys())


__all__ = ["ModelRegistry"]
