from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass(frozen=True)
class ModelEntry:
    key: str
    label_map: Dict[int, str]
    preprocess_overrides: Dict[str, Any]
    postprocess_overrides: Dict[str, Any]


def default_models_config_path() -> Path:
    return (Path(__file__).resolve().parents[2] / "models_config.yaml").resolve()


def _read_mapping_field(entry: dict[str, Any], field_name: str, model_key: str) -> Dict[str, Any]:
    raw = entry.get(field_name, {})
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid '{field_name}' format for model key '{model_key}'. Expected mapping")
    return {str(k): v for k, v in raw.items()}


def load_model_entry(model_key: str, models_config: Optional[str] = None) -> ModelEntry:
    cfg_path = Path(models_config).resolve() if models_config else default_models_config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Models config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    models = data.get("models", {})
    if model_key not in models:
        raise KeyError(f"Model key '{model_key}' not found in {cfg_path}")

    entry = models[model_key] or {}
    if not isinstance(entry, dict):
        raise ValueError(f"Invalid model entry for model key '{model_key}'. Expected mapping")

    names = entry.get("names", {})
    label_map: Dict[int, str] = {}
    if isinstance(names, dict):
        for k, v in names.items():
            label_map[int(k)] = str(v)
    else:
        raise ValueError(f"Invalid 'names' format for model key '{model_key}'. Expected mapping")

    preprocess_overrides = _read_mapping_field(entry, "preprocess", model_key)
    postprocess_overrides = _read_mapping_field(entry, "postprocess", model_key)
    return ModelEntry(
        key=model_key,
        label_map=label_map,
        preprocess_overrides=preprocess_overrides,
        postprocess_overrides=postprocess_overrides,
    )
