from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

@dataclass(frozen=True)
class ModelEntry:
    key: str
    label_map: Dict[int, str]


def _default_models_config_path() -> Path:
    return (Path(__file__).resolve().parent / "models_config.yaml").resolve()


def load_model_entry(model_key: str, models_config: Optional[str] = None) -> ModelEntry:
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError("PyYAML is required for --model_key support. Install with `pip install pyyaml`.") from exc

    cfg_path = Path(models_config).resolve() if models_config else _default_models_config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Models config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    models = data.get("models", {})
    if model_key not in models:
        raise KeyError(f"Model key '{model_key}' not found in {cfg_path}")

    entry = models[model_key] or {}
    names = entry.get("names", {})
    label_map: Dict[int, str] = {}
    if isinstance(names, dict):
        for k, v in names.items():
            label_map[int(k)] = str(v)
    else:
        raise ValueError(f"Invalid 'names' format for model key '{model_key}'. Expected mapping")

    return ModelEntry(key=model_key, label_map=label_map)
