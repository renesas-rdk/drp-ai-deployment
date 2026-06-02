from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import EvaluationError


def _load_json(path: Path, description: str) -> dict[str, Any]:
    if not path.exists():
        raise EvaluationError(f"{description} not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"Invalid JSON in {description}: {path}") from exc
    if not isinstance(data, dict):
        raise EvaluationError(f"{description} must be a JSON object: {path}")
    return data


def load_dataset_meta(dataset_dir: Path) -> dict[str, Any]:
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise EvaluationError(f"Dataset folder not found: {dataset_dir}")
    return _load_json(dataset_dir / "dataset_meta.json", "dataset_meta.json")


def load_ground_truth(dataset_dir: Path) -> dict[str, Any]:
    return _load_json(dataset_dir / "ground_truth.json", "ground_truth.json")


def load_prediction_from_file(prediction_path: Path) -> dict[str, Any]:
    return _load_json(prediction_path, "prediction JSON")


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def ensure_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
