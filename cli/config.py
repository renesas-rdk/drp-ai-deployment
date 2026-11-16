"""Parse settings.json into a validated RunSpec per run."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from cli.remote import BoardConfig

SCHEMA_VERSION = "drpai_run_config_v1"

VALID_MODELS = {"hrnetv2", "mediapipe", "yolov8_detect", "yolov8_obb", "yolox"}


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class EvaluationSettings:
    conf_thres: float = 0.25
    iou_thres: float = 0.50
    pck_thres: float = 0.05
    strict: bool = True
    export_json: bool = True
    export_csv: bool = True
    warmup_samples: int = 0
    profiling: bool = True


@dataclass(frozen=True)
class RunSpec:
    name: str
    model: str
    model_path: Path
    model_key: str | None
    models_config: Path
    remote_model_path: str | None
    detection_images: tuple[Path, ...]
    evaluation_dataset: Path | None
    visualize: bool
    debug: bool
    evaluation: EvaluationSettings


@dataclass(frozen=True)
class Config:
    board: BoardConfig
    runs: tuple[RunSpec, ...]


def _resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else base_dir / path).resolve()


def _merge_evaluation(defaults: dict[str, Any], overrides: dict[str, Any]) -> EvaluationSettings:
    fields = EvaluationSettings()
    merged = {**vars(fields), **defaults, **overrides}
    return EvaluationSettings(**{key: merged[key] for key in vars(fields)})


def _parse_board(raw: dict[str, Any]) -> BoardConfig:
    missing = [key for key in ("host", "user", "workspace") if key not in raw]
    if missing:
        raise ConfigError(f"settings.json 'board' is missing required key(s): {', '.join(missing)}")
    return BoardConfig(
        host=str(raw["host"]),
        user=str(raw["user"]),
        workspace=str(raw["workspace"]),
        venv=raw.get("venv"),
        ssh_key=raw.get("ssh_key"),
        password_env=raw.get("password_env"),
    )


def _validate_run_name(name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise ConfigError(f"run name must be a non-empty string, got {name!r}")
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise ConfigError(f"run name must be a single path component, got {name!r}")
    return name


def _parse_run(raw: dict[str, Any], *, base_dir: Path, defaults: dict[str, Any]) -> RunSpec:
    name = _validate_run_name(raw.get("name"))

    model = raw.get("model")
    if model not in VALID_MODELS:
        raise ConfigError(f"run '{name}': unsupported model {model!r}, expected one of {sorted(VALID_MODELS)}")

    model_path_raw = raw.get("model_path")
    if not model_path_raw:
        raise ConfigError(f"run '{name}': 'model_path' is required")

    models_config = _resolve_path(
        base_dir, raw.get("models_config") or defaults.get("models_config", "models_config.yaml")
    )

    detection = raw.get("detection") or {}
    detection_images = tuple(_resolve_path(base_dir, image) for image in detection.get("images") or [])

    evaluation_raw = raw.get("evaluation") or {}
    dataset_raw = evaluation_raw.get("dataset")
    evaluation_overrides = {key: value for key, value in evaluation_raw.items() if key != "dataset"}
    evaluation_dataset = _resolve_path(base_dir, dataset_raw) if dataset_raw else None

    return RunSpec(
        name=name,
        model=model,
        model_path=_resolve_path(base_dir, model_path_raw),
        model_key=raw.get("model_key"),
        models_config=models_config,
        remote_model_path=raw.get("remote_model_path"),
        detection_images=detection_images,
        evaluation_dataset=evaluation_dataset,
        visualize=bool(raw.get("visualize", defaults.get("visualize", True))),
        debug=bool(raw.get("debug", defaults.get("debug", False))),
        evaluation=_merge_evaluation(defaults.get("evaluation") or {}, evaluation_overrides),
    )


def load_config(config_path: Path) -> Config:
    if not config_path.exists():
        raise ConfigError(f"settings file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    base_dir = config_path.resolve().parent
    board = _parse_board(data.get("board") or {})
    defaults = data.get("defaults") or {}
    runs_raw = data.get("runs") or []
    if not runs_raw:
        raise ConfigError("settings.json defines no runs")

    runs = tuple(_parse_run(run, base_dir=base_dir, defaults=defaults) for run in runs_raw)
    names = [run.name for run in runs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ConfigError(f"duplicate run name(s): {', '.join(duplicates)}")

    return Config(board=board, runs=runs)


def select_runs(config: Config, names: list[str] | None) -> tuple[RunSpec, ...]:
    if not names:
        return config.runs
    by_name = {run.name: run for run in config.runs}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ConfigError(f"unknown run name(s): {', '.join(unknown)}")
    return tuple(by_name[name] for name in names)


def apply_run_overrides(
    run: RunSpec,
    *,
    model_path: str | None = None,
    images: list[str] | None = None,
    dataset: str | None = None,
    visualize: bool | None = None,
    debug: bool | None = None,
    base_dir: Path | None = None,
) -> RunSpec:
    base_dir = base_dir or Path.cwd()
    changes: dict[str, Any] = {}
    if model_path is not None:
        changes["model_path"] = _resolve_path(base_dir, model_path)
    if images is not None:
        changes["detection_images"] = tuple(_resolve_path(base_dir, image) for image in images)
    if dataset is not None:
        changes["evaluation_dataset"] = _resolve_path(base_dir, dataset)
    if visualize is not None:
        changes["visualize"] = visualize
    if debug is not None:
        changes["debug"] = debug
    return replace(run, **changes) if changes else run


def apply_evaluation_overrides(run: RunSpec, **overrides: Any) -> RunSpec:
    changes = {key: value for key, value in overrides.items() if value is not None}
    if not changes:
        return run
    return replace(run, evaluation=replace(run.evaluation, **changes))
