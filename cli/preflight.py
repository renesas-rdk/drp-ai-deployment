"""Every failure detectable before the board is contacted."""

from __future__ import annotations

from pathlib import Path

from apps.board_runner.model_config_loader import load_model_entry
from cli import remote
from cli.config import RunSpec
from drpai import model_dir


class PreflightError(Exception):
    pass


def _check_model_key(run: RunSpec, errors: list[str]) -> None:
    if not run.model_key:
        return
    try:
        load_model_entry(run.model_key, str(run.models_config))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        errors.append(f"run '{run.name}': model_key {run.model_key!r} invalid: {exc}")


def _check_models_config_in_repo(run: RunSpec, repo_root: Path, errors: list[str]) -> None:
    try:
        run.models_config.relative_to(repo_root)
    except ValueError:
        errors.append(
            f"run '{run.name}': models_config {run.models_config} is outside the repository "
            f"({repo_root}) and cannot be mirrored to the board"
        )


def _check_model_dir(run: RunSpec, errors: list[str]) -> None:
    try:
        model_dir.validate(run.model_path)
    except model_dir.ModelDirError as exc:
        errors.append(f"run '{run.name}': {exc}")


def _check_detection_images(run: RunSpec, errors: list[str]) -> None:
    for image in run.detection_images:
        if not image.is_file():
            errors.append(f"run '{run.name}': detection image not found: {image}")


def _check_evaluation_dataset(run: RunSpec, errors: list[str]) -> None:
    dataset_dir = run.evaluation_dataset
    if dataset_dir is None:
        return
    meta_path = dataset_dir / "dataset_meta.json"
    gt_path = dataset_dir / "ground_truth.json"
    if not meta_path.is_file():
        errors.append(f"run '{run.name}': dataset_meta.json not found: {meta_path}")
        return
    if not gt_path.is_file():
        errors.append(f"run '{run.name}': ground_truth.json not found: {gt_path}")
        return

    import json

    dataset_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))

    target_model = (dataset_meta.get("target_model") or {}).get("model_name")
    if target_model and target_model != run.model:
        errors.append(
            f"run '{run.name}': dataset target model {target_model!r} does not match run model {run.model!r}"
        )

    samples = ground_truth.get("samples") or []
    for sample in samples:
        sample_id = sample.get("sample_id")
        image_path = (sample.get("image") or {}).get("path")
        if not image_path:
            continue
        stem = Path(image_path).stem
        if stem != sample_id:
            errors.append(
                f"run '{run.name}': sample_id {sample_id!r} does not match image filename stem {stem!r} ({image_path})"
            )


def preflight_runs(board: remote.BoardConfig, repo_root: Path, runs: list[RunSpec], *, verbose: bool = False) -> None:
    """Validate every selected run before any board contact. Raises PreflightError
    with every problem found, so a typo in the last run is caught before the first
    run's board work begins."""
    errors: list[str] = []

    for run in runs:
        if not run.model_path.exists():
            errors.append(f"run '{run.name}': model_path not found: {run.model_path}")
        else:
            _check_model_dir(run, errors)
        if not run.models_config.exists():
            errors.append(f"run '{run.name}': models_config not found: {run.models_config}")
        else:
            _check_models_config_in_repo(run, repo_root, errors)
            _check_model_key(run, errors)
        _check_detection_images(run, errors)
        _check_evaluation_dataset(run, errors)

    if errors:
        raise PreflightError("\n".join(errors))

    remote.check_board_reachable(board, verbose=verbose)
