"""Build job.json manifests and stage their inputs on the host side."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from apps.board_runner.task_map import task_for_model
from cli.config import RunSpec

JOB_SCHEMA_VERSION = "drpai_job_v1"


class JobError(Exception):
    pass


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise JobError(f"file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _detection_images(run: RunSpec) -> list[dict[str, str]]:
    return [
        {"id": image.stem, "path": f"inputs/{image.name}", "source_path": str(image)}
        for image in run.detection_images
    ]


def _evaluation_images(run: RunSpec) -> tuple[list[dict[str, str]], dict[str, str], str]:
    dataset_dir = run.evaluation_dataset
    if dataset_dir is None:
        raise JobError(f"run '{run.name}': evaluation mode requires 'evaluation.dataset'")

    ground_truth = _load_json(dataset_dir / "ground_truth.json")
    samples = ground_truth.get("samples")
    if not isinstance(samples, list) or not samples:
        raise JobError(f"run '{run.name}': ground_truth.json at {dataset_dir} has no samples")

    images = [
        {
            "id": sample["sample_id"],
            "path": f"inputs/{Path(sample['image']['path']).name}",
            "source_path": str(dataset_dir / sample["image"]["path"]),
        }
        for sample in samples
    ]

    classes = ground_truth.get("classes") or []
    label_map = {str(cls["class_id"]): cls["class_name"] for cls in classes}
    task = ground_truth.get("task") or task_for_model(run.model)
    return images, label_map, task


def build_job(
    run: RunSpec,
    *,
    mode: str,
    remote_model_path: str,
    remote_models_config: str,
) -> dict[str, Any]:
    if mode == "detection":
        images = _detection_images(run)
        if not images:
            raise JobError(f"run '{run.name}': detection mode requires 'detection.images'")
        label_map: dict[str, str] = {}
        task = task_for_model(run.model)
    elif mode == "evaluation":
        images, label_map, task = _evaluation_images(run)
    else:
        raise JobError(f"run '{run.name}': unsupported mode {mode!r}")

    return {
        "schema_version": JOB_SCHEMA_VERSION,
        "job_id": run.name,
        "mode": mode,
        "model": run.model,
        "model_key": run.model_key,
        "model_path": remote_model_path,
        "models_config": remote_models_config,
        "task": task,
        "label_map": label_map,
        "visualize": run.visualize,
        "debug": run.debug,
        "images": images,
    }


def stage_job(job: dict[str, Any], run: RunSpec, staging_root: Path) -> Path:
    """Write job.json and copy every input image into a local staging directory,
    ready for cli.remote.stage_job to push to the board. Keyed by the job's own
    job_id rather than the run name, since one run can stage more than one job
    (a detection pass and an evaluation pass) under the same run name."""
    job_dir = staging_root / str(job["job_id"])
    if job_dir.exists():
        shutil.rmtree(job_dir)
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(parents=True)

    for image in job["images"]:
        source = Path(image["source_path"])
        if not source.exists():
            raise JobError(f"run '{run.name}': image not found: {source}")
        shutil.copy2(source, inputs_dir / Path(image["path"]).name)

    job_path = job_dir / "job.json"
    with job_path.open("w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)

    return job_dir
