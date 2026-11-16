from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apps.board_runner.inference_runner import InferenceRunner, result_to_payload
from apps.board_runner.resource_profiler import ResourceProfiler
from apps.board_runner.task_map import result_type_for_task
from apps.drpai_demo.utility import draw_result

# Number of warm-up runs for the board.
BOARD_WARMUP_RUNS = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one DRP-AI board job from a job.json manifest")
    parser.add_argument("--job", required=True, help="Path to job.json")
    parser.add_argument("--out", required=True, help="Output directory for embedded_prediction_set.json")
    return parser.parse_args()


def load_job(job_path: Path) -> dict[str, Any]:
    with job_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def render_visualization(*, image_rgb: Any, model_name: str, result: Any, label_map: dict[int, str], output_path: Path) -> None:
    import cv2

    options = {"is_rgb": True, "display_scores": False, "label_map": label_map}
    vis = draw_result(image_rgb.copy(), model_name, result, options=options)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(os.fspath(output_path), vis):
        raise OSError(f"Failed to save visualization: {output_path}")


def run_job(job: dict[str, Any], job_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    profiler = ResourceProfiler()
    runner = InferenceRunner(
        model_name=job["model"],
        model_path=job["model_path"],
        model_key=job.get("model_key"),
        models_config=job.get("models_config"),
        label_map=job.get("label_map"),
        resource_profiler=profiler,
    )
    profiler.mark_model_loaded()

    buffered = []
    try:
        if job["images"]:
            runner.warmup(job_dir / job["images"][0]["path"], runs=BOARD_WARMUP_RUNS)
        for image in job["images"]:
            timed = runner.run(job_dir / image["path"], prediction_id=image["id"])
            buffered.append((image, timed))
    finally:
        runner.close()

    profiling = profiler.finalize()
    profiler.close()

    visualize = bool(job.get("visualize", False))
    predictions = []
    for image, timed in buffered:
        if visualize:
            render_visualization(
                image_rgb=timed.image_rgb,
                model_name=job["model"],
                result=timed.result,
                label_map=runner.label_map,
                output_path=out_dir / "visualizations" / f"{image['id']}.jpg",
            )
        predictions.append(
            {
                "prediction_id": image["id"],
                "image_path": image["source_path"],
                "latency_ms": timed.latency_ms,
                "result": result_to_payload(timed.result),
            }
        )

    prediction_set = {
        "schema_version": "drpai_embedded_prediction",
        "prediction_id": job["job_id"],
        "inference": {
            "model_name": job["model"],
            "model_key": job.get("model_key"),
            "model_path": job["model_path"],
            "task": job["task"],
            "label_map": {str(key): value for key, value in sorted(runner.label_map.items())},
        },
        "result_type": result_type_for_task(job["task"]),
        "predictions": predictions,
        "prediction_count": len(predictions),
        "profiling": profiling,
    }

    with (out_dir / "embedded_prediction_set.json").open("w", encoding="utf-8") as f:
        json.dump(prediction_set, f, indent=2)


def main() -> int:
    args = parse_args()
    job_path = Path(args.job).resolve()

    try:
        job = load_job(job_path)
    except Exception as exc:
        print(f"[ERROR] Failed to read job manifest {job_path}: {exc}", file=sys.stderr)
        return 1

    if job.get("debug"):
        os.environ["DEBUG"] = "1"

    try:
        run_job(job, job_path.parent, Path(args.out))
    except Exception as exc:
        print(f"[ERROR] Job {job.get('job_id', '<unknown>')} failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
