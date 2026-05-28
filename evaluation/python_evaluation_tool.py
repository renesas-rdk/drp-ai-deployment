from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluation_core.io import ensure_output_dir, load_dataset_meta, load_ground_truth, load_prediction_from_file
from evaluation.evaluation_core.matching import match_prediction_to_gt_sample
from evaluation.metrics.metrics_detection import evaluate_detection
from evaluation.metrics.metrics_keypoint import evaluate_keypoints
from evaluation.metrics.metrics_obb import evaluate_obb
from evaluation.evaluation_core.parsers import (
    build_class_map,
    parse_gt_objects_for_task,
    parse_prediction_objects_for_task,
    prediction_file_name,
    sample_image_size,
    validate_dataset_contract,
    validate_prediction_contract,
)
from evaluation.evaluation_core.schemas import EvaluationError
from evaluation.evaluation_core.report import print_result_tables, write_per_sample_csv, write_summary_json, write_summary_md


METRIC_REFERENCES = {
    "detection": (
        "COCO/YOLO-style class-aware greedy matching with AP metrics: "
        "mAP@0.50 and mAP@0.50:0.95 (10 IoU thresholds, 101-point interpolation). "
        "mAP averages classes with at least one GT object in the matched sample. "
        "Also reports precision/recall/F1 and mean IoU at the configured --iou-thres."
    ),
    "obb_detection": (
        "Ultralytics-style OBB validation with class-aware polygon matching and AP metrics: "
        "mAP@0.50 and mAP@0.50:0.95 (10 IoU thresholds, 101-point interpolation). "
        "mAP averages classes with at least one GT object in the matched sample. "
        "Also reports precision/recall/F1 and mean polygon IoU at the configured --iou-thres."
    ),
    "keypoint_2d": (
        "MMPose-style EPE/MPJPE, NME, and PCK for 2D keypoints."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Host PC evaluation tool for DRP-AI prediction validation")
    parser.add_argument("--dataset", required=True, help="Path to dataset folder containing dataset_meta.json and ground_truth.json")
    parser.add_argument("--prediction", required=True, help="Path to embedded prediction JSON file (offline stub input)")
    parser.add_argument("--out", required=True, help="Output report directory")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Prediction confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.50, help="IoU threshold for detection and OBB matching")
    parser.add_argument("--pck-thres", type=float, default=0.05, help="Normalized PCK threshold for keypoints")
    parser.add_argument("--strict", action="store_true", help="Enable strict sample matching and validation behavior")
    parser.add_argument("--export-json", action="store_true", help="Export summary.json")
    parser.add_argument("--export-csv", action="store_true", help="Export per_sample.csv")
    return parser.parse_args()


def _task_from_dataset(dataset_meta: dict[str, Any], ground_truth: dict[str, Any]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    meta_task = dataset_meta.get("task")
    gt_task = ground_truth.get("task")

    if isinstance(meta_task, str) and isinstance(gt_task, str) and meta_task != gt_task:
        warnings.append(
            f"dataset_meta task '{meta_task}' differs from ground_truth task '{gt_task}'. "
            "Evaluator uses ground_truth task."
        )

    if isinstance(gt_task, str):
        return gt_task, warnings
    if isinstance(meta_task, str):
        warnings.append("ground_truth task missing; evaluator fell back to dataset_meta task.")
        return meta_task, warnings

    raise EvaluationError("Unsupported task: missing task in dataset metadata")


def export_reports(
    out_dir: Path,
    summary: dict[str, Any],
    per_sample_rows: list[dict[str, Any]],
    *,
    export_json: bool,
    export_csv: bool,
) -> list[Path]:
    ensure_output_dir(out_dir)
    output_paths = [write_summary_md(out_dir, summary, per_sample_rows)]
    if export_json:
        output_paths.append(write_summary_json(out_dir, summary))
    if export_csv:
        output_paths.append(write_per_sample_csv(out_dir, per_sample_rows))
    return output_paths


def run_evaluation(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]], list[Path]]:
    dataset_dir = Path(args.dataset)
    prediction_path = Path(args.prediction)
    out_dir = Path(args.out)

    dataset_meta = load_dataset_meta(dataset_dir)
    ground_truth = load_ground_truth(dataset_dir)
    prediction = load_prediction_from_file(prediction_path)

    validate_dataset_contract(dataset_meta, ground_truth)
    class_map = build_class_map(ground_truth)

    task, task_warnings = _task_from_dataset(dataset_meta, ground_truth)
    validate_prediction_contract(prediction, task, class_map)

    samples = ground_truth.get("samples")
    if not isinstance(samples, list):
        raise EvaluationError("ground_truth.json contains no samples")

    matched_sample, match_warnings = match_prediction_to_gt_sample(prediction, samples, strict=args.strict)
    sample_id = str(matched_sample.get("sample_id", "<unknown>"))

    gt_objects = parse_gt_objects_for_task(matched_sample, task, class_map)
    pred_objects = parse_prediction_objects_for_task(
        prediction=prediction,
        task=task,
        class_map=class_map,
        conf_thres=float(args.conf_thres),
    )

    if task == "detection":
        metrics = evaluate_detection(gt_objects, pred_objects, class_map=class_map, iou_thres=float(args.iou_thres))
    elif task == "obb_detection":
        metrics = evaluate_obb(gt_objects, pred_objects, class_map=class_map, iou_thres=float(args.iou_thres))
    elif task == "keypoint_2d":
        image_width, image_height = sample_image_size(matched_sample)
        metrics = evaluate_keypoints(
            gt_objects,
            pred_objects,
            image_width=image_width,
            image_height=image_height,
            pck_thres=float(args.pck_thres),
        )
    else:
        raise EvaluationError(f"Unsupported task: {task}")

    warnings = task_warnings + match_warnings + metrics.warnings
    summary = {
        "dataset_name": ground_truth.get("dataset_name") or dataset_meta.get("dataset_name"),
        "task": task,
        "target_model": ground_truth.get("target_model") or dataset_meta.get("target_model"),
        "prediction_file": prediction_file_name(prediction_path),
        "sample_id": sample_id,
        "thresholds": {
            "conf_thres": float(args.conf_thres),
            "iou_thres": float(args.iou_thres),
            "pck_thres": float(args.pck_thres),
            "strict": bool(args.strict),
        },
        "metric_reference": METRIC_REFERENCES[task],
        "overall": metrics.overall,
        "per_class": metrics.per_class,
        "per_keypoint": metrics.per_keypoint,
        "warnings": warnings,
    }

    per_sample_row = {"sample_id": sample_id, **metrics.sample_metrics}
    per_sample_rows = [per_sample_row]

    output_paths = export_reports(
        out_dir=out_dir,
        summary=summary,
        per_sample_rows=per_sample_rows,
        export_json=bool(args.export_json),
        export_csv=bool(args.export_csv),
    )

    return summary, per_sample_rows, output_paths


def main() -> int:
    args = parse_args()
    try:
        summary, per_sample_rows, output_paths = run_evaluation(args)
    except EvaluationError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(f"[ERROR] Unexpected failure: {exc}", file=sys.stderr)
        return 3

    print_result_tables(summary, per_sample_rows)

    print("\nReport files")
    for output_path in output_paths:
        print(f"- {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
