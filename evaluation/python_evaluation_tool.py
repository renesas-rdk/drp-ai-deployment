from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.communication.embedded_client import (
    DEFAULT_REQUEST_TOPIC,
    DEFAULT_RESPONSE_TOPIC,
    collect_embedded_predictions,
)
from evaluation.evaluation_core.io import ensure_output_dir, load_dataset_meta, load_ground_truth, load_prediction_from_file
from evaluation.evaluation_core.matching import match_prediction_to_gt_sample
from evaluation.metrics.metrics_detection import evaluate_detection
from evaluation.metrics.metrics_keypoint import evaluate_keypoints
from evaluation.metrics.metrics_obb import evaluate_obb
from evaluation.evaluation_core.parsers import (
    build_class_map,
    parse_gt_objects_for_task,
    parse_prediction_objects_for_task,
    prediction_set_entries,
    prediction_file_name,
    sample_image_size,
    validate_dataset_contract,
    validate_prediction_set_contract,
)
from evaluation.evaluation_core.schemas import EvaluationError, MetricOutput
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
    parser = argparse.ArgumentParser(description="Host PC evaluation tool for embedded DRP-AI prediction validation")
    parser.add_argument("--dataset", required=True, help="Path to dataset folder containing dataset_meta.json and ground_truth.json")
    parser.add_argument("--out", required=True, help="Output report directory")
    parser.add_argument("--request-topic", default=DEFAULT_REQUEST_TOPIC, help="ROS2 std_msgs/String request topic")
    parser.add_argument("--response-topic", default=DEFAULT_RESPONSE_TOPIC, help="ROS2 std_msgs/String response topic")
    parser.add_argument("--ros-static-peer", help="Embedded board IP address for ROS_STATIC_PEERS")
    parser.add_argument("--model", required=True, help="Registered model name: hrnetv2, mediapipe, yolov8_detect, yolov8_obb, or yolox")
    parser.add_argument("--model-path", required=True, help="Compiled model deployment folder path on the embedded board")
    parser.add_argument("--model-key", help="Optional model key from apps/embedded_inference_server/models_config.yaml")
    parser.add_argument("--models-config", help="Optional override models_config.yaml path used by the embedded server")
    parser.add_argument("--request-timeout", type=float, default=60.0, help="ROS2 response timeout in seconds")
    parser.add_argument("--save-visualizations", action="store_true", help="Save per-image visualizations returned by the embedded board")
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


def _evaluate_one_prediction(
    *,
    prediction: dict[str, Any],
    samples: list[dict[str, Any]],
    task: str,
    class_map: dict[int, str],
    args: argparse.Namespace,
) -> tuple[str, MetricOutput, list[str]]:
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

    return sample_id, metrics, match_warnings + metrics.warnings


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _int_metric(metrics: dict[str, Any], key: str) -> int:
    value = metrics.get(key)
    return int(value) if isinstance(value, int) else 0


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _weighted_mean_by_tp(outputs: list[MetricOutput], key: str) -> float:
    numerator = 0.0
    denominator = 0
    for output in outputs:
        tp = _int_metric(output.overall, "tp")
        value = _number(output.overall.get(key))
        if tp > 0 and value is not None:
            numerator += value * tp
            denominator += tp
    return numerator / denominator if denominator > 0 else 0.0


def _mean_metric(outputs: list[MetricOutput], key: str) -> float:
    values = [value for output in outputs if (value := _number(output.overall.get(key))) is not None]
    return _mean(values)


def _aggregate_detection_outputs(
    outputs: list[MetricOutput],
    class_map: dict[int, str],
    *,
    iou_key: str,
) -> MetricOutput:
    tp = sum(_int_metric(output.overall, "tp") for output in outputs)
    fp = sum(_int_metric(output.overall, "fp") for output in outputs)
    fn = sum(_int_metric(output.overall, "fn") for output in outputs)
    precision, recall, f1 = _prf(tp, fp, fn)

    per_class: dict[str, Any] = {}
    for class_id in sorted(class_map):
        cls_metrics = [output.per_class.get(str(class_id), {}) for output in outputs]
        cls_tp = sum(_int_metric(metrics, "tp") for metrics in cls_metrics)
        cls_fp = sum(_int_metric(metrics, "fp") for metrics in cls_metrics)
        cls_fn = sum(_int_metric(metrics, "fn") for metrics in cls_metrics)
        cls_precision, cls_recall, cls_f1 = _prf(cls_tp, cls_fp, cls_fn)

        iou_numerator = 0.0
        iou_denominator = 0
        for metrics in cls_metrics:
            metric_tp = _int_metric(metrics, "tp")
            metric_iou = _number(metrics.get(iou_key))
            if metric_tp > 0 and metric_iou is not None:
                iou_numerator += metric_iou * metric_tp
                iou_denominator += metric_tp

        ap50_values = [value for metrics in cls_metrics if (value := _number(metrics.get("ap_50"))) is not None]
        ap50_95_values = [value for metrics in cls_metrics if (value := _number(metrics.get("ap_50_95"))) is not None]
        per_class[str(class_id)] = {
            "class_id": class_id,
            "class_name": class_map[class_id],
            "tp": cls_tp,
            "fp": cls_fp,
            "fn": cls_fn,
            "precision": cls_precision,
            "recall": cls_recall,
            "f1": cls_f1,
            iou_key: iou_numerator / iou_denominator if iou_denominator > 0 else 0.0,
            "ap_50": _mean(ap50_values) if ap50_values else None,
            "ap_50_95": _mean(ap50_95_values) if ap50_95_values else None,
        }

    overall = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        iou_key: _weighted_mean_by_tp(outputs, iou_key),
        "map_50": _mean_metric(outputs, "map_50"),
        "map_50_95": _mean_metric(outputs, "map_50_95"),
    }
    return MetricOutput(
        overall=overall,
        per_class=per_class,
        per_keypoint={},
        sample_metrics=overall,
        warnings=[],
    )


def _aggregate_keypoint_outputs(outputs: list[MetricOutput]) -> MetricOutput:
    per_keypoint_values: list[list[float]] = []
    for output in outputs:
        errors = output.per_keypoint.get("per_keypoint_error_px")
        if not isinstance(errors, list):
            continue
        while len(per_keypoint_values) < len(errors):
            per_keypoint_values.append([])
        for index, value in enumerate(errors):
            number = _number(value)
            if number is not None:
                per_keypoint_values[index].append(number)

    norm_modes = {
        str(output.overall.get("norm_mode"))
        for output in outputs
        if isinstance(output.overall.get("norm_mode"), str)
    }
    norm_mode = next(iter(norm_modes)) if len(norm_modes) == 1 else "mixed"
    overall = {
        "mean_epe_px": _mean_metric(outputs, "mean_epe_px"),
        "mean_nme": _mean_metric(outputs, "mean_nme"),
        "pck": _mean_metric(outputs, "pck"),
        "norm_mode": norm_mode,
    }
    return MetricOutput(
        overall=overall,
        per_class={},
        per_keypoint={
            "per_keypoint_error_px": [_mean(values) if values else None for values in per_keypoint_values],
        },
        sample_metrics=overall,
        warnings=[],
    )


def _aggregate_metric_outputs(
    outputs: list[MetricOutput],
    task: str,
    class_map: dict[int, str],
) -> MetricOutput:
    if not outputs:
        raise EvaluationError("No predictions were evaluated")
    if len(outputs) == 1:
        return outputs[0]
    if task == "detection":
        return _aggregate_detection_outputs(outputs, class_map, iou_key="mean_iou")
    if task == "obb_detection":
        return _aggregate_detection_outputs(outputs, class_map, iou_key="mean_obb_iou")
    if task == "keypoint_2d":
        return _aggregate_keypoint_outputs(outputs)
    raise EvaluationError(f"Unsupported task: {task}")


def _summary_base(
    *,
    dataset_meta: dict[str, Any],
    ground_truth: dict[str, Any],
    task: str,
    prediction_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "dataset_name": ground_truth.get("dataset_name") or dataset_meta.get("dataset_name"),
        "task": task,
        "target_model": ground_truth.get("target_model") or dataset_meta.get("target_model"),
        "prediction_file": prediction_file_name(prediction_path),
        "thresholds": {
            "conf_thres": float(args.conf_thres),
            "iou_thres": float(args.iou_thres),
            "pck_thres": float(args.pck_thres),
            "strict": bool(args.strict),
        },
        "metric_reference": METRIC_REFERENCES[task],
    }


def evaluate_prediction_set(
    *,
    dataset_meta: dict[str, Any],
    ground_truth: dict[str, Any],
    prediction: dict[str, Any],
    prediction_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[Path]]:
    validate_dataset_contract(dataset_meta, ground_truth)
    class_map = build_class_map(ground_truth)

    task, task_warnings = _task_from_dataset(dataset_meta, ground_truth)

    samples = ground_truth.get("samples")
    if not isinstance(samples, list):
        raise EvaluationError("ground_truth.json contains no samples")

    validate_prediction_set_contract(prediction, task, class_map)
    predictions = prediction_set_entries(prediction)
    metric_outputs: list[MetricOutput] = []
    per_sample_rows: list[dict[str, Any]] = []
    warnings = task_warnings[:]

    for prediction_entry in predictions:
        sample_id, metrics, entry_warnings = _evaluate_one_prediction(
            prediction=prediction_entry,
            samples=samples,
            task=task,
            class_map=class_map,
            args=args,
        )
        metric_outputs.append(metrics)
        per_sample_rows.append(
            {
                "sample_id": sample_id,
                "prediction_id": prediction_entry.get("prediction_id"),
                **metrics.sample_metrics,
            }
        )
        warnings.extend(f"{sample_id}: {warning}" for warning in entry_warnings)

    metrics = _aggregate_metric_outputs(metric_outputs, task, class_map)
    summary = {
        **_summary_base(
            dataset_meta=dataset_meta,
            ground_truth=ground_truth,
            task=task,
            prediction_path=prediction_path,
            args=args,
        ),
        "sample_id": f"{len(per_sample_rows)} matched samples",
        "sample_count": len(per_sample_rows),
        "overall": metrics.overall,
        "per_class": metrics.per_class,
        "per_keypoint": metrics.per_keypoint,
        "warnings": warnings,
        "metrics_note": (
            "Overall metrics are aggregated from per-image evaluations so matching never crosses image boundaries."
        ),
    }

    output_paths = export_reports(
        out_dir=out_dir,
        summary=summary,
        per_sample_rows=per_sample_rows,
        export_json=bool(args.export_json),
        export_csv=bool(args.export_csv),
    )

    return summary, per_sample_rows, output_paths


def run_evaluation(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]], list[Path]]:
    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out)

    dataset_meta = load_dataset_meta(dataset_dir)
    ground_truth = load_ground_truth(dataset_dir)
    validate_dataset_contract(dataset_meta, ground_truth)
    task, _task_warnings = _task_from_dataset(dataset_meta, ground_truth)

    prediction_path = collect_embedded_predictions(
        dataset_dir=dataset_dir,
        ground_truth=ground_truth,
        task=task,
        out_dir=out_dir,
        model=str(args.model),
        model_path=str(args.model_path),
        model_key=args.model_key,
        models_config=args.models_config,
        request_timeout=float(args.request_timeout),
        save_visualizations=bool(args.save_visualizations),
        request_topic=str(args.request_topic),
        response_topic=str(args.response_topic),
        ros_static_peer=args.ros_static_peer,
    )
    prediction = load_prediction_from_file(prediction_path)

    return evaluate_prediction_set(
        dataset_meta=dataset_meta,
        ground_truth=ground_truth,
        prediction=prediction,
        prediction_path=prediction_path,
        out_dir=out_dir,
        args=args,
    )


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
