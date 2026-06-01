from __future__ import annotations

from pathlib import Path
from typing import Any

from ..metrics.metrics_obb import rotated_box_to_polygon
from .schemas import DetectionObject, EvaluationError, KeypointObject, OBBObject

TASK_TO_RESULT_TYPE = {
    "detection": "Detections",
    "obb_detection": "OBBDetections",
    "keypoint_2d": "Keypoints",
}

PREDICTION_ENTRY_SCHEMA_VERSION = "drpai_embedded_prediction_entry_v1"
PREDICTION_SET_SCHEMA_VERSION = "drpai_embedded_prediction_set_v1"


def expected_result_type(task: str) -> str:
    if task not in TASK_TO_RESULT_TYPE:
        raise EvaluationError(f"Unsupported task: {task}")
    return TASK_TO_RESULT_TYPE[task]


def validate_dataset_contract(dataset_meta: dict[str, Any], ground_truth: dict[str, Any]) -> None:
    task = ground_truth.get("task") or dataset_meta.get("task")
    if not task:
        raise EvaluationError("Unsupported task: missing task in dataset metadata")
    if task not in TASK_TO_RESULT_TYPE:
        raise EvaluationError(f"Unsupported task: {task}")

    coordinate_format = ground_truth.get("coordinate_format") or dataset_meta.get("coordinate_format")
    if coordinate_format != "absolute_pixel":
        raise EvaluationError(
            "Unsupported coordinate_format: "
            f"{coordinate_format}. Only 'absolute_pixel' is supported."
        )

    samples = ground_truth.get("samples")
    if not isinstance(samples, list) or not samples:
        raise EvaluationError("ground_truth.json contains no samples")


def build_class_map(ground_truth: dict[str, Any]) -> dict[int, str]:
    classes = ground_truth.get("classes")
    if not isinstance(classes, list) or not classes:
        raise EvaluationError("ground_truth.json contains no classes")
    class_map: dict[int, str] = {}
    for cls in classes:
        if not isinstance(cls, dict):
            raise EvaluationError("Invalid class entry in ground_truth.json")
        class_id = cls.get("class_id")
        class_name = cls.get("class_name")
        if not isinstance(class_id, int) or not isinstance(class_name, str):
            raise EvaluationError("Invalid class entry in ground_truth.json")
        class_map[class_id] = class_name
    return class_map


def validate_prediction_contract(
    prediction: dict[str, Any],
    task: str,
    class_map: dict[int, str],
) -> None:
    inference = prediction.get("inference")
    result_type = prediction.get("result_type")
    result = prediction.get("result")

    if not isinstance(inference, dict):
        raise EvaluationError("Prediction JSON missing inference object")
    if not isinstance(inference.get("model_name"), str):
        raise EvaluationError("Prediction JSON missing model_name")
    if not isinstance(inference.get("image_path"), str):
        raise EvaluationError("Prediction JSON missing image_path")
    if not isinstance(result_type, str):
        raise EvaluationError("Prediction JSON missing result_type")
    if not isinstance(result, dict):
        raise EvaluationError("Prediction JSON missing result object")

    expected = expected_result_type(task)
    if result_type != expected:
        raise EvaluationError(
            f"Unsupported result_type: {result_type}. "
            f"Task '{task}' expects '{expected}'."
        )

    if task in {"detection", "obb_detection"}:
        labels = result.get("labels")
        if not isinstance(labels, list):
            raise EvaluationError("Prediction JSON missing labels array in result")
        label_ids: list[int] = []
        for label in labels:
            try:
                label_ids.append(int(label))
            except (TypeError, ValueError) as exc:
                raise EvaluationError(f"Invalid class label value in prediction: {label!r}") from exc
        invalid_ids = sorted({label for label in label_ids if label not in class_map})
        if invalid_ids:
            raise EvaluationError(
                "Class ID mismatch: prediction labels not found in GT classes: "
                + ", ".join(str(v) for v in invalid_ids)
            )


def _normalize_prediction_set_entry(
    prediction_set: dict[str, Any],
    entry: dict[str, Any],
    entry_index: int,
) -> dict[str, Any]:
    common_inference = prediction_set.get("inference")
    if not isinstance(common_inference, dict):
        raise EvaluationError("Prediction set JSON missing inference object")

    prediction_id = entry.get("prediction_id")
    image_path = entry.get("image_path")
    latency_ms = entry.get("latency_ms")
    result = entry.get("result")

    if not isinstance(prediction_id, str):
        raise EvaluationError(f"Prediction entry #{entry_index} missing prediction_id")
    if not isinstance(image_path, str):
        raise EvaluationError(f"Prediction entry #{entry_index} missing image_path")
    if not isinstance(latency_ms, dict):
        raise EvaluationError(f"Prediction entry #{entry_index} missing latency_ms object")
    if not isinstance(result, dict):
        raise EvaluationError(f"Prediction entry #{entry_index} missing result object")

    inference = dict(common_inference)
    inference.pop("source", None)
    inference["image_path"] = image_path

    normalized: dict[str, Any] = {
        "schema_version": PREDICTION_ENTRY_SCHEMA_VERSION,
        "prediction_id": prediction_id,
        "inference": inference,
        "latency_ms": latency_ms,
        "result_type": prediction_set.get("result_type"),
        "result": result,
    }

    sample_id = entry.get("sample_id")
    if isinstance(sample_id, str) and sample_id:
        normalized["sample_id"] = sample_id

    return normalized


def prediction_set_entries(prediction_set: dict[str, Any]) -> list[dict[str, Any]]:
    entries = prediction_set.get("predictions")
    if not isinstance(entries, list) or not entries:
        raise EvaluationError("Prediction set JSON missing predictions array")

    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise EvaluationError(f"Prediction entry #{index} must be an object")
        normalized.append(_normalize_prediction_set_entry(prediction_set, entry, index))
    return normalized


def validate_prediction_set_contract(
    prediction: dict[str, Any],
    task: str,
    class_map: dict[int, str],
) -> None:
    if prediction.get("schema_version") != PREDICTION_SET_SCHEMA_VERSION:
        raise EvaluationError(
            f"Unsupported schema_version: {prediction.get('schema_version')}. "
            f"Expected '{PREDICTION_SET_SCHEMA_VERSION}'."
        )
    if not isinstance(prediction.get("inference"), dict):
        raise EvaluationError("Prediction set JSON missing inference object")
    if not isinstance(prediction["inference"].get("model_name"), str):
        raise EvaluationError("Prediction set JSON missing model_name")
    if not isinstance(prediction.get("result_type"), str):
        raise EvaluationError("Prediction set JSON missing result_type")

    expected = expected_result_type(task)
    if prediction.get("result_type") != expected:
        raise EvaluationError(
            f"Unsupported result_type: {prediction.get('result_type')}. "
            f"Task '{task}' expects '{expected}'."
        )

    entries = prediction_set_entries(prediction)
    prediction_count = prediction.get("prediction_count")
    if not isinstance(prediction_count, int):
        raise EvaluationError("Prediction set JSON missing prediction_count")
    if prediction_count != len(entries):
        raise EvaluationError(
            f"Prediction set JSON prediction_count={prediction_count} but contains {len(entries)} predictions"
        )

    for index, entry in enumerate(entries, start=1):
        try:
            validate_prediction_contract(entry, task, class_map)
        except EvaluationError as exc:
            raise EvaluationError(f"Invalid prediction entry #{index}: {exc}") from exc


def _parse_bbox_xyxy(raw: Any) -> list[float]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise EvaluationError("Invalid bbox format. Expected [x1, y1, x2, y2]")
    return [float(v) for v in raw]


def _parse_polygon(raw: Any) -> list[list[float]]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise EvaluationError("Invalid polygon format. Expected 4 corner points")
    polygon: list[list[float]] = []
    for pair in raw:
        if not isinstance(pair, list) or len(pair) != 2:
            raise EvaluationError("Invalid polygon format. Expected 4 corner points")
        polygon.append([float(pair[0]), float(pair[1])])
    return polygon


def _parse_keypoints_from_gt_object(obj: dict[str, Any]) -> list[list[float]]:
    keypoints = obj.get("keypoints")
    if not isinstance(keypoints, list) or not keypoints:
        raise EvaluationError("Invalid GT keypoints format")

    pairs: list[tuple[int, float, float]] = []
    for item in keypoints:
        if not isinstance(item, dict):
            raise EvaluationError("Invalid GT keypoints format")
        kid = item.get("id")
        if not isinstance(kid, int):
            raise EvaluationError("Invalid GT keypoints format")
        try:
            x = float(item.get("x"))
            y = float(item.get("y"))
        except (TypeError, ValueError) as exc:
            raise EvaluationError("Invalid GT keypoints format") from exc
        pairs.append((kid, x, y))

    pairs.sort(key=lambda v: v[0])
    return [[x, y] for _, x, y in pairs]


def parse_gt_objects_for_task(
    sample: dict[str, Any],
    task: str,
    class_map: dict[int, str],
) -> list[DetectionObject] | list[OBBObject] | list[KeypointObject]:
    raw_objects = sample.get("objects")
    if not isinstance(raw_objects, list) or not raw_objects:
        raise EvaluationError(f"Empty GT object list for sample '{sample.get('sample_id', '<unknown>')}'")

    if task == "detection":
        out: list[DetectionObject] = []
        for obj in raw_objects:
            class_id = int(obj.get("class_id"))
            class_name = class_map.get(class_id, str(obj.get("class_name", "")))
            bbox = _parse_bbox_xyxy(obj.get("bbox_xyxy_abs"))
            out.append(DetectionObject(class_id=class_id, class_name=class_name, bbox_xyxy_abs=bbox))
        return out

    if task == "obb_detection":
        out_obb: list[OBBObject] = []
        for obj in raw_objects:
            class_id = int(obj.get("class_id"))
            class_name = class_map.get(class_id, str(obj.get("class_name", "")))
            polygon = _parse_polygon(obj.get("obb_corners_abs"))
            out_obb.append(OBBObject(class_id=class_id, class_name=class_name, polygon_abs=polygon))
        return out_obb

    if task == "keypoint_2d":
        out_kpt: list[KeypointObject] = []
        for obj in raw_objects:
            class_id = int(obj.get("class_id", 0))
            class_name = class_map.get(class_id, str(obj.get("class_name", "")))
            keypoints = _parse_keypoints_from_gt_object(obj)
            out_kpt.append(
                KeypointObject(
                    class_id=class_id,
                    class_name=class_name,
                    keypoints_abs=keypoints,
                )
            )
        return out_kpt

    raise EvaluationError(f"Unsupported task: {task}")


def _to_float_2(raw: Any, description: str) -> list[float]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise EvaluationError(f"Invalid {description} format")
    return [float(raw[0]), float(raw[1])]


def parse_prediction_objects_for_task(
    prediction: dict[str, Any],
    task: str,
    class_map: dict[int, str],
    conf_thres: float,
) -> list[DetectionObject] | list[OBBObject] | list[KeypointObject]:
    result = prediction.get("result")
    if not isinstance(result, dict):
        raise EvaluationError("Prediction JSON missing result object")

    if task == "detection":
        boxes = result.get("boxes_xyxy")
        scores = result.get("scores")
        labels = result.get("labels")
        if not isinstance(boxes, list) or not isinstance(scores, list) or not isinstance(labels, list):
            raise EvaluationError("Detection result must contain boxes_xyxy/scores/labels")
        if not (len(boxes) == len(scores) == len(labels)):
            raise EvaluationError("Detection result arrays must have the same length")

        out: list[DetectionObject] = []
        for box, score, label in zip(boxes, scores, labels):
            score_f = float(score)
            if score_f < conf_thres:
                continue
            class_id = int(label)
            bbox = _parse_bbox_xyxy(box)
            out.append(
                DetectionObject(
                    class_id=class_id,
                    class_name=class_map[class_id],
                    bbox_xyxy_abs=bbox,
                    score=score_f,
                )
            )
        if not out:
            raise EvaluationError("Empty prediction after confidence filtering")
        return out

    if task == "obb_detection":
        centers = result.get("centers_xy")
        sizes = result.get("sizes_wh")
        angles = result.get("angles_deg")
        scores = result.get("scores")
        labels = result.get("labels")

        if not all(isinstance(v, list) for v in (centers, sizes, angles, scores, labels)):
            raise EvaluationError("OBB result must contain centers_xy/sizes_wh/angles_deg/scores/labels")
        if not (len(centers) == len(sizes) == len(angles) == len(scores) == len(labels)):
            raise EvaluationError("OBB result arrays must have the same length")

        out_obb: list[OBBObject] = []
        for center, size, angle, score, label in zip(centers, sizes, angles, scores, labels):
            score_f = float(score)
            if score_f < conf_thres:
                continue
            center_xy = _to_float_2(center, "OBB center")
            size_wh = _to_float_2(size, "OBB size")
            polygon = rotated_box_to_polygon(center_xy, size_wh, float(angle))
            class_id = int(label)
            out_obb.append(
                OBBObject(
                    class_id=class_id,
                    class_name=class_map[class_id],
                    polygon_abs=polygon,
                    score=score_f,
                )
            )
        if not out_obb:
            raise EvaluationError("Empty prediction after confidence filtering")
        return out_obb

    if task == "keypoint_2d":
        keypoints_xy = result.get("keypoints_xy")
        scores = result.get("scores")

        if not isinstance(keypoints_xy, list):
            raise EvaluationError("Keypoint result must contain keypoints_xy")
        if not keypoints_xy:
            raise EvaluationError("Empty prediction")

        score_nested: list[list[float]] | None = None
        score_flat: list[float] | None = None
        if scores is not None:
            if isinstance(scores, list) and scores and isinstance(scores[0], list):
                score_nested = [[float(v) for v in row] for row in scores]  # type: ignore[arg-type]
            elif isinstance(scores, list):
                score_flat = [float(v) for v in scores]
            else:
                raise EvaluationError("Invalid keypoint score format")

        out_kpt: list[KeypointObject] = []
        for i, keypoints in enumerate(keypoints_xy):
            if not isinstance(keypoints, list):
                raise EvaluationError("Invalid keypoints_xy format")
            kpt_pairs: list[list[float]] = []
            for pair in keypoints:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise EvaluationError("Invalid keypoints_xy format")
                kpt_pairs.append([float(pair[0]), float(pair[1])])

            inst_scores: list[float] | None = None
            if score_nested is not None and i < len(score_nested):
                inst_scores = score_nested[i]
            elif score_flat is not None:
                if len(keypoints_xy) == 1:
                    inst_scores = score_flat
                elif i < len(score_flat):
                    inst_scores = [score_flat[i]]

            out_kpt.append(
                KeypointObject(
                    class_id=0,
                    class_name=class_map.get(0, "hand"),
                    keypoints_abs=kpt_pairs,
                    scores=inst_scores,
                )
            )

        if not out_kpt:
            raise EvaluationError("Empty prediction")
        return out_kpt

    raise EvaluationError(f"Unsupported task: {task}")


def sample_image_size(sample: dict[str, Any]) -> tuple[int, int]:
    image = sample.get("image")
    if not isinstance(image, dict):
        raise EvaluationError("GT sample missing image metadata")
    width = image.get("width")
    height = image.get("height")
    if not isinstance(width, int) or not isinstance(height, int):
        raise EvaluationError("GT sample image width/height must be integers")
    return width, height


def prediction_file_name(prediction_path: Path) -> str:
    return prediction_path.name
