"""Model/task lookup shared by the board runner (apps.board_runner.inference_runner)
and the host-side job builder (cli.job). Kept free of any drpai/mera import so the
host side can use it without needing the board's vendor runtime installed."""

from __future__ import annotations

TASK_TO_RESULT_TYPE = {
    "detection": "Detections",
    "obb_detection": "OBBDetections",
    "keypoint_2d": "Keypoints",
}

MODEL_TO_TASK = {
    "hrnetv2": "keypoint_2d",
    "mediapipe": "keypoint_2d",
    "yolov8_detect": "detection",
    "yolov8_obb": "obb_detection",
    "yolox": "detection",
}


def result_type_for_task(task: str) -> str:
    try:
        return TASK_TO_RESULT_TYPE[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported task: {task}") from exc


def task_for_model(model_name: str) -> str:
    try:
        return MODEL_TO_TASK[model_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported model: {model_name}") from exc
