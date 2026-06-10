from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.evaluation_core.io import ensure_output_dir, save_json
from evaluation.evaluation_core.schemas import EvaluationError


DEFAULT_REQUEST_TOPIC = "/drpai_embedded_inference/request"
DEFAULT_RESPONSE_TOPIC = "/drpai_embedded_inference/response"
DEFAULT_ROS_DOMAIN_ID = "0"
DEFAULT_ROS_AUTOMATIC_DISCOVERY_RANGE = "SUBNET"
STATIC_PEER_DISCOVERY_RANGE = "LOCALHOST"


def configure_default_ros_environment(ros_static_peer: str | None = None) -> None:
    os.environ["ROS_DOMAIN_ID"] = DEFAULT_ROS_DOMAIN_ID
    if ros_static_peer:
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = STATIC_PEER_DISCOVERY_RANGE
        os.environ["ROS_STATIC_PEERS"] = ros_static_peer
    else:
        os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", DEFAULT_ROS_AUTOMATIC_DISCOVERY_RANGE)
    os.environ.pop("ROS_LOCALHOST_ONLY", None)


@dataclass(frozen=True)
class EvaluationImage:
    sample_id: str
    image_path: Path
    payload_image_path: str


def class_label_map(ground_truth: dict[str, Any]) -> dict[str, str]:
    classes = ground_truth.get("classes")
    if not isinstance(classes, list):
        raise EvaluationError("ground_truth.json missing classes array")
    label_map: dict[str, str] = {}
    for cls in classes:
        if not isinstance(cls, dict):
            raise EvaluationError("Invalid class entry in ground_truth.json")
        class_id = cls.get("class_id")
        class_name = cls.get("class_name")
        if not isinstance(class_id, int) or not isinstance(class_name, str):
            raise EvaluationError("Invalid class entry in ground_truth.json")
        label_map[str(class_id)] = class_name
    return label_map


def dataset_images(dataset_dir: Path, ground_truth: dict[str, Any]) -> list[EvaluationImage]:
    samples = ground_truth.get("samples")
    if not isinstance(samples, list) or not samples:
        raise EvaluationError("ground_truth.json contains no samples")

    images: list[EvaluationImage] = []
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise EvaluationError(f"Invalid sample #{index} in ground_truth.json")
        sample_id = sample.get("sample_id")
        image = sample.get("image")
        if not isinstance(sample_id, str) or not sample_id:
            raise EvaluationError(f"Sample #{index} missing sample_id")
        if not isinstance(image, dict):
            raise EvaluationError(f"Sample '{sample_id}' missing image metadata")
        image_rel = image.get("path")
        if not isinstance(image_rel, str) or not image_rel:
            raise EvaluationError(f"Sample '{sample_id}' missing image.path")

        image_path = dataset_dir / image_rel
        if not image_path.exists():
            raise EvaluationError(f"Image file not found for sample '{sample_id}': {image_path}")
        images.append(
            EvaluationImage(
                sample_id=sample_id,
                image_path=image_path,
                payload_image_path=str(dataset_dir / image_rel),
            )
        )
    return images


class EmbeddedInferenceRosClient:
    def __init__(
        self,
        *,
        request_topic: str = DEFAULT_REQUEST_TOPIC,
        response_topic: str = DEFAULT_RESPONSE_TOPIC,
        timeout: float,
        ros_static_peer: str | None = None,
    ) -> None:
        configure_default_ros_environment(ros_static_peer)
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from std_msgs.msg import String
        except ImportError as exc:
            raise EvaluationError(
                "ROS2 Python packages are required for embedded inference transport. "
                "Source your ROS2 environment before running the evaluator."
            ) from exc

        self._rclpy = rclpy
        self._string_type = String
        self._timeout = float(timeout)
        self._owned_context = not rclpy.ok()
        if self._owned_context:
            rclpy.init(args=None)

        self._node = rclpy.create_node(f"drpai_eval_client_{uuid.uuid4().hex[:8]}")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        qos_depth = 10
        self._publisher = self._node.create_publisher(String, request_topic, qos_depth)
        self._subscription = self._node.create_subscription(
            String,
            response_topic,
            self._handle_response,
            qos_depth,
        )
        self._responses: dict[str, dict[str, Any]] = {}
        self._condition = threading.Condition()
        self._request_topic = self._publisher.topic_name
        self._response_topic = self._subscription.topic_name

    def _graph_counts(self) -> dict[str, int]:
        return {
            "request_subscribers": self._publisher.get_subscription_count(),
            "response_publishers": self._node.count_publishers(self._response_topic),
        }

    def _wait_for_graph_ready(self, command: str) -> None:
        deadline = time.monotonic() + self._timeout
        counts = self._graph_counts()
        while (
            (counts["request_subscribers"] == 0 or counts["response_publishers"] == 0)
            and time.monotonic() < deadline
        ):
            self._executor.spin_once(timeout_sec=0.05)
            counts = self._graph_counts()

        if counts["request_subscribers"] == 0 or counts["response_publishers"] == 0:
            raise EvaluationError(
                f"ROS2 discovery did not find embedded board endpoints before sending '{command}'. "
                f"request_topic='{self._request_topic}' subscribers={counts['request_subscribers']}; "
                f"response_topic='{self._response_topic}' publishers={counts['response_publishers']}. "
                "Check ROS_DOMAIN_ID, ROS_LOCALHOST_ONLY, network reachability, DDS/firewall settings, "
                "and that the embedded server is running with matching topic names."
            )

    def close(self) -> None:
        self._executor.remove_node(self._node)
        self._node.destroy_node()
        if self._owned_context and self._rclpy.ok():
            self._rclpy.shutdown()

    def _handle_response(self, msg: Any) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        request_id = payload.get("request_id")
        if not isinstance(request_id, str):
            return
        with self._condition:
            self._responses[request_id] = payload
            self._condition.notify_all()

    def request(self, command: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self._wait_for_graph_ready(command)
        request_id = uuid.uuid4().hex
        message = self._string_type()
        message.data = json.dumps(
            {
                "request_id": request_id,
                "command": command,
                "payload": payload or {},
            },
            separators=(",", ":"),
        )
        self._publisher.publish(message)

        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            self._executor.spin_once(timeout_sec=0.05)
            with self._condition:
                response = self._responses.pop(request_id, None)
            if response is not None:
                if response.get("ok") is False:
                    detail = response.get("detail")
                    message_text = str(response.get("error", "<unknown>"))
                    if detail:
                        message_text = f"{message_text}: {detail}"
                    raise EvaluationError(f"Embedded board ROS2 error from {command}: {message_text}")
                response_payload = response.get("payload")
                if not isinstance(response_payload, dict):
                    raise EvaluationError(f"Malformed board ROS2 response from {command}: missing payload object")
                return response_payload

        raise EvaluationError(
            f"Timed out waiting for embedded board ROS2 response to '{command}' "
            f"on topic '{self._response_topic}'. ROS2 graph counts at timeout: {self._graph_counts()}"
        )

    def health(self) -> dict[str, Any]:
        return self.request("health")

    def reset(self) -> None:
        self.request("reset")

    def start_session(self, payload: dict[str, Any]) -> None:
        self.request("session_start", payload)

    def infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("infer", payload)

    def finish_session(self) -> None:
        self.request("session_finish")

    def result(self) -> dict[str, Any]:
        return self.request("session_result")

    @staticmethod
    def save_visualization_from_response(response: dict[str, Any], destination: Path) -> None:
        visualization_base64 = response.get("visualization_base64")
        if not isinstance(visualization_base64, str) or not visualization_base64:
            raise EvaluationError("Embedded board response did not include visualization_base64")
        ensure_output_dir(destination.parent)
        destination.write_bytes(base64.b64decode(visualization_base64.encode("ascii"), validate=True))


def collect_embedded_predictions(
    *,
    dataset_dir: Path,
    ground_truth: dict[str, Any],
    task: str,
    out_dir: Path,
    model: str,
    model_path: str,
    model_key: str | None,
    models_config: str | None,
    request_timeout: float,
    save_visualizations: bool,
    request_topic: str = DEFAULT_REQUEST_TOPIC,
    response_topic: str = DEFAULT_RESPONSE_TOPIC,
    ros_static_peer: str | None = None,
) -> Path:
    images = dataset_images(dataset_dir, ground_truth)
    client = EmbeddedInferenceRosClient(
        request_topic=request_topic,
        response_topic=response_topic,
        timeout=request_timeout,
        ros_static_peer=ros_static_peer,
    )

    try:
        client.health()

        session_id = f"{dataset_dir.name}_{model}_{int(time.time())}"
        client.reset()
        client.start_session(
            {
                "session_id": session_id,
                "model": model,
                "model_path": model_path,
                "model_key": model_key,
                "models_config": models_config,
                "task": task,
                "expected_count": len(images),
                "label_map": class_label_map(ground_truth),
            }
        )

        visualization_dir = out_dir / "visualizations"
        seen: set[str] = set()
        for item in images:
            image_bytes = item.image_path.read_bytes()
            response = client.infer(
                {
                    "image_id": item.sample_id,
                    "image_path": item.payload_image_path,
                    "image_base64": base64.b64encode(image_bytes).decode("ascii"),
                    "save_visualization": save_visualizations,
                }
            )
            if response.get("image_id") != item.sample_id:
                raise EvaluationError(
                    f"Mismatched image_id from board: expected '{item.sample_id}', got '{response.get('image_id')}'"
                )
            prediction = response.get("prediction")
            if not isinstance(prediction, dict):
                raise EvaluationError(f"Missing prediction object from board for image_id '{item.sample_id}'")
            if prediction.get("prediction_id") != item.sample_id:
                raise EvaluationError(
                    f"Mismatched prediction_id from board: expected '{item.sample_id}', got '{prediction.get('prediction_id')}'"
                )
            if prediction.get("image_path") != item.payload_image_path:
                raise EvaluationError(
                    f"Mismatched image_path from board for '{item.sample_id}': {prediction.get('image_path')}"
                )
            seen.add(item.sample_id)
            if save_visualizations:
                client.save_visualization_from_response(response, visualization_dir / f"{item.sample_id}.jpg")

        missing = sorted({item.sample_id for item in images} - seen)
        if missing:
            raise EvaluationError("Missing board predictions for image_id(s): " + ", ".join(missing))

        client.finish_session()
        prediction_set = client.result()
    finally:
        client.close()

    if prediction_set.get("prediction_count") != len(images):
        raise EvaluationError(
            f"Board returned prediction_count={prediction_set.get('prediction_count')} for {len(images)} input image(s)"
        )
    returned_ids = {
        entry.get("prediction_id")
        for entry in prediction_set.get("predictions", [])
        if isinstance(entry, dict)
    }
    expected_ids = {item.sample_id for item in images}
    if returned_ids != expected_ids:
        raise EvaluationError(
            "Board prediction IDs do not match input image IDs. "
            f"missing={sorted(expected_ids - returned_ids)}, unexpected={sorted(returned_ids - expected_ids)}"
        )

    ensure_output_dir(out_dir)
    prediction_path = out_dir / "embedded_prediction_set.json"
    save_json(prediction_path, prediction_set)
    return prediction_path
