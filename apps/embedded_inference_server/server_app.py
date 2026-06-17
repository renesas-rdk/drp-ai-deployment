from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import shutil
import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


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


@dataclass
class SessionState:
    session_id: str | None = None
    runner: Any | None = None
    model_name: str | None = None
    model_path: str | None = None
    model_key: str | None = None
    task: str | None = None
    result_type: str | None = None
    label_map: dict[int, str] = field(default_factory=dict)
    predictions: list[dict[str, Any]] = field(default_factory=list)
    expected_count: int | None = None
    finished: bool = False
    work_dir: Path | None = None

    def reset(self) -> None:
        work_dir = self.work_dir
        self.session_id = None
        self.runner = None
        self.model_name = None
        self.model_path = None
        self.model_key = None
        self.task = None
        self.result_type = None
        self.label_map = {}
        self.predictions = []
        self.expected_count = None
        self.finished = False
        self.work_dir = None
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)

    def prediction_set(self) -> dict[str, Any]:
        if not self.session_id or not self.model_name or not self.model_path or not self.task or not self.result_type:
            raise RuntimeError("No active session")
        return {
            "schema_version": "drpai_embedded_prediction",
            "prediction_id": self.session_id,
            "inference": {
                "model_name": self.model_name,
                "model_key": self.model_key,
                "model_path": self.model_path,
                "task": self.task,
                "label_map": {str(key): value for key, value in sorted(self.label_map.items())},
            },
            "result_type": self.result_type,
            "predictions": self.predictions,
            "prediction_count": len(self.predictions),
        }


class EmbeddedInferenceRosNode:
    def __init__(
        self,
        *,
        request_topic: str,
        response_topic: str,
        models_config: str | None,
        ros_static_peer: str | None = None,
    ) -> None:
        configure_default_ros_environment(ros_static_peer)
        import rclpy
        from std_msgs.msg import String

        self._rclpy = rclpy
        self._string_type = String
        self.node = rclpy.create_node("drpai_embedded_inference")
        self.state = SessionState()
        self.models_config = models_config
        self._cached_runner: Any | None = None
        self._cached_runner_key: tuple[Any, ...] | None = None
        qos_depth = 10
        self.publisher = self.node.create_publisher(String, response_topic, qos_depth)
        self.subscription = self.node.create_subscription(String, request_topic, self._handle_request, qos_depth)
        self._request_topic = self.subscription.topic_name
        self._response_topic = self.publisher.topic_name

        self.node.get_logger().info(f"Embedded inference ROS2 node listening on {self._request_topic}")
        self.node.get_logger().info(f"Embedded inference ROS2 node publishing on {self._response_topic}")

    def _graph_summary(self) -> str:
        return (
            f"request_publishers={self.node.count_publishers(self._request_topic)}, "
            f"response_subscribers={self.publisher.get_subscription_count()}"
        )

    @staticmethod
    def _safe_file_stem(value: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)
        return safe or "image"

    @staticmethod
    def _runner_key(
        *,
        model_name: str,
        model_path: str,
        model_key: str | None,
        models_config: str | None,
        label_map: dict[Any, Any] | None,
    ) -> tuple[Any, ...]:
        labels = tuple(sorted((str(key), str(value)) for key, value in (label_map or {}).items()))
        return (model_name, model_path, model_key, models_config, labels)

    def _close_cached_runner(self) -> None:
        runner = self._cached_runner
        self._cached_runner = None
        self._cached_runner_key = None
        if runner is None:
            return

        close = getattr(runner, "close", None)
        try:
            if callable(close):
                close()
        finally:
            gc.collect()

    def _get_or_create_runner(
        self,
        *,
        model_name: str,
        model_path: str,
        model_key: str | None,
        models_config: str | None,
        label_map: dict[Any, Any] | None,
    ) -> Any:
        from apps.embedded_inference_server.inference_runner import InferenceRunner

        resolved_models_config = models_config or self.models_config
        key = self._runner_key(
            model_name=model_name,
            model_path=model_path,
            model_key=model_key,
            models_config=resolved_models_config,
            label_map=label_map,
        )
        if self._cached_runner is not None and self._cached_runner_key == key:
            self.node.get_logger().info(f"Reusing loaded runner for model {model_name}")
            return self._cached_runner

        self._close_cached_runner()
        self.node.get_logger().info(f"Loading runner for model {model_name}")
        runner = InferenceRunner(
            model_name=model_name,
            model_path=model_path,
            model_key=model_key,
            models_config=resolved_models_config,
            label_map=label_map,
        )
        self._cached_runner = runner
        self._cached_runner_key = key
        return runner

    def close(self) -> None:
        self.state.reset()
        self._close_cached_runner()

    def _response(self, request_id: str | None, ok: bool, payload: dict[str, Any] | None = None, *, error: str | None = None, detail: str | None = None) -> None:
        msg = self._string_type()
        body: dict[str, Any] = {
            "request_id": request_id,
            "ok": ok,
            "payload": payload or {},
        }
        if error:
            body["error"] = error
        if detail:
            body["detail"] = detail
        msg.data = json.dumps(body, separators=(",", ":"))
        self.publisher.publish(msg)
        self.node.get_logger().info(f"Sent response request_id={request_id} ok={ok}; {self._graph_summary()}")

    def _handle_request(self, msg: Any) -> None:
        request_id: str | None = None
        try:
            request = json.loads(msg.data)
            if not isinstance(request, dict):
                raise ValueError("Request body must be a JSON object")
            request_id_value = request.get("request_id")
            if not isinstance(request_id_value, str) or not request_id_value:
                raise ValueError("request_id is required")
            request_id = request_id_value
            command = request.get("command")
            payload = request.get("payload", {})
            if not isinstance(command, str) or not command:
                raise ValueError("command is required")
            if not isinstance(payload, dict):
                raise ValueError("payload must be an object")

            self.node.get_logger().info(f"Received command={command} request_id={request_id}; {self._graph_summary()}")
            response_payload = self._dispatch(command, payload)
            self._response(request_id, True, response_payload)
        except json.JSONDecodeError as exc:
            self.node.get_logger().error(f"Malformed JSON request; {self._graph_summary()}")
            self._response(request_id, False, error="Malformed JSON request", detail=str(exc))
        except Exception as exc:
            self.node.get_logger().error(f"Request failure: {exc}; {self._graph_summary()}")
            self._response(request_id, False, error=str(exc), detail=traceback.format_exc())

    def _dispatch(self, command: str, payload: dict[str, Any]) -> dict[str, Any]:
        if command == "health":
            return self._handle_health()
        if command == "reset":
            self.state.reset()
            return {"ok": True}
        if command == "session_start":
            return self._handle_session_start(payload)
        if command == "infer":
            return self._handle_infer(payload)
        if command == "session_finish":
            return self._handle_session_finish()
        if command == "session_result":
            return self._handle_session_result()
        raise ValueError(f"Unknown command: {command}")

    def _handle_health(self) -> dict[str, Any]:
        state = self.state
        return {
            "active_session": state.session_id,
            "model": state.model_name,
            "task": state.task,
            "prediction_count": len(state.predictions),
            "finished": state.finished,
        }

    def _handle_session_start(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = payload.get("session_id")
        model_name = payload.get("model")
        model_path = payload.get("model_path")
        model_key = payload.get("model_key")
        models_config = payload.get("models_config")
        expected_task = payload.get("task")
        expected_count = payload.get("expected_count")
        label_map = payload.get("label_map")

        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id is required")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("model is required")
        if not isinstance(model_path, str) or not model_path:
            raise ValueError("model_path is required")
        if model_key is not None and not isinstance(model_key, str):
            raise ValueError("model_key must be a string or null")
        if models_config is not None and not isinstance(models_config, str):
            raise ValueError("models_config must be a string or null")
        if expected_count is not None and not isinstance(expected_count, int):
            raise ValueError("expected_count must be an integer")

        from apps.embedded_inference_server.inference_runner import result_type_for_task, task_for_model

        task = str(expected_task) if expected_task else task_for_model(model_name)
        result_type = result_type_for_task(task)
        state = self.state
        state.reset()
        runner = self._get_or_create_runner(
            model_name=model_name,
            model_path=model_path,
            model_key=model_key,
            models_config=models_config,
            label_map=label_map if isinstance(label_map, dict) else None,
        )

        work_dir = Path(tempfile.mkdtemp(prefix=f"drpai_eval_{session_id}_"))
        state.session_id = session_id
        state.runner = runner
        state.model_name = model_name
        state.model_path = model_path
        state.model_key = model_key
        state.task = task
        state.result_type = result_type
        state.label_map = dict(runner.label_map)
        state.expected_count = expected_count
        state.work_dir = work_dir
        self.node.get_logger().info(f"Started session {session_id} for model {model_name}")
        return {"session_id": session_id, "task": task, "result_type": result_type}

    def _handle_infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self.state
        if state.runner is None or state.work_dir is None:
            raise RuntimeError("No active session")

        image_id = payload.get("image_id")
        image_path = payload.get("image_path")
        image_base64 = payload.get("image_base64")
        save_vis = bool(payload.get("save_visualization", False))

        if not isinstance(image_id, str) or not image_id:
            raise ValueError("image_id is required")
        if not isinstance(image_path, str) or not image_path:
            raise ValueError("image_path is required")
        if not isinstance(image_base64, str) or not image_base64:
            raise ValueError("image_base64 is required")
        if any(entry.get("prediction_id") == image_id for entry in state.predictions):
            raise ValueError(f"Duplicate image_id: {image_id}")

        image_bytes = base64.b64decode(image_base64.encode("ascii"), validate=True)
        suffix = Path(image_path).suffix or ".jpg"
        safe_image_id = self._safe_file_stem(image_id)
        local_image_path = state.work_dir / "inputs" / f"{safe_image_id}{suffix}"
        local_image_path.parent.mkdir(parents=True, exist_ok=True)
        local_image_path.write_bytes(image_bytes)

        from apps.embedded_inference_server.inference_runner import result_to_payload

        timed = state.runner.run(local_image_path)
        result_payload = result_to_payload(timed.result)
        entry = {
            "prediction_id": image_id,
            "image_path": image_path,
            "latency_ms": timed.latency_ms,
            "result": result_payload,
        }
        state.predictions.append(entry)

        response: dict[str, Any] = {"image_id": image_id, "prediction": entry}
        if save_vis:
            from apps.embedded_inference_server.inference_runner import save_visualization

            vis_path = state.work_dir / "visualizations" / f"{safe_image_id}.jpg"
            save_visualization(
                image_rgb=timed.image_rgb,
                model_name=state.model_name or "",
                result=timed.result,
                output_path=vis_path,
                label_map=state.label_map,
            )
            response["visualization_base64"] = base64.b64encode(vis_path.read_bytes()).decode("ascii")

        return response

    def _handle_session_finish(self) -> dict[str, Any]:
        state = self.state
        if state.runner is None:
            raise RuntimeError("No active session")
        if state.expected_count is not None and state.expected_count != len(state.predictions):
            raise RuntimeError(f"Expected {state.expected_count} predictions but received {len(state.predictions)}")
        state.finished = True
        return {"prediction_count": len(state.predictions)}

    def _handle_session_result(self) -> dict[str, Any]:
        if self.state.runner is None:
            raise RuntimeError("No active session")
        return self.state.prediction_set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DRP-AI embedded inference ROS2 node")
    parser.add_argument("--request-topic", default=DEFAULT_REQUEST_TOPIC, help="ROS2 std_msgs/String request topic")
    parser.add_argument("--response-topic", default=DEFAULT_RESPONSE_TOPIC, help="ROS2 std_msgs/String response topic")
    parser.add_argument("--ros-static-peer", help="Host PC IP address for ROS_STATIC_PEERS")
    parser.add_argument(
        "--models-config",
        help="Optional model config path. Defaults to apps/embedded_inference_server/models_config.yaml",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_default_ros_environment(args.ros_static_peer)
    try:
        import rclpy
    except ImportError:
        print("[ERROR] ROS2 Python package rclpy is not available. Source your ROS2 environment first.", file=sys.stderr)
        return 2

    rclpy.init(args=None)
    ros_node = EmbeddedInferenceRosNode(
        request_topic=args.request_topic,
        response_topic=args.response_topic,
        models_config=args.models_config,
        ros_static_peer=args.ros_static_peer,
    )
    try:
        rclpy.spin(ros_node.node)
    except KeyboardInterrupt:
        print("\nStopping embedded inference ROS2 node", flush=True)
    finally:
        try:
            ros_node.close()
        finally:
            ros_node.node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
