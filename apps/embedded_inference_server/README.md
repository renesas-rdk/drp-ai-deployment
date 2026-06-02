# Embedded Inference Server

This app runs on the embedded board and exposes single-image DRP-AI inference over ROS2 for Host PC evaluation.

The node handles one active evaluation session at a time. The Host PC publishes JSON commands to a `std_msgs/msg/String` request topic, the board app appends each prediction, and the response topic returns one `drpai_embedded_prediction` payload when the session result is requested.

## Start

Source ROS2, then run from repository root on the embedded board:

```bash
source /opt/ros/jazzy/setup.bash
source ./install/setup.bash

python3 apps/embedded_inference_server/server_app.py
```

## Topics

- `/drpai_embedded_inference/request` (`std_msgs/msg/String`): Host PC JSON commands.
- `/drpai_embedded_inference/response` (`std_msgs/msg/String`): Board JSON responses.

## Request Envelope

Every request is a JSON object inside `std_msgs/msg/String.data`:

```json
{
  "request_id": "unique-host-request-id",
  "command": "session_start",
  "payload": {}
}
```

Every response includes the same `request_id`:

```json
{
  "request_id": "unique-host-request-id",
  "ok": true,
  "payload": {}
}
```

Commands:

- `health`: node status and active session summary.
- `reset`: clear active session state.
- `session_start`: load model and start a clean session.
- `infer`: run one image inference from base64 JSON image bytes.
- `session_finish`: finalize count checks.
- `session_result`: return the final prediction set.

## Session Start Payload

```json
{
  "session_id": "yolov8_rps_yolov8_detect_001",
  "model": "yolov8_detect",
  "model_path": "/home/ubuntu/models/yolov8_rps",
  "model_key": "yolov8_rps",
  "task": "detection",
  "expected_count": 5,
  "label_map": {
    "0": "Paper",
    "1": "Rock",
    "2": "Scissors"
  }
}
```

## Infer Payload

```json
{
  "image_id": "sample_001",
  "image_path": "datasets_ground_truth/yolov8_rps/images/sample_001.jpg",
  "image_base64": "<base64 image bytes>",
  "save_visualization": true
}
```

The board response includes the appended prediction entry. Visualization generation is optional, requires OpenCV support, and returns `visualization_base64` in the `infer` response when requested.
