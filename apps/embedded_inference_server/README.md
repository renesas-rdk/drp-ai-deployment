# Embedded Inference Server

This app runs on the embedded board and exposes single-image DRP-AI inference over ROS2 for Host PC evaluation.

The node handles one active evaluation session at a time. The Host PC publishes JSON commands to a `std_msgs/msg/String` request topic, the board app appends each prediction, and the response topic returns one `drpai_embedded_prediction` payload when the session result is requested.

## Prerequisite

Target [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/index.html) running on Ubuntu 24.04 LTS and the RZ/V2H RDK.

## Environment setup (RZV2H-RDK board)

On Ubuntu/Debian, based on PEP 668, the system Python environment is protected from direct `pip` installations to avoid breaking OS packages. It is recommended to use a virtual environment for installing Python packages.

If you already have Python 3.12 and `pyenv` installed, activate the environment:

```bash
source ~/.bashrc
pyenv local 3.12.3
python -m venv .venv
source .venv/bin/activate
```

For a first-time setup, follow these steps:

1. Install build dependencies:

```bash
sudo apt update
sudo apt install -y build-essential curl git \
  libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
  libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
  libffi-dev liblzma-dev ca-certificates
```

2. Install `pyenv`:

```bash
curl https://pyenv.run | bash
```

Add the following to `~/.bashrc`:

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
```

Reload the shell:

```bash
source ~/.bashrc
```

3. Install Python 3.12:

```bash
pyenv install 3.12.3
```

4. Use Python 3.12 for a project:

```bash
pyenv local 3.12.3
```

5. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python --version
python3 -m pip install ../*.whl
pip install opencv-python==4.10.0.84
```

This keeps Python 3.12 isolated from the system OS package.

## Start

Source ROS2, then run from repository root on the embedded board:

```bash
source /opt/ros/jazzy/setup.bash

python3 apps/embedded_inference_server/server_app.py \
  --ros-static-peer <host_pc_ip>
```

When `--model-key` is used by the Host PC evaluator, the server defaults to
`apps/embedded_inference_server/models_config.yaml`.

Optional custom model config:

```bash
python3 apps/embedded_inference_server/server_app.py \
  --models-config /home/ubuntu/custom_models_config.yaml
```

Optional topic remapping-style configuration:

```bash
python3 apps/embedded_inference_server/server_app.py \
  --request-topic /drpai_embedded_inference/request \
  --response-topic /drpai_embedded_inference/response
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
- `session_finish`: finalize count checks and worker profiling before process teardown.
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

## Profiling Payload

The inference process records resource usage while the evaluator runs. `session_finish` retrieves the final profile before terminating the isolated model process, and `session_result` returns it as the top-level `profiling` object in `embedded_prediction_set.json`.

The profile uses `schema_version: drpai_model_profiling_v1` and contains:

- Pipeline CPU usage for the inference process and the whole board system.
- Inference process RSS and board system used memory for each prediction ID.
- Inference process and board system memory before model loading, after model loading, and at the session peak.
- Measurement-scope metadata, board logical CPU count, and the board-system memory sampling interval.

Inference process CPU is a single-core-equivalent percentage and can exceed 100%. Board system CPU is normalized across all cores. Inference process peak RSS is Linux `VmHWM`; board system peak memory is sampled from `/proc/meminfo` every 10 ms. These Linux metrics do not include DRP-AI reserved/device memory.

See [profiling/README.md](../../profiling/README.md) for the Host PC reporting workflow and metric formulas.
