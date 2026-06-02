# Evaluation Tool

This folder contains the Host PC evaluation tool for validating embedded-board DRP-AI predictions against ground truth datasets.

The public evaluator flow is:

1. Load `datasets_ground_truth/<dataset_name>/`.
2. Send each image to an embedded inference ROS2 node.
3. Save the returned prediction set as `reports/<run_name>/embedded_prediction_set.json`.
4. Validate the prediction set contract.
5. Run the existing metric calculation and write reports.

Ground-truth labels and annotations are never sent to the embedded board.

## Prerequisite

Target [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/index.html) running on Ubuntu 24.04 LTS and the RZ/V2H RDK.

## Folder structure

```text
evaluation/
├── communication/                    # Host PC ROS2 client
├── evaluation_core/                  # IO, parsing, matching, reports
├── metrics/                          # Detection, OBB, keypoint metrics
├── README.md
└── python_evaluation_tool.py
```

## CLI

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset <dataset_dir> \
  --out <output_dir> \
  --model <model_name> \
  --model-path <compiled_model_path_on_board>
```

Common arguments:

- `--dataset` (required): dataset folder containing `dataset_meta.json`, `ground_truth.json`, and `images/`
- `--out` (required): output report directory
- `--model` (required): `hrnetv2`, `mediapipe`, `yolov8_detect`, `yolov8_obb`, or `yolox`
- `--model-path` (required): compiled model deployment folder path on the embedded board
- `--model-key` (optional): model key from `apps/drpai_demo/models_config.yaml`
- `--models-config` (optional): model config path visible to the embedded server
- `--request-topic` (optional, default `/drpai_embedded_inference/request`): ROS2 `std_msgs/msg/String` command topic
- `--response-topic` (optional, default `/drpai_embedded_inference/response`): ROS2 `std_msgs/msg/String` response topic
- `--request-timeout` (optional, default `60.0`): ROS2 response timeout in seconds
- `--save-visualizations` (optional): save per-image visualizations returned by the board
- `--conf-thres`, `--iou-thres`, `--pck-thres`, `--strict`: metric controls
- `--export-json` (optional): export `summary.json`
- `--export-csv` (optional): export `per_sample.csv`

The evaluator always writes `summary.md`. Use `--export-json` and `--export-csv` when machine-readable report files are needed.

## ROS2 Transport

(On RZ/V2H-RDK board) 

Start the embedded board node first, detail environment setup and run step, please go to embedded_inference_server [README](apps/embedded_inference_server/README.md)

(On Ubuntu Host PC)

```bash
source /opt/ros/jazzy/setup.bash

python3 apps/embedded_inference_server/server_app.py
```

## Examples

### YOLOv8 Detection

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolov8_rps \
  --out reports/yolov8_rps_eval \
  --model yolov8_detect \
  --model-path /home/ubuntu/models/yolov8_rps \
  --model-key yolov8_rps
```

### YOLOX Detection

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolox_hand_bbox \
  --out reports/yolox_hand_eval \
  --model yolox \
  --model-path /home/ubuntu/models/yolox_hand_fhd_crop \
  --model-key yolox_hand
```

### YOLOv8 OBB

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolov8_obb_soft_objects \
  --out reports/yolov8_obb_eval \
  --model yolov8_obb \
  --model-path /home/ubuntu/models/yolov8n_obb_soft_objects \
  --model-key yolov8n_obb_soft_objects
```

### HRNetV2 Keypoints

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/hrnetv2_hand_keypoints \
  --out reports/hrnetv2_eval \
  --model hrnetv2 \
  --model-path /home/ubuntu/models/hrnetv2_hands_fhd_crop
```

### MediaPipe Keypoints

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/mediapipe_hand_keypoints \
  --out reports/mediapipe_eval \
  --model mediapipe \
  --model-path /home/ubuntu/models/mp_handlandmark_fhd_crop
```

## Output

```text
reports/<run_name>/
├── embedded_prediction_set.json
├── summary.md
├── summary.json                     # only with --export-json
├── per_sample.csv                   # only with --export-csv
└── visualizations/                  # only with --save-visualizations
```

The prediction set uses `schema_version: drpai_embedded_prediction` and a top-level `predictions` array. The evaluator evaluates each image entry independently, then aggregates per-image results so matching never crosses image boundaries.

Offline prediction-set stubs under `stubs/evaluation_test/` remain development fixtures for internal regression checks, but they are no longer public CLI inputs.

## Metrics

Detection / OBB metrics include TP, FP, FN, precision, recall, F1, mean IoU or mean OBB IoU, `map_50`, `map_50_95`, and per-class AP.

Keypoint metrics include mean EPE in pixels, mean NME, PCK, and per-keypoint pixel error.
