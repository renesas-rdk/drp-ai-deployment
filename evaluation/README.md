# Evaluation Tool

The Evaluation Tool is the model-accuracy validation stage. It verifies whether a compiled model running on the embedded board produces correct results by comparing its predictions with Host-side ground truth and calculating task-specific metrics such as precision, recall, F1, IoU, mAP, EPE, NME, and PCK.

Use this tool first to confirm model correctness before assessing execution performance with the [Model Profiling Tool](../profiling/README.md).

The public evaluator flow is:

1. Load `datasets_ground_truth/<dataset_name>/`.
2. Send each image to an embedded inference ROS2 node.
3. Save the returned prediction set as `reports/<run_name>/embedded_prediction_set.json`.
4. Validate the prediction set contract.
5. Run the existing metric calculation and write reports.
6. After reviewing accuracy, optionally generate the performance report with the Host profiling tool.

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
- `--model-key` (optional): model key from `apps/embedded_inference_server/models_config.yaml`
- `--models-config` (optional): override model config path visible to the embedded server
- `--request-topic` (optional, default `/drpai_embedded_inference/request`): ROS2 `std_msgs/msg/String` command topic
- `--response-topic` (optional, default `/drpai_embedded_inference/response`): ROS2 `std_msgs/msg/String` response topic
- `--request-timeout` (optional, default `60.0`): ROS2 response timeout in seconds
- `--save-visualizations` (optional): save per-image visualizations returned by the board
- `--ros-static-peer` (optional): Embedded board IP address for `ROS_STATIC_PEERS`
- `--conf-thres`, `--iou-thres`, `--pck-thres`, `--strict`: metric controls
- `--export-json` (optional): export `evaluation_summary.json`
- `--export-csv` (optional): export `evaluation_per_sample.csv`

The evaluator always writes `evaluation_summary.md`. Use `--export-json` and `--export-csv` when machine-readable report files are needed.

## ROS2 Transport

(On RZ/V2H-RDK board) 

Start the embedded board node first, detail environment setup and run step, please go to embedded_inference_server [README](../apps/embedded_inference_server/README.md)

(On Ubuntu Host PC)

Source your ROS2 environment before running the evaluator:

```bash
source /opt/ros/jazzy/setup.bash

python3 evaluation/python_evaluation_tool.py \
  --dataset <dataset_dir> \
  --out <output_dir> \
  --model <model_name> \
  --ros-static-peer <board_ip> \
  --model-path <compiled_model_path_on_board>
```

Please refer to the following sample run commands for each model:

### YOLOv8 Detection

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolov8_rps \
  --out reports/yolov8_rps_eval \
  --model yolov8_detect \
  --model-path /home/ubuntu/models/yolov8_rps \
  --ros-static-peer <board-ip> \
  --model-key yolov8_rps
```

### YOLOX Detection

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolox_hand_bbox \
  --out reports/yolox_hand_eval \
  --model yolox \
  --model-path /home/ubuntu/models/yolox_hand_fhd_crop \
  --ros-static-peer <board-ip> \
  --model-key yolox_hand
```

### YOLOv8 OBB

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolov8_obb_soft_objects \
  --out reports/yolov8_obb_eval \
  --model yolov8_obb \
  --model-path /home/ubuntu/models/yolov8n_obb_soft_objects \
  --ros-static-peer <board-ip> \
  --model-key yolov8n_obb_soft_objects
```

### HRNetV2 Keypoints

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/hrnetv2_hand_keypoints \
  --out reports/hrnetv2_eval \
  --model hrnetv2 \
  --ros-static-peer <board-ip> \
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
├── evaluation_summary.md
├── evaluation_summary.json          # only with --export-json
├── evaluation_per_sample.csv        # only with --export-csv
└── visualizations/                  # only with --save-visualizations
```

The prediction set uses `schema_version: drpai_embedded_prediction` and a top-level `predictions` array. The evaluator evaluates each image entry independently, then aggregates per-image results so matching never crosses image boundaries.

Offline prediction-set stubs under `stubs/evaluation_test/` remain development fixtures for internal regression checks, but they are no longer public CLI inputs.

## Evaluation Results

Evaluation settings default:

- `conf_thres=0.25`
- `iou_thres=0.50`
- `pck_thres=0.05`
- `strict=false`

Quality label rules:

| Task            | Good Condition                   | Otherwise |
| --------------- | -------------------------------- | --------- |
| Detection / OBB | F1 >= 0.90 and Mean IoU >= 0.80  | Bad       |
| Keypoint        | PCK >= 0.80 and Mean NME <= 0.05 | Bad       |

### Metrics Quick Guide

Detection / OBB metrics:

- `TP` (True Positive): Correctly detected objects. Higher is better.
- `FP` (False Positive): Predicted objects that are wrong. Lower is better.
- `FN` (False Negative): Ground-truth objects the model missed. Lower is better.
- `Precision = TP / (TP + FP)`: How many predicted objects are correct. Higher is better.
- `Recall = TP / (TP + FN)`: How many real objects are found. Higher is better.
- `F1`: Balance of Precision and Recall. Higher is better.
- `Mean IoU` / `Mean OBB IoU`: Average overlap quality between prediction and ground truth. Higher is better.
- `mAP@0.50` (`map_50`): Mean AP across classes at IoU=0.50.
- `mAP@0.50:0.95` (`map_50_95`): Mean AP across classes averaged over IoU thresholds `0.50, 0.55, ..., 0.95`.
- `ap_50` / `ap_50_95` (per-class): Class-wise AP values at IoU=0.50 and IoU range `0.50:0.95`.
- `map_50` and `map_50_95` are aggregated across the prediction set, with each image evaluated independently before summary metrics are combined.

Keypoint metrics:

- `Mean EPE (px)`: Average keypoint distance error in pixels. Lower is better.
- `Mean NME`: EPE normalized by object size (scale-independent error). Lower is better.
- `Mean PCK`: Percentage of keypoints within an allowed error threshold. Higher is better.
- `EPE Range` / `PCK Range`: Shows best-to-worst variation across samples; large range means unstable performance.

## Model Profiling

Performance profiling is a separate Host PC workflow that uses the prediction set created by evaluation. See the [Model Profiling Tool guide](../profiling/README.md) for prerequisites, CLI usage, profiling metrics, and generated report files.
