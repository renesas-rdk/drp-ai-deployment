# Evaluation Tool

This folder contains the Host PC evaluation tool for validating DRP-AI prediction JSON files against ground truth datasets.

The evaluator is designed for offline development:

- Input ground trust: `datasets_ground_truth/<dataset_name>/`
- Output reports: `reports/<run_name>/`

## 1. Folder structure

```bash
evaluation/
├── __init__.py
├── README.md
├── python_evaluation_tool.py          <--- Evaluation tool
├── evaluation_core/
│   ├── __init__.py
│   ├── io.py
│   ├── matching.py
│   ├── parsers.py
│   ├── report.py
│   └── schemas.py
└── metrics/
    ├── __init__.py
    ├── metrics_detection.py           <--- IoU-based detection metrics
    ├── metrics_keypoint.py            <--- EPE / NME / PCK metrics
    └── metrics_obb.py                 <--- polygon IoU OBB metrics
```

## 2. Evaluation CLI

The script:

- `evaluation/python_evaluation_tool.py`

### Common arguments

- `--dataset` (required): path to one dataset folder containing `dataset_meta.json`, `ground_truth.json`, and `images/`
- `--prediction` (required): path to one multi-image prediction set JSON file
- `--out` (required): output report directory
- `--conf-thres` (optional, default `0.25`): confidence threshold for prediction filtering
- `--iou-thres` (optional, default `0.50`): IoU threshold used by detection and OBB matching
- `--pck-thres` (optional, default `0.05`): normalized threshold for keypoint PCK
- `--strict` (optional): strict matching mode; fail if prediction cannot be matched to GT sample by `sample_id` or image basename
- `--export-json` (optional): export `summary.json` (disabled by default)
- `--export-csv` (optional): export `per_sample.csv` (disabled by default)

The evaluator also prints result tables directly in the terminal for quick visibility during execution.

Prediction set files use `schema_version: drpai_embedded_prediction_set_v1` and a top-level `predictions` array. The evaluator evaluates each image entry independently, then aggregates the per-image results so matching never crosses image boundaries.

## 3. Run the evaluation:

From repository root:

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset <dataset_dir> \
  --prediction <prediction_json> \
  --out <output_dir>
```

### 3.1 YOLOv8 Detection (RPS)

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolov8_rps \
  --prediction stubs/yolov8_detect_rps_game.prediction.json \
  --out reports/yolov8_rps_eval
```

### 3.2 YOLOX Detection (Hand BBox)

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolox_hand_bbox \
  --prediction stubs/yolox_hand_2.prediction.json \
  --out reports/yolox_hand_2_eval
```

### 3.3 YOLOv8 OBB

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolov8_obb_soft_objects \
  --prediction stubs/yolov8_obb_test.prediction.json \
  --out reports/yolov8_obb_eval
```

### 3.4 HRNetV2 Keypoints

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/hrnetv2_hand_keypoints \
  --prediction stubs/hrnetv2_hand_2.prediction.json \
  --out reports/hrnetv2_hand_2_eval
```

### 3.5 MediaPipe Keypoints

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/mediapipe_hand_keypoints \
  --prediction stubs/mediapipe_hand_2.prediction.json \
  --out reports/mediapipe_hand_2_eval
```

### 3.6 Strict mode example

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/yolox_hand_bbox \
  --prediction stubs/yolox_hand_2.prediction.json \
  --out reports/yolox_hand_2_eval_strict \
  --strict
```

## 5. Output folder structure

Each run always writes:

```bash
reports/<run_name>/
└── summary.md         # Markdown summary report
```

If enabled with export flags, it also writes:

```bash
reports/<run_name>/
├── summary.json       # JSON summary report (with --export-json)
└── per_sample.csv     # CSV report (with --export-csv)
```

`summary.json` includes:

- dataset and model info
- selected task
- thresholds
- overall metrics
- per-class metrics (detection / OBB)
- per-keypoint metrics (keypoint task)
- warnings

## 6. Evaluation Results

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
