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
- `--prediction` (required): path to one prediction JSON file (offline stub input for current development phase)
- `--out` (required): output report directory
- `--conf-thres` (optional, default `0.25`): confidence threshold for prediction filtering
- `--iou-thres` (optional, default `0.50`): IoU threshold used by detection and OBB matching
- `--pck-thres` (optional, default `0.05`): normalized threshold for keypoint PCK
- `--strict` (optional): strict matching mode; fail if prediction cannot be matched to GT sample by `sample_id` or image basename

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

Each run writes:

```bash
reports/<run_name>/
├── summary.json       # JSON summary report
├── per_sample.csv     # CSV report
└── summary.md         # Markdown summary report
```

`summary.json` includes:

- dataset and model info
- selected task
- thresholds
- overall metrics
- per-class metrics (detection / OBB)
- per-keypoint metrics (keypoint task)
- warnings
