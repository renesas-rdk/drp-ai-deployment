# DRP-AI Deployment — Data Contracts

**Version:** 1.0
**Date:** 2026-08-03
**Status:** Draft

This document defines every file format exchanged between components: ground-truth
datasets authored on the Host PC, the job manifest sent to the board, the prediction set
returned by the board, and the metric definitions applied to it.

---

## Table of Contents

- [DRP-AI Deployment — Data Contracts](#drp-ai-deployment--data-contracts)
  - [Table of Contents](#table-of-contents)
  - [1. Contract Overview](#1-contract-overview)
  - [2. Ground-Truth Dataset](#2-ground-truth-dataset)
    - [2.1 Folder Structure](#21-folder-structure)
    - [2.2 `dataset_meta.json`](#22-dataset_metajson)
    - [2.3 `ground_truth.json`](#23-ground_truthjson)
    - [2.4 Object Formats by Task](#24-object-formats-by-task)
    - [2.5 Available Datasets](#25-available-datasets)
    - [2.6 Authoring Rules](#26-authoring-rules)
  - [3. Job Manifest](#3-job-manifest)
  - [4. Prediction Set](#4-prediction-set)
    - [4.1 Top Level](#41-top-level)
    - [4.2 Prediction Entry](#42-prediction-entry)
    - [4.3 Result Payload by Type](#43-result-payload-by-type)
    - [4.4 Profiling Object](#44-profiling-object)
    - [4.5 Validation Rules](#45-validation-rules)
  - [5. Metric Definitions](#5-metric-definitions)
    - [5.1 Sample Matching](#51-sample-matching)
    - [5.2 Detection and OBB](#52-detection-and-obb)
    - [5.3 Keypoints](#53-keypoints)
    - [5.4 Threshold Applicability](#54-threshold-applicability)
    - [5.5 Quality Labels](#55-quality-labels)
  - [6. Preparing a Dataset](#6-preparing-a-dataset)
  - [Related Documents](#related-documents)

---

## 1. Contract Overview

| Contract | Schema version | Direction | Authored by |
| --- | --- | --- | --- |
| `settings.json` | `drpai_run_config_v1` | Host, input | Human. See [`USAGE.md`](USAGE.md). |
| `dataset_meta.json` / `ground_truth.json` | `drpai_ground_truth_v1` | Host, input | Human or `scripts/prepare_ground_truth_dataset.py` |
| `job.json` | `drpai_job_v1` | Host → board | `cli/job.py` |
| `embedded_prediction_set.json` | `drpai_embedded_prediction` | Board → host | `apps/board_runner/run_job.py` |
| `profiling` object within the prediction set | `drpai_model_profiling_v1` | Board → host | `apps/board_runner/resource_profiler.py` |

All coordinates in every contract are **absolute pixels in original image space**, origin
at the top-left. No contract carries normalized coordinates.

---

## 2. Ground-Truth Dataset

### 2.1 Folder Structure

```text
datasets_ground_truth/<dataset_name>/
├── dataset_meta.json
├── ground_truth.json
└── images/
```

### 2.2 `dataset_meta.json`

Quick-reference metadata. `ground_truth.json` is the source of truth for evaluation; where
the two disagree on `task`, the evaluator uses `ground_truth.json` and emits a warning.

| Field | Type | Description |
| --- | --- | --- |
| `dataset_name` | string | Folder name. |
| `schema_version` | string | `drpai_ground_truth_v1`. |
| `target_model.model_name` | string | Registered model name: `hrnetv2`, `mediapipe`, `yolov8_detect`, `yolov8_obb`, `yolox`. Checked against the run's `model` during preflight. |
| `target_model.model_artifact` | string | Expected compiled deployment folder name. |
| `task` | string | `keypoint_2d`, `detection`, or `obb_detection`. |
| `coordinate_format` | string | `absolute_pixel`. |
| `image_count` | int | Number of images. |
| `object_count` | int | Total annotated objects. |
| `class_names` | list[string] | Class names in class-ID order. |
| `notes` | list | Free-form. |

### 2.3 `ground_truth.json`

| Field | Type | Description |
| --- | --- | --- |
| `dataset_name`, `schema_version`, `target_model`, `task`, `coordinate_format` | | As above. |
| `classes` | list | `{ "class_id": int, "class_name": string }`. Builds the class map used for metrics and for validating prediction labels. |
| `samples` | list | One entry per image. |

Each `samples` entry:

| Field | Type | Description |
| --- | --- | --- |
| `sample_id` | string | Primary key for matching. **Must equal the image filename stem** — see §5.1. |
| `image.path` | string | Path relative to the dataset folder, e.g. `images/IMG_00000002.jpg`. |
| `image.width`, `image.height` | int | Pixel dimensions. Used as the NME normalization fallback. |
| `objects` | list | Annotations, format per task (§2.4). At least one required. |

### 2.4 Object Formats by Task

All three share `object_id` (int), `class_id` (int) and `class_name` (string), and none
carries a confidence score — only predictions have scores.

**`keypoint_2d`** — HRNetV2, MediaPipe

| Field | Type | Description |
| --- | --- | --- |
| `keypoints` | list[21] | Each `{ "id": int, "name": string, "x": float, "y": float }`. |

Keypoint order, IDs 0–20:

```text
wrist,
thumb_cmc,  thumb_mcp,  thumb_ip,   thumb_tip,
index_mcp,  index_pip,  index_dip,  index_tip,
middle_mcp, middle_pip, middle_dip, middle_tip,
ring_mcp,   ring_pip,   ring_dip,   ring_tip,
pinky_mcp,  pinky_pip,  pinky_dip,  pinky_tip
```

**`detection`** — YOLOX, YOLOv8 Detect

| Field | Type | Description |
| --- | --- | --- |
| `bbox_xyxy_abs` | `[x1, y1, x2, y2]` float | Primary form used by the evaluator. |
| `bbox_xywh_abs` | `[x, y, w, h]` float | Equivalent form: `x = x1`, `y = y1`, `w = x2 − x1`, `h = y2 − y1`. |

**`obb_detection`** — YOLOv8 OBB

| Field | Type | Description |
| --- | --- | --- |
| `obb_corners_abs` | `[[x0,y0], [x1,y1], [x2,y2], [x3,y3]]` float | Four corners in cyclic polygon order. Matching uses polygon IoU. |

### 2.5 Available Datasets

| Dataset | `model_name` | `model_artifact` | Task | Images | Objects | Image size | Classes |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `hrnetv2_hand_keypoints` | `hrnetv2` | `hrnetv2_hands_fhd_crop` | `keypoint_2d` | 5 | 5 | 224×224 | `0: hand` |
| `mediapipe_hand_keypoints` | `mediapipe` | `mp_handlandmark_fhd_crop` | `keypoint_2d` | 5 | 5 | 224×224 | `0: hand` |
| `yolox_hand_bbox` | `yolox` | `yolox_hand_fhd_crop` | `detection` | 5 | 5 | 224×224 | `0: hand` |
| `yolov8_rps` | `yolov8_detect` | `yolov8_rps` | `detection` | 5 | 7 | 640×640 | `0: Paper`, `1: Rock`, `2: Scissors` |
| `yolov8_obb_soft_objects` | `yolov8_obb` | `yolov8n_obb_soft_objects` | `obb_detection` | 5 | 10 | 640×640 | `0: egg`, `1: coke` |

At five images per dataset, per-sample variation dominates the aggregate figures. Treat
percentile columns and small metric differences between runs as indicative rather than
conclusive until the datasets grow.

### 2.6 Authoring Rules

1. **`sample_id` must equal the image filename stem.** Prediction matching depends on it
   (§5.1).
2. Every sample must contain at least one object; the metrics have no empty-sample path.
3. Coordinates are absolute pixels within image bounds, origin top-left.
4. Ground truth carries no confidence scores. Only prediction confidence drives filtering.
5. `dataset_meta` counts should agree with the `ground_truth` totals.
6. Each dataset is evaluated independently, using its own class map and task.

---

## 3. Job Manifest

`job.json` — schema `drpai_job_v1`. Written by `cli/job.py` into the remote work directory
and read by `apps/board_runner/run_job.py`. Machine-generated; not hand-edited.

```jsonc
{
  "schema_version": "drpai_job_v1",
  "job_id": "mediapipe_eval",
  "mode": "evaluation",
  "model": "mediapipe",
  "model_key": null,
  "model_path": "/home/ubuntu/drpai_ws/mp_handlandmark_fhd_crop",
  "models_config": "/home/ubuntu/drpai_ws/drp-ai-deployment/models_config.yaml",
  "task": "keypoint_2d",
  "label_map": { "0": "hand" },
  "visualize": true,
  "debug": false,
  "images": [
    {
      "id": "IMG_00000002",
      "path": "inputs/IMG_00000002.jpg",
      "source_path": "datasets_ground_truth/mediapipe_hand_keypoints/images/IMG_00000002.jpg"
    }
  ]
}
```

| Field | Type | Description |
| --- | --- | --- |
| `job_id` | string | Run name. Becomes `prediction_id` at the top level of the prediction set. |
| `mode` | string | `detection` or `evaluation`. Affects only whether the host scores the output. |
| `model` | string | Registered model name. |
| `model_key` | string \| null | Key in `models_config.yaml` supplying the label map and tuning overrides. |
| `model_path` | string | Board-side path to the compiled MERA deployment folder. |
| `models_config` | string | Board-side path to the model tuning YAML. |
| `task` | string | Derived from the model, or taken from the dataset. |
| `label_map` | object | Class ID (as string) → class name. In evaluation mode this comes from `ground_truth.classes`. |
| `visualize` | bool | Render overlays after the measurement window closes. |
| `debug` | bool | Enable tensor debug logging. |
| `images[].id` | string | Prediction ID. In evaluation mode this is the `sample_id`. |
| `images[].path` | string | Path to the staged image, relative to the job directory. |
| `images[].source_path` | string | Host-side path, echoed verbatim into the prediction entry's `image_path`. |

`source_path` is load-bearing. Host-side matching resolves a prediction to a ground-truth
sample using the basename stem of `image_path`, so the board must copy this value through
unchanged rather than reporting where the image sat on its own filesystem.

---

## 4. Prediction Set

`embedded_prediction_set.json` — schema `drpai_embedded_prediction`. The join point
between the board and the host: written by the board, consumed by both the evaluation and
the profiling tools.

### 4.1 Top Level

| Field | Type | Description |
| --- | --- | --- |
| `schema_version` | string | `drpai_embedded_prediction`. |
| `prediction_id` | string | Job ID for the whole set. |
| `inference.model_name` | string | Registered model name. |
| `inference.model_key` | string \| null | Model key used, if any. |
| `inference.model_path` | string | Board-side deployment folder. |
| `inference.task` | string | `detection`, `obb_detection`, or `keypoint_2d`. |
| `inference.label_map` | object | Class ID (string) → class name. |
| `result_type` | string | `Detections`, `OBBDetections`, or `Keypoints`. Determined by task. |
| `predictions` | list | One entry per image (§4.2). |
| `prediction_count` | int | Must equal `len(predictions)`. |
| `profiling` | object | Resource measurements (§4.4). |

Task-to-result-type mapping:

| Task | Result type | Models |
| --- | --- | --- |
| `detection` | `Detections` | `yolox`, `yolov8_detect` |
| `obb_detection` | `OBBDetections` | `yolov8_obb` |
| `keypoint_2d` | `Keypoints` | `hrnetv2`, `mediapipe` |

### 4.2 Prediction Entry

```jsonc
{
  "prediction_id": "IMG_00000002",
  "image_path": "datasets_ground_truth/mediapipe_hand_keypoints/images/IMG_00000002.jpg",
  "latency_ms": {
    "preprocess": 3.412,
    "inference": 18.905,
    "postprocess": 1.238,
    "total": 23.555
  },
  "result": { }
}
```

| Field | Type | Description |
| --- | --- | --- |
| `prediction_id` | string | Unique within the set. Matched against `sample_id`. |
| `image_path` | string | The `source_path` from the job manifest, verbatim. |
| `latency_ms` | object | `preprocess`, `inference`, `postprocess`, `total`, all non-negative floats in milliseconds. Excludes image load, model load and rendering. |
| `result` | object | Payload per `result_type` (§4.3). |

### 4.3 Result Payload by Type

**`Detections`**

```jsonc
{
  "boxes_xyxy": [[x1, y1, x2, y2]],
  "scores":     [0.91],
  "labels":     [0]
}
```

**`OBBDetections`**

```jsonc
{
  "centers_xy": [[cx, cy]],
  "sizes_wh":   [[w, h]],
  "angles_deg": [37.5],
  "scores":     [0.88],
  "labels":     [0]
}
```

**`Keypoints`**

```jsonc
{
  "keypoints_xy": [[[x, y], "... 21 points"]],
  "scores":       [[0.94, "... 21 values"]]
}
```

All arrays within a payload must be the same length. `Keypoints.scores` may be `null`, a
flat list, or a nested per-instance list. Coordinates are absolute pixels in original image
space — postprocessing maps them back from model input space before serialisation.

### 4.4 Profiling Object

Schema `drpai_model_profiling_v1`, produced by `ResourceProfiler` on the board.

```jsonc
{
  "profiling": {
    "schema_version": "drpai_model_profiling_v1",
    "measurement": {
      "cpu_window": "preprocess_inference_postprocess",
      "memory_window": "worker_session_including_model_load",
      "worker_cpu_normalization": "single_core_equivalent",
      "board_cpu_normalization": "all_cores",
      "board_cpu_count": 8,
      "board_memory_sample_interval_ms": 10.0
    },
    "session_memory_mib": {
      "worker_baseline_rss": 0.0,
      "worker_after_model_load_rss": 0.0,
      "worker_peak_rss": 0.0,
      "board_baseline_used": 0.0,
      "board_after_model_load_used": 0.0,
      "board_peak_used": 0.0
    },
    "samples": [
      {
        "prediction_id": "IMG_00000002",
        "worker_cpu_percent": 0.0,
        "board_cpu_percent": 0.0,
        "worker_rss_mib": 0.0,
        "board_memory_used_mib": 0.0
      }
    ]
  }
}
```

| Field | Meaning | Source |
| --- | --- | --- |
| `worker_cpu_percent` | CPU consumed by the inference process during the per-image window. Single-core-equivalent, so it may exceed 100%. | `getrusage(RUSAGE_SELF)` delta ÷ wall time |
| `board_cpu_percent` | Whole-board busy fraction during the same window, normalized 0–100 across all cores. | `/proc/stat` aggregate delta |
| `worker_rss_mib` | Inference process resident memory at the end of the sample. | `/proc/self/status` `VmRSS` |
| `board_memory_used_mib` | Board memory in use at the end of the sample. | `MemTotal − MemAvailable` |
| `worker_peak_rss` | Peak resident memory over the session, model load included. | `VmHWM` |
| `board_peak_used` | Peak board memory over the session. | 10 ms sampler maximum |

The `measurement` block is validated field-by-field, so a report always states the
conditions under which its numbers were produced.

Human-facing reports use **Inference process** for `worker_*` and **Board system** for
`board_*`. The JSON keeps the original field names.

**What the numbers exclude.** Linux RSS does not account for DRP-AI reserved or device
memory; that needs separate vendor telemetry. Board CPU and memory include unrelated
processes running at the same time. `/proc` sampling adds small overhead, so this is
measurement instrumentation rather than a zero-cost production mode.

### 4.5 Validation Rules

Enforced by `evaluation/evaluation_core/parsers.py` and `profiling/profiling_core.py`;
violations are errors, not warnings.

1. `schema_version` matches exactly, both for the prediction set and the profiling object.
2. `prediction_count` equals the length of `predictions`.
3. `prediction_id` values are unique and non-empty.
4. Every entry has `prediction_id`, `image_path`, `latency_ms` and `result`.
5. All four `latency_ms` fields are present, finite and non-negative.
6. Every prediction has exactly one profiling sample, and the two ID sets match exactly.
7. `board_cpu_percent` is within 0–100.
8. `worker_peak_rss ≥ worker_baseline_rss` and `board_peak_used ≥ board_baseline_used`.
9. `board_memory_sample_interval_ms > 0` and `board_cpu_count` is a positive integer.

---

## 5. Metric Definitions

### 5.1 Sample Matching

Every prediction is resolved to one ground-truth sample before metrics run. The resolver
tries, in order:

1. An explicit `sample_id` on the prediction entry.
2. **The basename stem of `image_path`**, matched against `sample_id`, then against the
   stem of `image.path` in ground truth.

Path 2 is the one normally taken, which is why `sample_id` must equal the image filename
stem. If both fail:

| `strict` | Behaviour |
| --- | --- |
| `true` | Raise. The run fails with a message naming the unmatched prediction. |
| `false` | Select the sample whose object count and class distribution are closest, and record a warning in `evaluation_summary.md`. |

Non-strict mode always produces numbers, but a mismatch means they were computed against
the wrong image. `strict: true` converts that into a visible failure.

### 5.2 Detection and OBB

Class-aware greedy matching. OBB uses polygon IoU over the four corners; detection uses
axis-aligned box IoU.

| Metric | Definition | Direction |
| --- | --- | --- |
| `tp` | Predictions matched to a ground-truth object of the same class at IoU ≥ `iou_thres`. | higher |
| `fp` | Predictions with no such match. | lower |
| `fn` | Ground-truth objects left unmatched. | lower |
| `precision` | `tp / (tp + fp)` | higher |
| `recall` | `tp / (tp + fn)` | higher |
| `f1` | Harmonic mean of precision and recall. | higher |
| `mean_iou` / `mean_obb_iou` | Mean IoU over matched pairs, TP-weighted when aggregated. | higher |
| `ap_50`, `ap_50_95` | Per-class average precision at IoU 0.50, and averaged over 0.50:0.05:0.95. | higher |
| `map_50`, `map_50_95` | Mean of the per-class AP values across classes with at least one ground-truth object. | higher |

**`iou_thres` does not affect mAP.** `map_50` is computed at a fixed IoU of 0.50 and
`map_50_95` sweeps its own IoU ladder. Changing `iou_thres` moves precision, recall, F1 and
mean IoU only.

Metrics are computed per image and then aggregated, so matching never crosses image
boundaries.

### 5.3 Keypoints

Instances are paired by nearest mean keypoint distance.

| Metric | Definition | Direction |
| --- | --- | --- |
| `mean_epe_px` | Mean Euclidean distance between predicted and ground-truth keypoints, in pixels. | lower |
| `mean_nme` | EPE normalized by object size, making it scale-independent. | lower |
| `pck` | Fraction of keypoints whose normalized error is strictly below `pck_thres`. | higher |
| `norm_mode` | Which normalizer was used: `gt_bbox_diagonal`, `image_diagonal`, or `mixed`. | — |
| `per_keypoint_error_px` | Mean pixel error per keypoint index, exposing which landmarks are weak. | lower |

The normalizer is the diagonal of the ground-truth keypoint extent. When that collapses to
zero it falls back to the image diagonal and records a warning; `norm_mode` reports which
applied, so two runs are only directly comparable when it matches.

`pck_thres` is therefore a fraction of hand size, not a pixel count — at 224×224 with a
hand spanning roughly 150 px diagonally, `0.05` is about 7.5 px.

### 5.4 Threshold Applicability

| Setting | `yolox`, `yolov8_detect` | `yolov8_obb` | `hrnetv2`, `mediapipe` |
| --- | --- | --- | --- |
| `conf_thres` | applies | applies | **no effect** |
| `iou_thres` | applies (not to mAP) | applies (not to mAP) | **no effect** |
| `pck_thres` | **no effect** | **no effect** | applies |
| `strict` | applies | applies | applies |
| `export_json`, `export_csv`, `visualize` | applies | applies | applies |
| `warmup_samples`, `profiling` | applies | applies | applies |

`conf_thres` filters prediction objects before metrics; it stacks with the model-side
`score_threshold` in `models_config.yaml`, and whichever is higher wins. Keeping the two
aligned avoids a threshold change that appears to do nothing.

### 5.5 Quality Labels

| Task | Good | Otherwise |
| --- | --- | --- |
| Detection / OBB | F1 ≥ 0.90 **and** mean IoU ≥ 0.80 | Bad |
| Keypoint | PCK ≥ 0.80 **and** mean NME ≤ 0.05 | Bad |

---

## 6. Preparing a Dataset

`scripts/prepare_ground_truth_dataset.py` converts YOLO, Pascal VOC and COCO exports into
the layout in §2.1.

```bash
python3 scripts/prepare_ground_truth_dataset.py \
  --format yolo \
  --task detection \
  --dataset-name yolov8_rps \
  --images /path/to/images \
  --annotations /path/to/labels \
  --classes /path/to/data.yaml
```

**Required**

| Argument | Description |
| --- | --- |
| `--format {yolo,voc,coco}` | Input annotation format. |
| `--task {detection,obb,keypoint}` | Output task type. |
| `--dataset-name NAME` | Output folder name under the output root. |
| `--images PATH` | Input image directory. |
| `--annotations PATH` | Input label directory or annotation file. |

**Optional**

| Argument | Description |
| --- | --- |
| `--classes PATH` | Class names from an Ultralytics/Roboflow `data.yaml` or one name per line. Fixes class ID order explicitly. |
| `--output-dir PATH` | Output root. Defaults to `datasets_ground_truth/`. |
| `--random-images N` | Randomly select N annotated images. |
| `--model-name NAME` | `target_model.model_name` in the dataset meta. |
| `--model-artifact NAME` | `target_model.model_artifact` in the dataset meta. |
| `--overwrite` | Replace an existing output folder. Without it, an existing folder is an error. |

**Supported inputs**

| Format | Detection | OBB | Keypoint |
| --- | --- | --- | --- |
| YOLO | `class cx cy w h` | `class x1 y1 x2 y2 x3 y3 x4 y4` | YOLO pose rows |
| Pascal VOC XML | `bndbox` | not supported | not supported |
| COCO JSON | `bbox` | not supported | `keypoints` |

YOLO box and keypoint inputs are read as normalized coordinates and scaled to absolute
pixels. YOLO OBB corners are scaled when normalized and left as-is when already absolute.
COCO derives class names from `categories`; Pascal VOC derives them from XML object names.

`--random-images` samples from annotated images only — empty label files and images with no
usable annotations are excluded, because every ground-truth sample must contain at least
one object. Selection is random per run; output samples are sorted by `sample_id` so the
generated JSON is easy to inspect.

---

## Related Documents

| Document | Contents |
| --- | --- |
| [`../README.md`](../README.md) | Project overview, environment setup, quick start. |
| [`USAGE.md`](USAGE.md) | `settings.json` reference, CLI reference, worked examples, output layout. |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Host/board split, components, measurement windows, exit codes. |
