# Ground Truth Datasets (Host PC Evaluator Guide)

This folder contains model-specific ground truth datasets for evaluator development.
It intentionally focuses on `dataset_meta.json`, `ground_truth.json`, and `images/`.

## Scope

- Dataset root: `datasets_ground_truth/`
- Included model datasets:

1. `hrnetv2_hand_keypoints`
2. `mediapipe_hand_keypoints`
3. `yolox_hand_bbox`
4. `yolov8_rps`
5. `yolov8_obb_soft_objects`

- Shared schema version: `drpai_ground_truth_v1`
- Coordinate space: `absolute_pixel` for all datasets

## Common Folder Structure

```text
<dataset_name>/
├── dataset_meta.json
├── ground_truth.json
└── images/
```

## Common JSON Structure

### `dataset_meta.json`

- `dataset_name`: string
- `schema_version`: string
- `target_model`: object with:
  - `model_name`
  - `model_artifact`
- `task`: one of `keypoint_2d`, `detection`, `obb_detection`
- `coordinate_format`: `absolute_pixel`
- `image_count`: int
- `object_count`: int
- `class_names`: list of class names
- `notes`: list

### `ground_truth.json`

- Top-level:
  - `dataset_name`, `schema_version`, `target_model`, `task`, `coordinate_format`, `classes`, `samples`
- `classes` item:
  - `class_id`: int
  - `class_name`: string
- `samples` item:
  - `sample_id`: string
  - `image`: `{ "path": "...", "width": int, "height": int }`
  - `objects`: list of annotations
  - Optional: `split` (exists in `yolov8_rps`)

## Dataset Summary

| Dataset Folder             | target_model.model_name | target_model.model_artifact | Task            | Images | Objects | Image Size | Objects/Image | Classes                              |
| -------------------------- | ----------------------- | --------------------------- | --------------- | -----: | ------: | ---------- | ------------- | ------------------------------------ |
| `hrnetv2_hand_keypoints`   | `hrnetv2`               | `hrnetv2_hands_fhd_crop`    | `keypoint_2d`   |      5 |       5 | 224x224    | 1             | `0: hand`                            |
| `mediapipe_hand_keypoints` | `mediapipe`             | `mp_handlandmark_fhd_crop`  | `keypoint_2d`   |      5 |       5 | 224x224    | 1             | `0: hand`                            |
| `yolox_hand_bbox`          | `yolox`                 | `yolox_hand_fhd_crop`       | `detection`     |      5 |       5 | 224x224    | 1             | `0: hand`                            |
| `yolov8_rps`               | `yolov8_detect`         | `yolov8_rps`                | `detection`     |      5 |       7 | 640x640    | 1 to 2        | `0: Paper`, `1: Rock`, `2: Scissors` |
| `yolov8_obb_soft_objects`  | `yolov8_obb`            | `yolov8n_obb_soft_objects`  | `obb_detection` |      5 |      10 | 640x640    | 2             | `0: egg`, `1: coke`                  |

## Object Annotation Formats by Task

### 1) `keypoint_2d` (HRNetV2, MediaPipe)

Each object:

- `object_id`: int
- `class_id`: int
- `class_name`: string
- `keypoints`: list of 21 keypoints, each:
  - `id`: int
  - `name`: string
  - `x`: float
  - `y`: float

Keypoint order (id 0..20):
`wrist, thumb_cmc, thumb_mcp, thumb_ip, thumb_tip, index_mcp, index_pip, index_dip, index_tip, middle_mcp, middle_pip, middle_dip, middle_tip, ring_mcp, ring_pip, ring_dip, ring_tip, pinky_mcp, pinky_pip, pinky_dip, pinky_tip`

### 2) `detection` (YOLOX, YOLOv8 Detect RPS)

Each object:

- `object_id`: int
- `class_id`: int
- `class_name`: string
- `bbox_xyxy_abs`: `[x1, y1, x2, y2]` (float)
- `bbox_xywh_abs`: `[x, y, w, h]` (float), where:
  - `x = x1`
  - `y = y1`
  - `w = x2 - x1`
  - `h = y2 - y1`

### 3) `obb_detection` (YOLOv8 OBB)

Each object:

- `object_id`: int
- `class_id`: int
- `class_name`: string
- `obb_corners_abs`: list of 4 corner points:
  - `[[x0, y0], [x1, y1], [x2, y2], [x3, y3]]`

Notes:

- Corners are already in cyclic polygon order.
- Use polygon-based matching/IoU for OBB evaluation.

## Evaluator Implementation Notes

1. Evaluate each dataset independently using its own class map and task type.
2. Use `sample_id` as the primary key for GT sample matching.
3. If prediction payload only contains image path, derive fallback key as image basename without extension and match to `sample_id`.
4. Treat all coordinates as absolute pixels in image coordinates (origin at top-left).
5. GT has no confidence score fields; only prediction confidence should drive matching/filtering.
6. `yolov8_rps` includes `split` per sample (currently all `train`), which you can use for future split-based evaluation.
7. All current GT coordinates are within image bounds and `dataset_meta` counts match `ground_truth` totals.

## Practical Parsing Checklist

1. Load `ground_truth.json`.
2. Read `task` and dispatch parser:
   - `keypoint_2d` -> parse `objects[].keypoints`
   - `detection` -> parse `objects[].bbox_xyxy_abs` (or `bbox_xywh_abs`)
   - `obb_detection` -> parse `objects[].obb_corners_abs`
3. Build class lookup from top-level `classes`.
4. Build sample index by `sample_id`.
5. Validate prediction labels against dataset class IDs before metric computation.

## File Notes

- Prefer `ground_truth.json` as source of truth for evaluation.
- `dataset_meta.json` is useful for quick checks and config.
- In `yolov8_obb_soft_objects/`, `ground_truth.json..bak` is a backup artifact and should not be used by evaluator logic.
