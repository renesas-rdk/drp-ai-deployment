# Dataset Preparation Scripts

This folder contains helper scripts for preparing evaluation datasets.

## Unified Ground Truth Converter

`prepare_ground_truth_dataset.py` converts common annotation formats into the repository's `datasets_ground_truth/<dataset_name>/` layout:

```text
<dataset_name>/
├── dataset_meta.json
├── ground_truth.json
└── images/
```

## CLI Reference

Required arguments:

- `--format {yolo,voc,coco}`: input annotation format.
- `--task {detection,obb,keypoint}`: output task type.
- `--dataset-name NAME`: output folder name under the output root.
- `--images PATH`: input image directory.
- `--annotations PATH`: input label directory or annotation file.

Optional arguments:

- `--classes PATH`: class names from Ultralytics/Roboflow `data.yaml` or one class name per line.
- `--output-dir PATH`: output root directory. Defaults to `datasets_ground_truth/`.
- `--random-images N`: randomly select `N` annotated images.
- `--model-name NAME`: `target_model.model_name` in dataset meta JSON (hrnetv2, mediapipe, etc,.)
- `--model-artifact NAME`: `target_model.model_artifact` in dataset meta JSON (yolov8_rps, mp_handlandmark_fhd_crop, etc,.)
- `--overwrite`: replace an existing output dataset folder.

Output is always written to:

```text
<output-dir>/<dataset-name>/
```

The script fails if that folder already exists unless `--overwrite` is passed.

## Supported Inputs

| Format         | Detection         | OBB                             | Keypoint       |
| -------------- | ----------------- | ------------------------------- | -------------- |
| YOLO           | `class cx cy w h` | `class x1 y1 x2 y2 x3 y3 x4 y4` | YOLO pose rows |
| Pascal VOC XML | `bndbox`          | Not supported                   | Not supported  |
| COCO JSON      | `bbox`            | Not supported                   | `keypoints`    |

YOLO box and keypoint inputs are read as normalized coordinates. YOLO OBB corner values are scaled when they are normalized and left unchanged when they are already absolute.

## Class Files

For YOLO, pass `--classes data.yaml` when available. The converter reads style `names` entries, for example:

```yaml
names: ["Paper", "Rock", "Scissors"]
```

Text files are also supported:

```text
Paper
Rock
Scissors
```

COCO can derive class names from `categories`. Pascal VOC can derive class names from XML object names. Passing `--classes` fixes class ID order explicitly.

## Random Sampling

`--random-images` samples from annotated images only. Empty YOLO label files and images with no usable annotations are excluded because the current evaluator expects each ground-truth sample to contain at least one object.

Selection is random each run. Output samples are sorted by `sample_id` after selection so the generated JSON is easy to inspect.

## Generic Examples

YOLO detection:

```bash
python3 scripts/prepare_ground_truth_dataset.py \
  --format yolo \
  --task detection \
  --dataset-name yolov8_rps \
  --images /path/to/images \
  --annotations /path/to/labels \
  --classes /path/to/data.yaml
```

YOLO OBB:

```bash
python3 scripts/prepare_ground_truth_dataset.py \
  --format yolo \
  --task obb \
  --dataset-name yolov8_obb \
  --images /path/to/images \
  --annotations /path/to/labels \
  --classes /path/to/data.yaml
```

YOLO keypoint:

```bash
python3 scripts/prepare_ground_truth_dataset.py \
  --format yolo \
  --task keypoint \
  --dataset-name hand_keypoints \
  --images /path/to/images \
  --annotations /path/to/labels \
  --classes /path/to/data.yaml
```

Pascal VOC detection:

```bash
python3 scripts/prepare_ground_truth_dataset.py \
  --format voc \
  --task detection \
  --dataset-name pascal_voc \
  --images /path/to/images \
  --annotations /path/to/labels
```

COCO keypoint:

```bash
python3 scripts/prepare_ground_truth_dataset.py \
  --format coco \
  --task keypoint \
  --dataset-name coco_hand_keypoints \
  --images /path/to/images \
  --annotations /path/to/_annotations.coco.json
```
