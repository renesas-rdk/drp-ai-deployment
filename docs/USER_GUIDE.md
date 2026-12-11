# DRP-AI Deployment User Guide

This guide is the complete reference for running `drpai.py` to evaluate and profile models
compiled for the DRP-AI accelerator. It describes the settings file, the command line, the
reports, the meaning of each metric, and the ground-truth datasets. To set up the board and
the host PC for the first time, see the [README](../README.md).

- [DRP-AI Deployment User Guide](#drp-ai-deployment-user-guide)
  - [Settings File](#settings-file)
    - [`board`](#board)
    - [`defaults`](#defaults)
    - [`runs`](#runs)
    - [Value Resolution](#value-resolution)
  - [Command Line](#command-line)
  - [Worked Examples](#worked-examples)
  - [Output](#output)
  - [Understanding the Numbers](#understanding-the-numbers)
    - [Sample Matching](#sample-matching)
    - [Detection and OBB Metrics](#detection-and-obb-metrics)
    - [Keypoint Metrics](#keypoint-metrics)
    - [Threshold Applicability](#threshold-applicability)
    - [Profiling Numbers](#profiling-numbers)
  - [Ground-Truth Datasets](#ground-truth-datasets)
    - [Create a Dataset](#create-a-dataset)
    - [Dataset Format](#dataset-format)
    - [Bundled Datasets](#bundled-datasets)
  - [Model Tuning](#model-tuning)
  - [Exit Codes](#exit-codes)
  - [Troubleshooting](#troubleshooting)
  - [Standalone Tools](#standalone-tools)

## Settings File

By default, `drpai.py` reads `settings.json` in the repository root. To use another file,
add `--config <path>`. The file has three top-level keys: `board`, `defaults`, and `runs`.

The following example defines two runs. The first run uses the MediaPipe model that the
repository bundles. The second run uses a YOLOX hand detection model compiled with RUHMI MPU DRP-AI3 v3.0.0:

```json
{
  "schema_version": "drpai_run_config_v1",

  "board": {
    "host": "<board_ip>",
    "user": "ubuntu",
    "password_env": "BOARD_PASSWORD",
    "workspace": "/home/ubuntu/drpai_ws",
    "venv": "/home/ubuntu/drpai_ws/.venv"
  },

  "defaults": {
    "models_config": "models_config.yaml",
    "debug": false,
    "visualize": true,
    "evaluation": {
      "conf_thres": 0.25,
      "iou_thres": 0.50,
      "pck_thres": 0.05,
      "strict": true,
      "export_json": true,
      "export_csv": true,
      "warmup_samples": 0,
      "profiling": true
    }
  },

  "runs": [
    {
      "name": "mediapipe_eval",
      "model": "mediapipe",
      "model_path": "examples/mediapipe_hand_landmark/mediapipe_hand_landmark",
      "detection": {
        "images": ["datasets_ground_truth/mediapipe_hand_keypoints/images/IMG_00000002.jpg"]
      },
      "evaluation": {
        "dataset": "datasets_ground_truth/mediapipe_hand_keypoints"
      }
    },
    {
      "name": "yolox_eval",
      "model": "yolox",
      "model_key": "yolox_hand",
      "model_path": "/home/<user>/yolox_hand",
      "evaluation": {
        "dataset": "datasets_ground_truth/yolox_hand_bbox",
        "iou_thres": 0.45
      }
    }
  ]
}
```

A relative path on the host PC resolves from the directory of the settings file.

### `board`

The `board` object describes the target board and the login method:

| Key | Type | Required | Description |
| --- | --- | --- | --- |
| `host` | string | Yes | Host name or IP address of the board. |
| `user` | string | Yes | SSH login user. |
| `workspace` | string | Yes | Absolute path of the board-side directory that receives the repository mirror, the model folders, and the job directories (`.drpai_runs/`). The directory must exist. |
| `venv` | string | No | Absolute path of the Python virtual environment on the board. The tool activates it before it starts the board job. A non-interactive SSH session does not activate any environment, so the tool can only find the environment through this key. Without it, the tool uses the system `python3`. |
| `password_env` | string | No | Name of the environment variable that holds the SSH password, for example `BOARD_PASSWORD`. The settings file never contains the password. Requires `sshpass` on the host PC. |
| `ssh_key` | string | No | Path of the SSH private key, passed to `ssh -i`. |

Export the password variable in the shell that starts the tool:

```bash
export BOARD_PASSWORD='<board_password>'
```

Note: `~/.bashrc` returns early in a non-interactive shell, so an `export` line in
`~/.bashrc` does not reach the tool when a script or an IDE task starts it.

Omit both `password_env` and `ssh_key` when the board already accepts your key without a
password, for example after `ssh-copy-id`.

### `defaults`

The `defaults` object applies to every run unless the run overrides a key:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `models_config` | string | `models_config.yaml` | Model tuning file. The path resolves from the settings file directory, and the file must be inside the repository, because the tool mirrors only the repository to the board. |
| `debug` | bool | `false` | Enables DRP-AI tensor debug logging on the host and the board. |
| `visualize` | bool | `true` | Renders prediction overlays and writes the HTML profiling report. |
| `evaluation` | object | See the next table | Scoring and reporting settings. |

The `defaults.evaluation` object holds the scoring and reporting settings:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `conf_thres` | float | `0.25` | Minimum prediction score. Detection and OBB only. |
| `iou_thres` | float | `0.50` | Intersection over union (IoU) for true-positive matching and for mean IoU. Does not affect mAP. |
| `pck_thres` | float | `0.05` | PCK radius as a fraction of the ground-truth keypoint extent. Keypoints only. |
| `strict` | bool | `true` | Fails the run when a prediction cannot be matched to a ground-truth sample. With `false`, the evaluator selects the closest sample and records a warning. |
| `export_json` | bool | `true` | Writes `evaluation_summary.json`. |
| `export_csv` | bool | `true` | Writes `evaluation_per_sample.csv`. |
| `warmup_samples` | int | `0` | Excludes the first N samples from the profiling statistics. The samples stay in the per-sample table, marked as warmup. The board already runs two untimed passes after model load, so most runs need `0`. |
| `profiling` | bool | `true` | Writes `profiling_report.md`. The board always collects profiling data, so you can profile a run later. |

Note: the tool ignores a misspelled key in an `evaluation` object without an error. If a
setting has no effect, check its spelling against this table.

### `runs`

The `runs` list defines the runs. The tool executes them in order, unless `--run` selects a
subset:

| Key | Type | Required | Description |
| --- | --- | --- | --- |
| `name` | string | Yes | Name of the report directory `reports/<name>/`. A single path component: no `/`, and not `.` or `..`. |
| `model` | string | Yes | `hrnetv2`, `mediapipe`, `yolov8_detect`, or `yolox`. |
| `model_path` | string | Yes | Host-side path of the compiled model folder. The tool mirrors it to `<workspace>/<folder_name>/`. |
| `model_key` | string | No | Key in `models_config.yaml` that supplies the label map and the tuning overrides. Detection models only. |
| `models_config` | string | No | Tuning file for this run. |
| `remote_model_path` | string | No | Board-side model path, when it differs from `<workspace>/<folder_name>`. |
| `detection.images` | list of strings | For detection mode | Host-side image paths. Each file name (without the extension) must be unique in the list. |
| `evaluation.dataset` | string | For evaluation mode | Ground-truth dataset folder. The folder can be outside the repository. |
| `evaluation.<key>` | - | No | Overrides a `defaults.evaluation` key for this run. |
| `visualize`, `debug` | bool | No | Overrides the default for this run. |

A run executes detection mode if it has `detection.images`, and evaluation mode if it has
`evaluation.dataset`.

### Value Resolution

When a setting is defined in more than one place, the tool uses the first of the following
sources that defines it:

1. Command-line option.
2. The entry in `runs`.
3. `defaults`.
4. The built-in default.

The tool writes the resolved values to `reports/<name>/<mode>/run_meta.json`, so each report
records the settings that produced it.

## Command Line

Run `drpai.py` from the repository root on the host PC. The following table
lists the options:

| Option | Description |
| --- | --- |
| `--config <path>` | Settings file. Default: `settings.json` in the repository root. |
| `--run <name> [<name> ...]` | Runs only the named entries. |
| `--mode {detection,evaluation,all}` | Runs only one mode. Default: `all`. |
| `--list` | Lists the runs in the settings file and exits. |
| `--reports-dir <path>` | Report root. Default: `reports/` in the repository root. |
| `--visualize`, `--no-visualize` | Turns overlay rendering and the HTML profiling report on or off. |
| `--model-path <path>` | Overrides `model_path`. Requires `--run` with exactly one run. |
| `--image <path> [<path> ...]` | Overrides `detection.images`. Requires `--run` with exactly one run. |
| `--dataset <path>` | Overrides `evaluation.dataset`. Requires `--run` with exactly one run. |
| `--conf-thres`, `--iou-thres`, `--pck-thres` | Overrides the threshold for all selected runs. Requires a mode that includes evaluation. |
| `--strict`, `--no-strict` | Overrides `strict`. |
| `--export-json`, `--no-export-json`, `--export-csv`, `--no-export-csv` | Overrides the export settings. |
| `--warmup-samples <n>` | Overrides `warmup_samples`. |
| `--profiling`, `--no-profiling` | Overrides `profiling`. |
| `--board-host <host>`, `--board-user <user>` | Overrides `board.host` and `board.user`. |
| `--keep-going` | Continues with the next run after a run fails. |
| `--dry-run` | Prints the execution plan and the `ssh` and `rsync` commands without running them. |
| `--verbose`, `-v` | Prints every remote command and the complete `rsync` output. |
| `--debug` | Enables DRP-AI tensor debug output (`DEBUG=1`) on the host and the board. |

Note: `--dry-run` does not connect to the board and does not run the preflight checks, so
it does not detect a wrong path, a wrong `model_key`, or a dataset that does not match the
model. Run the tool without `--dry-run` to run these checks. The checks finish before the
tool transfers any file.

The following commands show common invocations:

```bash
# Run every configured run in both modes.
python3 drpai.py

# Run only detection mode.
python3 drpai.py --mode detection

# Run one configured run, or several.
python3 drpai.py --run mediapipe_eval
python3 drpai.py --run mediapipe_eval yolox_eval

# Evaluate every run again with another IoU threshold.
python3 drpai.py --mode evaluation --iou-thres 0.40

# Try another compiled model folder without editing the settings file.
python3 drpai.py --run yolox_eval --model-path ../yolox_hand_v2

# Measure without overlay rendering on the board.
python3 drpai.py --no-visualize

# Show the plan and the commands without running them.
python3 drpai.py --dry-run --verbose
```

## Worked Examples

Each example is one entry for the `runs` list. Add the entry to `settings.json`, and then
select it with `--run <name>`. The examples run against the bundled ground-truth datasets.

The MediaPipe model is bundled in `examples/mediapipe_hand_landmark/`. You can compile the
other models with RUHMI MPU DRP-AI3 v3.0.0. The RZ/V2H RDK model zoo repositories in the
following table also publish them:

| Model | Source repository | Folder |
| --- | --- | --- |
| MediaPipe hand landmarks | [`rzv_pose_estimation`](https://github.com/renesas-rdk/rzv_pose_estimation) | `config/models/mediapipe_hand_landmark/` |
| HRNetV2 hand keypoints | [`rzv_pose_estimation`](https://github.com/renesas-rdk/rzv_pose_estimation) | `config/models/hrnetv2_hand_landmark/` |
| YOLOX hand detection | [`rzv_pose_estimation`](https://github.com/renesas-rdk/rzv_pose_estimation) | `config/models/yolox_hand/` |
| YOLOX soft objects detection | [`rzv_soft_objects_detection`](https://github.com/renesas-rdk/rzv_soft_objects_detection) | `config/models/yolox_soft_objects/` |

Replace `<model_folder>` in each example with the path of the compiled model folder on the
host PC. The name of the folder does not matter.

MediaPipe hand landmarks, task `keypoint_2d`:

```json
{
  "name": "mediapipe_eval",
  "model": "mediapipe",
  "model_path": "examples/mediapipe_hand_landmark/mediapipe_hand_landmark",
  "detection": { "images": ["datasets_ground_truth/mediapipe_hand_keypoints/images/IMG_00000002.jpg"] },
  "evaluation": { "dataset": "datasets_ground_truth/mediapipe_hand_keypoints" }
}
```

HRNetV2 hand keypoints, task `keypoint_2d`:

```json
{
  "name": "hrnetv2_eval",
  "model": "hrnetv2",
  "model_path": "<model_folder>",
  "evaluation": { "dataset": "datasets_ground_truth/hrnetv2_hand_keypoints" }
}
```

YOLOX hand detection, task `detection`:

```json
{
  "name": "yolox_eval",
  "model": "yolox",
  "model_key": "yolox_hand",
  "model_path": "<model_folder>",
  "evaluation": { "dataset": "datasets_ground_truth/yolox_hand_bbox" }
}
```

YOLOX soft objects detection, task `detection` with five classes:

```json
{
  "name": "yolox_soft_objects_eval",
  "model": "yolox",
  "model_key": "yolox_soft_objects",
  "model_path": "<model_folder>",
  "evaluation": { "dataset": "datasets_ground_truth/yolox_soft_objects" }
}
```

The keypoint models take no `model_key`. Their tuning values are in the preprocess and
postprocess configuration classes in `drpai/models/`.

The following table shows the result of each example on the bundled datasets:

| Run | Result |
| --- | --- |
| `mediapipe_eval` | mean EPE 4.08 px, NME 0.0262, PCK 0.952 |
| `hrnetv2_eval` | mean EPE 3.99 px, NME 0.0249, PCK 0.933 |
| `yolox_eval` | precision 0.40, recall 0.40, mAP at 0.50 0.40 |
| `yolox_soft_objects_eval` | precision 0.90, recall 0.90, mAP at 0.50 0.90 |

## Output

The tool writes the reports to `reports/` on the host PC:

```text
reports/
  summary.md                         summary of the runs of the last invocation
  <run_name>/
    detection/                       detection mode
      job.json                       manifest sent to the board
      run_meta.json                  git commit, board, and resolved settings
      embedded_prediction_set.json   predictions, latency, and profiling data
      board_stderr.log               board-side error output
      visualizations/                overlays (with visualize)
    evaluation/                      evaluation mode
      job.json
      run_meta.json
      embedded_prediction_set.json
      evaluation_summary.md          accuracy metrics
      evaluation_summary.json        with export_json
      evaluation_per_sample.csv      with export_csv
      profiling_report.md            latency, CPU, and memory (with profiling)
      profiling_visualization.html   charts (with profiling and visualize)
      board_stderr.log
      visualizations/
```

Each invocation of `drpai.py` replaces `summary.md` with the runs of that invocation only.
For example, `--run yolox_eval` leaves one row. To compare several runs in one table, run them
in one invocation.

`profiling_visualization.html` is a self-contained file. Open it in a web browser; it needs
no web server and no network access.

If the `pandas` package is installed on the host PC, the terminal also shows the
detection, evaluation, and profiling tables of each run. Without `pandas`, the tool skips
these tables. The reports are complete in both cases.

## Understanding the Numbers

### Sample Matching

The evaluator matches each prediction to one ground-truth sample by the image file name
without the extension. That name must equal the `sample_id` of the sample. If a prediction
does not match any sample, the run fails when `strict` is `true`. When `strict` is `false`,
the evaluator selects the sample with the closest object count and class distribution and
records a warning in `evaluation_summary.md`. In that case, the metrics can be computed
against the wrong image.

### Detection and OBB Metrics

Note: Oriented bounding box (OBB) detection with the `OBBDetections` result type is not available. It is not verified
on hardware with RUHMI 3.0. You can use it with your own model, but correct results are not
guaranteed.

The evaluator matches predictions to ground-truth objects of the same class, per image. OBB
detection uses the IoU of the four-corner polygons; detection uses the IoU of axis-aligned
boxes. The following table lists the metrics:

| Metric | Definition | Better |
| --- | --- | --- |
| `tp` | Predictions matched to a ground-truth object of the same class at an IoU of at least `iou_thres` | Higher |
| `fp` | Predictions without a match | Lower |
| `fn` | Ground-truth objects without a match | Lower |
| `precision` | `tp / (tp + fp)` | Higher |
| `recall` | `tp / (tp + fn)` | Higher |
| `f1` | Harmonic mean of precision and recall | Higher |
| `mean_iou`, `mean_obb_iou` | Mean IoU over the matched pairs | Higher |
| `map_50` | Mean average precision (mAP) at an IoU of 0.50, over the classes with ground-truth objects | Higher |
| `map_50_95` | mAP averaged over IoU values from 0.50 to 0.95 in steps of 0.05 | Higher |

`iou_thres` does not affect mAP: `map_50` always uses an IoU of 0.50, and `map_50_95` uses
its own IoU range. A change to `iou_thres` moves only precision, recall, F1, and mean IoU.

### Keypoint Metrics

The evaluator pairs predicted and ground-truth instances by the smallest mean keypoint
distance, and compares the keypoints by index. Keep the keypoint count and order of the
model output the same as in the dataset: when the counts differ, the evaluator compares only
the first keypoints up to the smaller count. The following table lists the metrics:

| Metric | Definition | Better |
| --- | --- | --- |
| `mean_epe_px` | Mean end-point error (EPE): the Euclidean distance between predicted and ground-truth keypoints, in pixels | Lower |
| `mean_nme` | Normalized mean error (NME): EPE divided by the diagonal of the ground-truth keypoint extent | Lower |
| `pck` | Percentage of correct keypoints (PCK): the fraction of keypoints with a normalized error below `pck_thres` | Higher |
| `norm_mode` | Normalizer used: `gt_bbox_diagonal`, `image_diagonal`, or `mixed` | - |
| `per_keypoint_error_px` | Mean pixel error per keypoint index | Lower |

If the keypoint extent of a sample is zero, the evaluator uses the image diagonal and
records a warning. Compare two runs directly only when `norm_mode` is the same.

`pck_thres` is a fraction of the hand size, not a pixel count. For a hand with a diagonal of
about 150 px, `0.05` is about 7.5 px.

### Threshold Applicability

The following table shows which settings affect which models:

| Setting | `yolox`, `yolov8_detect` | `hrnetv2`, `mediapipe` |
| --- | --- | --- |
| `conf_thres` | Yes | No |
| `iou_thres` | Yes (not mAP) | No |
| `pck_thres` | No | Yes |
| `strict`, `export_json`, `export_csv`, `visualize` | Yes | Yes |
| `warmup_samples`, `profiling` | Yes | Yes |

`conf_thres` and the model-side `score_threshold` in `models_config.yaml` both filter
predictions, and the higher value applies. Keep the two values aligned; otherwise a change to
the lower value has no effect.

### Profiling Numbers

The board measures every image in the following windows:

| Measurement | Window | Excludes |
| --- | --- | --- |
| Latency | Preprocess, inference, and postprocess of one image | Image decoding, model load, rendering, and file transfer |
| CPU usage | The same window as latency | Everything outside the window |
| Memory | The board job session, including model load | Overlay rendering and report writing |

The profiling report shows the following values:

- Latency: minimum, mean, median (P50), 95th percentile (P95), and maximum, per stage. Pipeline
  FPS is 1000 divided by the mean total latency in milliseconds.
- CPU usage of the inference process: on a scale of 0% to 100% of all CPU cores of the board.
- CPU usage of the board system: the busy fraction of all cores. The Linux counters behind
  this value advance in steps of 10 ms, so the value of a single image is coarse for a fast
  model. Read the mean over many images.
- Memory: in GB. The report separates the baseline, the value after model load, the peak,
  and the growth. Board system memory excludes the memory reserved for the DRP-AI device.

After the model loads, the board runs the complete pipeline twice on the first image without
timing. These passes keep one-time initialization out of every measured image, including a
detection run with one image. To exclude more samples from the statistics, set
`warmup_samples`.

With a five-image dataset, the percentiles are close to the minimum and the maximum. Use a
larger dataset before you compare small differences between runs.

## Ground-Truth Datasets

The repository provides one dataset for each supported model in `datasets_ground_truth/`.
To evaluate your own model on your own images, create a dataset with
`scripts/prepare_ground_truth_dataset.py`.

### Create a Dataset

The script converts YOLO, Pascal VOC, or COCO annotations into the dataset format of the
tool. To create a detection dataset from YOLO labels:

1. Put the images in one directory and the YOLO label files (`<image_name>.txt`) in another
   directory.
2. Write the class names in a text file, one name per line, in class ID order. A
   `data.yaml` file from Ultralytics or Roboflow also works.
3. Run the script from the repository root:

   ```bash
   python3 scripts/prepare_ground_truth_dataset.py \
     --format yolo \
     --task detection \
     --dataset-name my_hand_bbox \
     --images /path/to/images \
     --annotations /path/to/labels \
     --classes /path/to/classes.txt \
     --model-name yolox \
     --model-artifact yolox_hand_fhd_crop
   ```

   The script writes the dataset to `datasets_ground_truth/my_hand_bbox/` and prints the
   number of images, objects, and classes.

4. Set `evaluation.dataset` of the run to the new folder.

The script accepts the following arguments:

| Argument | Required | Description |
| --- | --- | --- |
| `--format {yolo,voc,coco}` | Yes | Input annotation format. |
| `--task {detection,obb,keypoint}` | Yes | Task of the dataset. |
| `--dataset-name <name>` | Yes | Name of the output folder. |
| `--images <path>` | Yes | Input image directory. |
| `--annotations <path>` | Yes | Input label directory, or the annotation file for COCO. |
| `--classes <path>` | No | Class names: a `data.yaml` file or one name per line. Fixes the class ID order. |
| `--output-dir <path>` | No | Output root. Default: `datasets_ground_truth/`. |
| `--random-images <n>` | No | Selects N random annotated images. |
| `--model-name <name>` | No | Value of `target_model.model_name`. Set it to the `model` of the run, because the tool checks this value. |
| `--model-artifact <name>` | No | Value of `target_model.model_artifact`. For information only. |
| `--overwrite` | No | Replaces an existing output folder. Without it, an existing folder is an error. |

For a COCO input, set `--classes` to a file with the class names in model order, for example the 80 COCO
class names in the order of their category IDs. Without it, the script numbers only the categories that
occur in the input, so a subset of COCO gets fewer class IDs than the model, and the class IDs no longer
match the model.

The script reads the following input formats:

| Format | Detection | OBB | Keypoint |
| --- | --- | --- | --- |
| YOLO | `class cx cy w h` | `class x1 y1 x2 y2 x3 y3 x4 y4` | YOLO pose rows |
| Pascal VOC XML | `bndbox` | Not supported | Not supported |
| COCO JSON | `bbox` | Not supported | `keypoints` |

The script scales normalized YOLO coordinates to absolute pixels. It scales YOLO OBB corners
only when they are normalized. COCO class names come from `categories`, and Pascal VOC class
names come from the object names in the XML files.

The script skips images without annotations, because every sample needs at least one object.

### Dataset Format

A dataset folder has the following layout:

```text
<dataset_name>/
  dataset_meta.json
  ground_truth.json
  images/
```

`dataset_meta.json` holds the summary of the dataset:

| Field | Type | Description |
| --- | --- | --- |
| `dataset_name` | string | Name of the dataset folder. |
| `schema_version` | string | `drpai_ground_truth_v1`. |
| `target_model.model_name` | string | `hrnetv2`, `mediapipe`, `yolov8_detect`, or `yolox`. The tool stops the run if this value differs from the `model` of the run. |
| `target_model.model_artifact` | string | Name of the compiled model folder. For information only. |
| `task` | string | `keypoint_2d`, `detection`, or `obb_detection`. |
| `coordinate_format` | string | `absolute_pixel`. |
| `image_count`, `object_count` | int | Number of images and of annotated objects. |
| `class_names` | list of strings | Class names in class ID order. |
| `notes` | list | Free-form notes. |

`ground_truth.json` holds the annotations. If the two files disagree on `task`, the
evaluator uses `ground_truth.json` and records a warning. It has the same `dataset_name`,
`schema_version`, `target_model`, `task`, and `coordinate_format` fields, plus the
following fields:

| Field | Type | Description |
| --- | --- | --- |
| `classes` | list | One `{"class_id": <int>, "class_name": "<name>"}` entry per class. |
| `samples` | list | One entry per image. |

Each entry in `samples` has the following fields:

| Field | Type | Description |
| --- | --- | --- |
| `sample_id` | string | The image file name without the extension, for example `IMG_00000002`. The evaluator matches predictions to samples by this value. |
| `image.path` | string | Path relative to the dataset folder, for example `images/IMG_00000002.jpg`. |
| `image.width`, `image.height` | int | Image size in pixels. |
| `objects` | list | Annotated objects. At least one object is required. |

Each object has `object_id`, `class_id`, and `class_name`, and the following field for its
task:

| Task | Field | Format |
| --- | --- | --- |
| `detection` | `bbox_xyxy_abs` | `[x1, y1, x2, y2]` in pixels. `bbox_xywh_abs` (`[x, y, w, h]`) is an equivalent optional form. |
| `obb_detection` | `obb_corners_abs` | `[[x0, y0], [x1, y1], [x2, y2], [x3, y3]]` in pixels, in polygon order. |
| `keypoint_2d` | `keypoints` | List of `{"id": <int>, "name": "<name>", "x": <float>, "y": <float>}`. |

The hand keypoint datasets use 21 keypoints with IDs 0 to 20, in this order:

```text
wrist,
thumb_cmc,  thumb_mcp,  thumb_ip,   thumb_tip,
index_mcp,  index_pip,  index_dip,  index_tip,
middle_mcp, middle_pip, middle_dip, middle_tip,
ring_mcp,   ring_pip,   ring_dip,   ring_tip,
pinky_mcp,  pinky_pip,  pinky_dip,  pinky_tip
```

Coordinates are absolute pixels, with the origin at the top-left corner of the image. Ground
truth has no confidence scores.

### Bundled Datasets

The repository provides the following datasets:

| Dataset | `model_name` | Task | Images | Objects | Image size | Classes |
| --- | --- | --- | --- | --- | --- | --- |
| `hrnetv2_hand_keypoints` | `hrnetv2` | `keypoint_2d` | 5 | 5 | 224 x 224 | `hand` |
| `mediapipe_hand_keypoints` | `mediapipe` | `keypoint_2d` | 5 | 5 | 224 x 224 | `hand` |
| `yolox_hand_bbox` | `yolox` | `detection` | 5 | 5 | 224 x 224 | `hand` |
| `yolox_soft_objects` | `yolox` | `detection` | 5 | 10 | 640 x 640 | `carrot`, `coke`, `egg`, `pp_cup`, `sponge` (interim: only `coke` and `egg` have objects) |
## Model Tuning

`models_config.yaml` in the repository root holds the label maps and the preprocess and
postprocess settings of the detection models. A run uses an entry through `model_key`:

```yaml
models:
  yolox_soft_objects:
    names:
      0: carrot
      1: coke
      2: egg
      3: pp_cup
      4: sponge
    preprocess:
      model_color_space: bgr
```

The entry keys have the following effects:

- `names` becomes the label map in detection mode. Evaluation mode uses the `classes` of the
  dataset instead, so the class IDs must be the same in both.
- The keys under `preprocess` and `postprocess` replace the values in the configuration
  classes of the model.
- An unknown key under `preprocess` or `postprocess` stops the board job with exit code `3`.
  `board_stderr.log` lists the valid keys.

The tool checks before the run that `model_key` exists in the file.

Write a comment next to each tuned value with the reason for the value, so that the value
can be changed safely later.

## Exit Codes

`drpai.py` returns one of the following exit codes:

| Code | Meaning | Typical cause |
| --- | --- | --- |
| `0` | Success | - |
| `1` | Configuration or usage error, before any board contact | Invalid `settings.json`, unknown `model_key`, missing path, dataset that does not match the model, invalid run name |
| `2` | Transfer or SSH failure | Board not reachable, login rejected, missing or read-only workspace, `rsync` error |
| `3` | Board job failure | Native runtime build error, missing `/dev/drpai0`, model load error, unknown tuning key, image decoding error |
| `4` | Evaluation or profiling failure | Prediction that does not match a sample under `strict`, invalid prediction set |
| `5` | One or more runs failed with `--keep-going` | At least one run failed, and the other runs completed |

The board-side error output is in `reports/<run>/<mode>/board_stderr.log`.

## Troubleshooting

The following table lists common problems:

| Symptom | Cause | Solution |
| --- | --- | --- |
| Exit code `1`: `... is a RUHMI 2.x (MERA) model folder` | `model_path` points to a model compiled with DRP-AI TVM (RUHMI 2.x). | Compile the model with RUHMI MPU DRP-AI3 v3.0.0. |
| Exit code `1`: `missing prepost_*.yaml` or `missing <file>` | The RUHMI 3.0 model folder is incomplete. | Copy the complete output folder of the DRP-AI Translator i8. |
| Exit code `3`: `native runtime build failed`, with `linux/drpai.h: No such file or directory` | The DRP-AI driver header is missing on the board. | Use the RZ/V2H RDK Ubuntu image, which includes `/usr/include/linux/drpai.h`. |
| Exit code `3`: `native runtime build failed`, with `C++ compiler 'g++' not found` | The board has no C++ compiler. | Run `sudo apt install -y g++` on the board. |
| Exit code `3`: `DRP-AI device /dev/drpai0 not found` | The DRP-AI driver is not loaded. | Check the board image and the driver with `ls -l /dev/drpai0`. |
| Exit code `1`: `run name must be a single path component` | `name` contains `/`, or is `.` or `..`. | Rename the run. |
| Exit code `1`: `dataset target model ... does not match run model ...` | `target_model.model_name` of the dataset differs from `model` of the run. | Select the matching dataset, or correct `dataset_meta.json`. |
| Exit code `1`: `sample_id ... does not match image filename stem ...` | A `sample_id` differs from its image file name. | Rename the image or the sample. |
| Exit code `1`: `models_config ... is outside the repository` | `models_config` points outside the repository. | Move the tuning file into the repository. |
| Exit code `2`: `environment variable 'BOARD_PASSWORD' (board.password_env) is not set` | The variable is not exported in the shell that started the tool. | Run `export BOARD_PASSWORD='<board_password>'` in the same shell. |
| Python traceback that ends with `FileNotFoundError: [Errno 2] No such file or directory: 'sshpass'` (exit code `1`) | `password_env` is set, but `sshpass` is not installed. | Run `sudo apt install -y sshpass`, or use key-based login. |
| Exit code `2`: `workspace does not exist` | The workspace directory is missing on the board. | Create the workspace and the virtual environment on the board. See the [README](../README.md). |
| Exit code `2`: connection refused or permission denied | Wrong `host`, `user`, or credentials. | Check that `ssh <user>@<host>` works in a terminal. |
| Exit code `3`: `drpai_load failed: model load failed` | The model folder is damaged, or the model does not fit in the DRP-AI memory area. | Check the `DrpAiRuntimeWrapper` messages in `board_stderr.log`. |
| Exit code `3`: duplicate profiling `prediction_id` | Two images in `detection.images` have the same file name. | Give each image a unique file name. |
| Exit code `1`: `model_path not found`, `models_config not found`, or a missing image | A path of the run does not exist on the host PC. | Correct the path. The message names the run and the path. |
| `Cannot match prediction image to GT sample` from `python_evaluation_tool.py` | The prediction set was scored against another dataset, or the dataset has two images with the same file name. | Use the dataset of the run, and give each image a unique file name. |
| Exit code `4`: `must leave at least one measured sample` | `warmup_samples` is equal to or larger than the number of images. | Lower `warmup_samples`. |
| Empty detection results | The model-side `score_threshold` is higher than `conf_thres`, or the other way round. | Align the two values. |
| A change to `iou_thres` does not change mAP | mAP uses its own IoU values. | Read precision, recall, F1, and mean IoU. |

To see every remote command and the complete `rsync` output, add `--verbose`.

## Standalone Tools

The underlying tools run independently, for example to score a run again without the board.

To score an existing prediction set on the host PC:

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/mediapipe_hand_keypoints \
  --prediction-set reports/mediapipe_eval/evaluation/embedded_prediction_set.json \
  --out /tmp/mediapipe_rescore \
  --pck-thres 0.10 --strict --export-json
```

Note: this tool defaults to non-strict matching. Add `--strict` to get the behavior of
`drpai.py`.

To create the profiling report of a completed run again:

```bash
python3 profiling/python_profiling_tool.py --run-name mediapipe_eval --visualize
```

`--run-name` reads `reports/<name>/evaluation/embedded_prediction_set.json`. To read a
prediction set at another path, use `--input <path>`.

The following commands run on the board, from `<workspace>/drp-ai-deployment` with the
virtual environment activated (`source ../.venv/bin/activate`).

To run one image through a model:

```bash
python3 -m apps.drpai_demo.demo_app \
  --model mediapipe \
  --model_path ../mediapipe_hand_landmark \
  --image /tmp/hand.jpg
```

The demo writes the overlay to `<image_name>_<model>_vis.jpg` next to the input image.

To run a board job again from the manifest of an earlier run:

```bash
python3 -m apps.board_runner.run_job \
  --job ../.drpai_runs/mediapipe_eval/job.json \
  --out /tmp/mediapipe_eval_out
```

The tool keeps the job directories in `<workspace>/.drpai_runs/` and does not delete them.
