# DRP-AI Deployment: Usage

How to configure and run `drpai.py`: the settings file, the command line, worked examples
per model, what lands in a report directory, and what to check when something fails.

---

## Table of Contents

- [DRP-AI Deployment: Usage](#drp-ai-deployment-usage)
  - [Table of Contents](#table-of-contents)
  - [1. Quick Start](#1-quick-start)
  - [2. Settings File](#2-settings-file)
    - [2.1 Complete Example](#21-complete-example)
    - [2.2 `board`](#22-board)
    - [2.3 `defaults`](#23-defaults)
    - [2.4 `runs`](#24-runs)
    - [2.5 Value Resolution](#25-value-resolution)
  - [3. Command Line](#3-command-line)
    - [3.1 Reference](#31-reference)
    - [3.2 Common Invocations](#32-common-invocations)
  - [4. Worked Examples](#4-worked-examples)
  - [5. Output](#5-output)
  - [6. Model Tuning](#6-model-tuning)
  - [7. Troubleshooting](#7-troubleshooting)
  - [8. Standalone Tools](#8-standalone-tools)
  - [Related Documents](#related-documents)

---

## 1. Quick Start

From the repository root on the Host PC:

```bash
# 1. Describe your board and models
$EDITOR settings.json

# 2. Check the plan without touching the board
python3 drpai.py --dry-run

# 3. Run everything
python3 drpai.py
```

Results appear under `reports/<run_name>/detection/` and `reports/<run_name>/evaluation/`,
with a cross-run comparison at `reports/summary.md`.

---

## 2. Settings File

`settings.json` beside `drpai.py` is read by default; `--config PATH` selects another.
It has three top-level keys: `board`, `defaults` and `runs`.

### 2.1 Complete Example

```jsonc
{
  "schema_version": "drpai_run_config_v1",

  "board": {
    "host": "10.5.5.111",
    "user": "ubuntu",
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
      "warmup_samples": 1,
      "profiling": true
    }
  },

  "runs": [
    {
      "name": "mediapipe_eval",
      "model": "mediapipe",
      "model_path": "examples/mediapipe_hand_landmark/mp_handlandmark_fhd_crop",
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
      "model_path": "<path-to>/rzv_object_detection/config/models/yolox_hand",
      "detection": {
        "images": ["datasets_ground_truth/yolox_hand_bbox/images/IMG_00000002.jpg"]
      },
      "evaluation": {
        "dataset": "datasets_ground_truth/yolox_hand_bbox",
        "iou_thres": 0.45
      }
    }
  ]
}
```

Host-side relative paths resolve against the settings file's directory.

### 2.2 `board`

| Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `host` | string | yes | - | Board hostname or IP. |
| `user` | string | yes | - | SSH login user. |
| `workspace` | string | yes | - | Absolute board-side directory holding the mirrored repository, model folders and the tool's work directory. |
| `venv` | string | no | none | Absolute path to a Python virtual environment, activated before each remote command. Without it the board's system `python3` is used. |
| `ssh_key` | string | no | none | Private key path, passed to `ssh -i` and `rsync -e`. |
| `password_env` | string | no | none | **Name** of an environment variable holding the ssh password. Requires `sshpass`. |

Omit both `ssh_key` and `password_env` for a board that already accepts key-based or
passwordless login.

On Ubuntu 24.04 the board's system Python is protected under PEP 668, so the MERA and TVM
wheels normally live in a virtual environment: set `venv` in nearly all cases. A
non-interactive ssh session does not activate any environment, so the environment cannot
be discovered automatically.

### 2.3 `defaults`

Applies to every run unless overridden.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `models_config` | string | `models_config.yaml` | Model tuning YAML, relative to the repository root. |
| `debug` | bool | `false` | Enable DRP-AI tensor debug logging on host and board. |
| `visualize` | bool | `true` | Render prediction overlays, and write the profiling HTML report. |
| `evaluation` | object | see below | Scoring and reporting settings. |

`defaults.evaluation`:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `conf_thres` | float | `0.25` | Prediction score floor. Detection and OBB only. |
| `iou_thres` | float | `0.50` | IoU for TP matching and mean IoU. Does not affect mAP. |
| `pck_thres` | float | `0.05` | PCK radius as a fraction of the ground-truth bounding-box diagonal. Keypoints only. |
| `strict` | bool | `true` | Fail when a prediction cannot be matched to a ground-truth sample, instead of selecting the closest one. |
| `export_json` | bool | `true` | Write `evaluation_summary.json`. |
| `export_csv` | bool | `true` | Write `evaluation_per_sample.csv`. |
| `warmup_samples` | int | `1` | Exclude the first N samples from profiling aggregates. They remain visible in the per-sample table, flagged as warmup. |
| `profiling` | bool | `true` | Generate `profiling_report.md`. Profiling data is collected regardless, so a run can be profiled later. |

`visualize` sits at the top level because both modes produce visual output: overlays in
detection and evaluation, plus the profiling HTML.

### 2.4 `runs`

An ordered list. Every entry runs in sequence unless `--run` narrows the selection.

| Key | Type | Required | Description |
| --- | --- | --- | --- |
| `name` | string | yes | Report directory name. Must be a single path component: no `/`, no `.`, no `..`. |
| `model` | string | yes | `hrnetv2`, `mediapipe`, `yolov8_detect`, `yolov8_obb`, or `yolox`. |
| `model_path` | string | yes | Host-side path to the compiled MERA deployment folder. Mirrored to `<workspace>/<basename>/`. |
| `model_key` | string | no | Key in `models_config.yaml` supplying the label map and tuning overrides. |
| `models_config` | string | no | Per-run override of the tuning YAML. |
| `remote_model_path` | string | no | Board-side model path, when it must differ from `<workspace>/<basename>`. |
| `detection.images` | list[string] | for detection mode | Host-side image paths. |
| `evaluation.dataset` | string | for evaluation mode | Ground-truth dataset folder. |
| `evaluation.*` | | no | Any `defaults.evaluation` key, overridden for this run. |
| `visualize`, `debug` | bool | no | Per-run overrides. |

### 2.5 Value Resolution

Highest precedence first:

1. **CLI flag**
2. **`runs[i]`**
3. **`defaults`**
4. **Tool built-in**

The resolved values are written to `reports/<name>/run_meta.json`, so a report records the
settings that actually produced it rather than whatever the config says later.

---

## 3. Command Line

### 3.1 Reference

```
usage: drpai.py [options]

Run DRP-AI model detection and/or evaluation on a target board.

Config:
  --config PATH             Run settings JSON
                            (default: settings.json beside this script)

Selection:
  --run NAME [NAME ...]     Run only these entries (default: all, in config order)
  --mode {detection,evaluation,all}
                            Which usage to execute (default: all)
  --list                    List runs defined in the config and exit

Output:
  --reports-dir PATH        Report root (default: <script-dir>/reports)
  --visualize / --no-visualize
                            Prediction overlays + profiling HTML

Run overrides (required by "run" option):
  --model-path PATH         Compiled MERA deployment folder, host-side path
  --image PATH [PATH ...]   Detection-mode input images
  --dataset PATH            Evaluation-mode ground-truth dataset folder

Evaluation overrides (required by "run" with all or evaluation):
  --conf-thres FLOAT        Prediction score floor (detection/OBB only)
  --iou-thres FLOAT         TP matching + mean IoU (does not affect mAP)
  --pck-thres FLOAT         PCK radius as fraction of GT bbox diagonal (keypoints only)
  --strict / --no-strict    Fail vs. guess when a prediction can't match a GT sample
  --export-json / --no-export-json
  --export-csv / --no-export-csv
  --warmup-samples N        Exclude first N samples from profiling aggregates
  --profiling / --no-profiling
                            Generate profiling_report.md (collection always happens)

Board:
  --board-host HOST         Override board.host
  --board-user USER         Override board.user

Execution:
  --keep-going              Continue to the next run after a failure
  --dry-run                 Validate config, print ssh/rsync commands, run nothing
  --verbose, -v             Echo remote commands and rsync output
  --debug                   Enable DRP-AI tensor debug (DEBUG=1) on host and board
  -h, --help
```

Boolean options come in `--x` / `--no-x` pairs, because most default to `true` in the
settings file and would otherwise be impossible to turn off from the command line.

Run overrides need `--run` to select exactly one entry; with several selected they are
ambiguous and rejected. Evaluation overrides apply to every selected run and require a mode
that includes evaluation.

**Exit codes**

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Configuration or usage error, raised before any board contact |
| `2` | Sync or ssh failure |
| `3` | Board-side job failure |
| `4` | Evaluation or profiling failure |
| `5` | One or more runs failed under `--keep-going` |

### 3.2 Common Invocations

```bash
# Everything in the config, both modes
python3 drpai.py

# Only look at model output on images
python3 drpai.py --mode detection

# Full report for one model
python3 drpai.py --run mediapipe_eval

# Several named runs
python3 drpai.py --run mediapipe_eval yolox_eval

# Sweep a threshold across every run
python3 drpai.py --mode evaluation --iou-thres 0.40

# Try a different model binary without editing the config
python3 drpai.py --run yolox_eval --model-path ../yolox_hand_v2

# Clean profiling numbers: no overlay rendering on the board
python3 drpai.py --no-visualize

# Keep going after a failure and report at the end
python3 drpai.py --keep-going

# What would it do?
python3 drpai.py --dry-run --verbose
```

---

## 4. Worked Examples

Each block is a `runs` entry. Add it to `settings.json` and select it with
`--run <name>`.

The following table shows the RZ/V2H-RDK model zoo repository that publishes each compiled
model. To use a model, clone its repository and replace `<path-to>` in `model_path` with
the directory that contains the clone. The MediaPipe example uses the copy of the MediaPipe
model that this repository bundles in `examples/mediapipe_hand_landmark/`, so it needs no
clone.

| Model | Source repository | Folder |
| --- | --- | --- |
| MediaPipe hand landmarks | [`rzv_pose_estimation`](https://github.com/renesas-rdk/rzv_pose_estimation) | `config/models/mediapipe_hand_landmark/` |
| HRNetV2 hand keypoints | [`rzv_pose_estimation`](https://github.com/renesas-rdk/rzv_pose_estimation) | `config/models/hrnetv2_hand_landmark/` |
| YOLOX hand detection | [`rzv_object_detection`](https://github.com/renesas-rdk/rzv_object_detection) | `config/models/yolox_hand/` |
| YOLOv8 rock-paper-scissors | [`rzv_object_detection`](https://github.com/renesas-rdk/rzv_object_detection) | `config/models/yolov8n_rps/` |
| YOLOv8 OBB soft objects | [`rzv_soft_objects_detection`](https://github.com/renesas-rdk/rzv_soft_objects_detection) | `config/models/yolov8n_obb_soft_objects/` |

**MediaPipe hand landmarks**: `keypoint_2d`

```jsonc
{
  "name": "mediapipe_eval",
  "model": "mediapipe",
  "model_path": "examples/mediapipe_hand_landmark/mp_handlandmark_fhd_crop",
  "detection": { "images": ["datasets_ground_truth/mediapipe_hand_keypoints/images/IMG_00000002.jpg"] },
  "evaluation": { "dataset": "datasets_ground_truth/mediapipe_hand_keypoints" }
}
```

**HRNetV2 hand keypoints**: `keypoint_2d`

```jsonc
{
  "name": "hrnetv2_eval",
  "model": "hrnetv2",
  "model_path": "<path-to>/rzv_pose_estimation/config/models/hrnetv2_hand_landmark",
  "evaluation": { "dataset": "datasets_ground_truth/hrnetv2_hand_keypoints" }
}
```

**YOLOX hand detection**: `detection`, tuned via `model_key`

```jsonc
{
  "name": "yolox_eval",
  "model": "yolox",
  "model_key": "yolox_hand",
  "model_path": "<path-to>/rzv_object_detection/config/models/yolox_hand",
  "evaluation": { "dataset": "datasets_ground_truth/yolox_hand_bbox" }
}
```

**YOLOv8 rock-paper-scissors**: `detection`, three classes

```jsonc
{
  "name": "yolov8_rps_eval",
  "model": "yolov8_detect",
  "model_key": "yolov8_rps",
  "model_path": "<path-to>/rzv_object_detection/config/models/yolov8n_rps",
  "evaluation": { "dataset": "datasets_ground_truth/yolov8_rps" }
}
```

**YOLOv8 OBB soft objects**: `obb_detection`

```jsonc
{
  "name": "yolov8_obb_eval",
  "model": "yolov8_obb",
  "model_key": "yolov8n_obb_soft_objects",
  "model_path": "<path-to>/rzv_soft_objects_detection/config/models/yolov8n_obb_soft_objects",
  "evaluation": { "dataset": "datasets_ground_truth/yolov8_obb_soft_objects" }
}
```

Keypoint models take no `model_key`: their tuning lives in the preprocess and postprocess
dataclasses in `drpai/models/`, not in the YAML.

---

## 5. Output

```text
reports/
├── summary.md                          cross-run comparison
└── <run_name>/
    ├── detection/                      output from detection mode
    │   ├── job.json                    manifest sent to the board
    │   ├── run_meta.json               git SHA, board identity, resolved settings
    │   ├── embedded_prediction_set.json  predictions + latency + profiling data
    │   ├── board_stderr.log            board-side stderr, verbatim
    │   └── visualizations/             overlays, with visualize
    └── evaluation/                     output from evaluation mode
        ├── job.json                    manifest sent to the board
        ├── run_meta.json               git SHA, board identity, resolved settings
        ├── embedded_prediction_set.json  predictions + latency + profiling data
        ├── evaluation_summary.md       always written in evaluation mode
        ├── evaluation_summary.json     with export_json
        ├── evaluation_per_sample.csv   with export_csv
        ├── profiling_report.md         with profiling
        ├── profiling_visualization.html  with profiling and visualize
        ├── board_stderr.log            board-side stderr, verbatim
        └── visualizations/             overlays, with visualize
```

Terminal output shows the evaluation and profiling tables as they are produced; the
Markdown files hold the same content.

`profiling_visualization.html` is self-contained inline CSS and SVG: no web server, no
JavaScript runtime, no network access.

Report contents are defined in [`CONTRACTS.md`](CONTRACTS.md): the prediction set in §4,
metric definitions in §5.

---

## 6. Model Tuning

`models_config.yaml` at the repository root holds per-model label maps and preprocess or
postprocess overrides. A run opts in with `model_key`.

```yaml
models:
  yolov8_rps:
    names:
      0: paper
      1: rock
      2: scissor
    postprocess:
      pre_nms_topk: 150
      max_detections: 20
```

- `names` becomes the label map when the run has no dataset-supplied one.
- `preprocess` and `postprocess` keys are applied to the model's config dataclasses.
- An unknown key is an error at load time, reported with the list of valid keys, so typos
  fail loudly.

Comment every non-obvious value with the reason it was chosen. A threshold with no
recorded rationale cannot be safely changed later.

Model-side `score_threshold` and evaluation-side `conf_thres` both filter predictions and
the higher value wins. Keep them aligned, or a change to one will appear to do nothing.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: mera` on the board | Non-interactive ssh does not activate the venv, so the MERA and TVM wheels are not on the Python path. | Set `board.venv` to the absolute environment path. |
| Exit 1, "run name must be a single path component" | `name` contains `/`, or is `.` or `..`. | Rename the run. Reports are always `reports/<name>/`. |
| Exit 1, model/dataset mismatch | `dataset_meta.target_model.model_name` differs from `run.model`. | Point the run at the matching dataset, or correct the dataset meta. |
| Exit 1, missing path | A `model_path`, `dataset` or image does not exist on the host. | Preflight lists the offending path. |
| Exit 2, connection refused or permission denied | Host, user or credentials wrong; `workspace` not writable. | Verify `ssh <user>@<host>` by hand first. |
| Exit 2, `sshpass: command not found` | `password_env` is set without `sshpass` installed. | `sudo apt install sshpass`, or switch to `ssh_key`. |
| Exit 3, worker exited during model load | Model path wrong on the board, or the deployment does not match the runtime. | Check `board_stderr.log`; confirm the model folder mirrored correctly. |
| Exit 4, "Cannot match prediction image to GT sample" | An image filename stem does not equal its `sample_id`. | Rename the image or the sample. Matching depends on this. |
| Empty detection results | Model-side `score_threshold` is higher than expected. | Compare it with `conf_thres`; the higher one wins. |
| Changing `iou_thres` does not move mAP | By design: mAP@0.50 is fixed at 0.50 and mAP@0.50:0.95 sweeps its own ladder. | Read precision, recall, F1 and mean IoU instead. |
| Exit 4, "must leave at least one measured sample" | `warmup_samples` ≥ the number of images. | Lower it, or use a larger dataset. |
| Profiling percentiles look implausible | Five-image datasets leave four measured samples after warmup; p95 is close to the maximum. | Treat percentiles as indicative until datasets grow. |

Add `--verbose` to see every remote command and the full rsync output, and `--dry-run` to
review the plan without contacting the board.

---

## 8. Standalone Tools

`drpai.py` covers the normal flow. The underlying tools remain individually runnable for
debugging.

**Score an existing prediction set**, no board involved:

```bash
python3 evaluation/python_evaluation_tool.py \
  --dataset datasets_ground_truth/mediapipe_hand_keypoints \
  --prediction-set reports/mediapipe_eval/embedded_prediction_set.json \
  --out reports/mediapipe_eval \
  --iou-thres 0.40 --export-json
```

**Profile a completed run:**

```bash
python3 profiling/python_profiling_tool.py --run-name mediapipe_eval --visualize
```

`--run-name` reads `reports/<name>/embedded_prediction_set.json` and requires
`evaluation_summary.md` in the same directory. Use `--input PATH` for a prediction set
outside the `reports/` hierarchy.

**Single image, directly on the board:**

```bash
python3 -m apps.drpai_demo.demo_app \
  --model mediapipe \
  --model_path ../mp_handlandmark_fhd_crop \
  --image ../test_image/hand_2.jpg
```

Writes `<image>_<model>_vis.<ext>` beside the input image.

**Board job by hand**, using a manifest from a previous run:

```bash
python3 -m apps.board_runner.run_job \
  --job ~/drpai_ws/.drpai_runs/mediapipe_eval/job.json \
  --out ~/drpai_ws/.drpai_runs/mediapipe_eval/out
```

---

## Related Documents

| Document | Contents |
| --- | --- |
| [`../README.md`](../README.md) | Project overview, environment setup, quick start. |
| [`CONTRACTS.md`](CONTRACTS.md) | Dataset formats, job manifest, prediction set, metric definitions, dataset preparation. |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Host/board split, components, measurement windows, exit codes. |
