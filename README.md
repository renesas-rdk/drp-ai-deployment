# DRP-AI Deployment

Development and validation toolchain for AI models compiled to the Renesas RZ/V2H DRP-AI
accelerator. It answers two questions about a compiled model: **does it produce correct
results**, and **is it fast and light enough for the target**.

One command on the Host PC drives the whole flow — it ships code, model artifacts and
images to the board, runs inference there, pulls the results back, and scores and profiles
them locally.

```bash
python3 drpai.py
```

## Documentation

| Document | Read it for |
| --- | --- |
| [`docs/USAGE.md`](docs/USAGE.md) | `settings.json` reference, command-line reference, worked examples per model, output layout, troubleshooting. |
| [`docs/CONTRACTS.md`](docs/CONTRACTS.md) | Ground-truth dataset formats, job manifest, prediction set, profiling schema, metric definitions, dataset preparation. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Host/board split, component responsibilities, run lifecycle, measurement windows, exit codes. |
| [`docs/ADDING_A_MODEL.md`](docs/ADDING_A_MODEL.md) | Adding a custom model, `drpai/` utility reference, registration, a worked example, and bring-up. |

## Supported Models

| Model name | Task | Result type | Tuning key |
| --- | --- | --- | --- |
| `mediapipe` | `keypoint_2d` | `Keypoints` | - |
| `hrnetv2` | `keypoint_2d` | `Keypoints` | - |
| `yolox` | `detection` | `Detections` | `models_config.yaml` |
| `yolov8_detect` | `detection` | `Detections` | `models_config.yaml` |
| `yolov8_obb` | `obb_detection` | `OBBDetections` | `models_config.yaml` |

## Requirements

| | Host PC | RZ/V2H-RDK board |
| --- | --- | --- |
| OS | Ubuntu 24.04 LTS | Ubuntu 24.04 (embedded) |
| Python | 3.12.3 | 3.12.3 |
| Packages | none — standard library only | `mera`, `mera2_runtime`, `tvm` wheels from [DRP-AI TVM - How to install and run Python API](https://github.com/renesas-rz/rzv_drp-ai_tvm/tree/main/how-to/python); `opencv-python==4.10.0.84` |
| Tools | `ssh`, `rsync` | ssh server |

The Host PC needs no third-party Python packages: the orchestrator, the evaluation metrics
and the profiling reports are written against the standard library. Everything requiring
vendor runtimes stays on the board.

## Environment Setup

### Host PC

```bash
git clone https://partnergitlab.renesas.solutions/sst1/industrial/ws078/ai/drp-ai-deployment.git
cd drp-ai-deployment
```

Then create `settings.json` describing your board and models — see
[`docs/USAGE.md` §2](docs/USAGE.md#2-settings-file).

### RZ/V2H-RDK Board

Under PEP 668 the system Python is protected from direct `pip` installation, so the vendor
wheels go into a virtual environment.

If Python 3.12 and `pyenv` are already installed:

```bash
source ~/.bashrc
pyenv local 3.12.3
python -m venv .venv
source .venv/bin/activate
```

First-time setup:

```bash
# 1. Build dependencies
sudo apt update
sudo apt install -y build-essential curl git \
  libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
  libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
  libffi-dev liblzma-dev ca-certificates

# 2. pyenv
curl https://pyenv.run | bash
```

Add to `~/.bashrc`:

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
```

```bash
# 3. Python 3.12 and the environment
source ~/.bashrc
pyenv install 3.12.3
pyenv local 3.12.3
python -m venv .venv
source .venv/bin/activate

# 4. Vendor runtimes and imaging
python3 -m pip install ../*.whl          # mera, mera2_runtime, tvm
pip install opencv-python==4.10.0.84
```

Record the environment's absolute path as `board.venv` in `settings.json`. A
non-interactive ssh session does not read `~/.bashrc`, so `pyenv` shims are not on `PATH`
and the environment must be named explicitly.

### Board Workspace Layout

`board.workspace` is the destination for everything the tool sends:

```text
<workspace>/                       e.g. /home/ubuntu/drpai_ws
├── drp-ai-deployment/             mirrored repository
├── .venv-3.12.3/                  virtual environment
├── *.whl                          MERA / TVM wheels
├── mp_handlandmark_fhd_crop/      compiled model deployments
├── hrnetv2_hands_fhd_crop/
├── yolox_hand_fhd_crop/
├── yolov8_rps/
└── yolov8n_obb_soft_objects/
```

Only the virtual environment and the vendor wheels need to be prepared by hand. The
repository mirror, the model folders and the tool's work directory are created under the
workspace automatically.

Compiled model folders are produced off-line by the DRP-AI TVM toolchain; compilation is
out of scope for this tool. See [DRP-AI TVM](https://github.com/renesas-rz/rzv_drp-ai_tvm).

## Quick Start

```bash
# 1. Describe the board and models
vim settings.json

# 2. Check the plan without touching the board
python3 drpai.py --dry-run

# 3. Run detection, evaluation and profiling for every configured model
python3 drpai.py
```

Results land in `reports/<run_name>/detection/` and `reports/<run_name>/evaluation/`, with
a cross-run comparison at `reports/summary.md`.

Selecting less than everything:

```bash
python3 drpai.py --mode detection        # model output on images only
python3 drpai.py --mode evaluation       # accuracy and performance reports only
python3 drpai.py --run mediapipe_eval    # one configured run
python3 drpai.py --list                  # what is configured
```

## Repository Layout

```text
drp-ai-deployment/
├── drpai.py                  host entry point
├── settings.json             board and run configuration
├── models_config.yaml        per-model label maps and tuning
├── cli/                      host orchestrator
├── apps/
│   ├── board_runner/         board-side job execution
│   └── drpai_demo/           single-image debugging, run on the board
├── drpai/                    shared model framework, runtime and renderer
├── evaluation/               matching, metrics, report writers
├── profiling/                latency, CPU and memory reporting
├── datasets_ground_truth/    ground-truth datasets per model
├── scripts/                  dataset preparation
└── docs/                     usage, contracts, architecture
```
