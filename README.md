# DRP-AI Deployment

Development and validation toolchain for AI models compiled to the Renesas RZ/V2H DRP-AI
accelerator. It answers two questions about a compiled model: **does it produce correct
results**, and **is it fast and light enough for the target**.

One command on the Host PC drives the whole flow: it ships code, model artifacts and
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
| Python | 3.12 | 3.12 (system Python of Ubuntu 24.04) |
| Packages | none (standard library only) | `mera`, `mera2_runtime`, `tvm` wheels from [DRP-AI TVM `v2.8.0-hotfix2`, `how-to/python`](https://github.com/renesas-rz/rzv_drp-ai_tvm/tree/v2.8.0-hotfix2/how-to/python); `python3-opencv` 4.6.0 (preinstalled on the RDK Ubuntu image) |
| Tools | `ssh`, `rsync` | ssh server, `rsync`, `python3-venv` |

The Host PC needs no third-party Python packages: the orchestrator, the evaluation metrics
and the profiling reports are written against the standard library. Everything requiring
vendor runtimes stays on the board.

## Environment Setup

### Host PC

```bash
git clone https://github.com/renesas-rdk/drp-ai-deployment.git
cd drp-ai-deployment
```

The bundled `settings.json` logs in to the board with a password that it reads from the
`BOARD_PASSWORD` environment variable (`"password_env": "BOARD_PASSWORD"`). Install `sshpass`
and export the variable in the terminal that runs the tool:

```bash
sudo apt install -y sshpass
export BOARD_PASSWORD='<board_password>'
```

`password_env` holds the name of the variable, not the password. Do not put the `export` line
in `~/.bashrc` only: on Ubuntu, `~/.bashrc` returns early for non-interactive shells, so scripts
and IDE tasks do not see the variable. To use key-based login instead, run
`ssh-copy-id <user>@<board_ip>` and remove `password_env` from `settings.json`.

To describe your own board and models, see [`docs/USAGE.md` §2](docs/USAGE.md#2-settings-file).

### RZ/V2H-RDK Board

Under PEP 668 the system Python is protected from direct `pip` installation, so the vendor
wheels go into a virtual environment created from the system Python 3.12. The wheels are
built for CPython 3.12 (`cp312`) on `aarch64`, which matches the Python that Ubuntu 24.04
ships. The environment is created with `--system-site-packages` so that it uses the OpenCV 4.6.0
package (`python3-opencv`) preinstalled on the RDK Ubuntu image; OpenCV is not installed with
`pip`. The board needs internet access while `pip` resolves the wheel dependencies.

```bash
# 1. System packages: the venv module and the rsync receiver.
#    Skip any package that is already installed.
sudo apt update
sudo apt install -y python3-venv rsync

# 2. Workspace and virtual environment
mkdir -p ~/drpai_ws && cd ~/drpai_ws
python3 --version                     # must report Python 3.12.x
python3 -c "import cv2; print(cv2.__version__)"   # must report 4.6.0
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# 3. MERA and TVM wheels from DRP-AI TVM v2.8.0-hotfix2
TVM_REF=v2.8.0-hotfix2
BASE=https://raw.githubusercontent.com/renesas-rz/rzv_drp-ai_tvm/${TVM_REF}/how-to/python
for whl in \
    mera-2.6.0-cp312-cp312-linux_aarch64.whl \
    mera2_runtime-2.6.0-cp312-cp312-linux_aarch64.whl \
    tvm-0.7.0.dev1619+g57142b014-cp312-cp312-linux_aarch64.whl; do
  curl -fL -o "$whl" "$BASE/$whl"
done

# 4. Vendor runtimes
pip install ./*.whl
```

Record the environment's absolute path, for example `/home/ubuntu/drpai_ws/.venv`, as
`board.venv` in `settings.json`. A non-interactive ssh session does not run
`source .venv/bin/activate`, so the environment must be named explicitly.

### Board Workspace Layout

`board.workspace` is the destination for everything the tool sends:

```text
<workspace>/                       e.g. /home/ubuntu/drpai_ws
├── drp-ai-deployment/             mirrored repository
├── .venv/                         virtual environment
├── *.whl                          MERA / TVM wheels
├── mp_handlandmark_fhd_crop/      compiled model folders, one per configured model
└── <your_model>/
```

Only the virtual environment and the vendor wheels need to be prepared by hand. The
repository mirror, the model folders and the tool's work directory are created under the
workspace automatically.

Compiled model folders are produced off-line by the DRP-AI TVM toolchain; compilation is
out of scope for this tool. See [DRP-AI TVM](https://github.com/renesas-rz/rzv_drp-ai_tvm).

## Quick Start

`settings.json` runs the bundled MediaPipe Hand Landmark model,
[`examples/mediapipe_hand_landmark/`](examples/mediapipe_hand_landmark/), against its
ground-truth dataset. Run it to check the tool on your board before you add your own models.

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
python3 drpai.py --run mediapipe         # one configured run
python3 drpai.py --list                  # what is configured
```

## Repository Layout

```text
drp-ai-deployment/
├── drpai.py                  host entry point
├── settings.json             board and run configuration
├── LICENSE                   GNU AGPL v3.0
├── models_config.yaml        per-model label maps and tuning
├── cli/                      host orchestrator
├── apps/
│   ├── board_runner/         board-side job execution
│   └── drpai_demo/           single-image debugging, run on the board
├── drpai/                    shared model framework, runtime and renderer
├── evaluation/               matching, metrics, report writers
├── profiling/                latency, CPU and memory reporting
├── datasets_ground_truth/    ground-truth datasets per model
├── examples/                 bundled compiled example model
├── scripts/                  dataset preparation
└── docs/                     usage, contracts, architecture
```

## License

DRP-AI Deployment is licensed under the [GNU Affero General Public License v3.0](LICENSE).

The post-processing code in `drpai/models/` targets third-party models that have
their own licenses. See [drpai/models/LICENSE.md](drpai/models/LICENSE.md).
