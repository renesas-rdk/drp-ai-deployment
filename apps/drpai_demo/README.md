# DRP-AI Demo Application

This folder contains the runnable demo application for DRP-AI Python APIs.

## Folder structure

```text
apps/drpai_demo/
├── README.md
├── __init__.py
├── demo_app.py
├── model_config_loader.py
├── models_config.yaml
└── utility.py
```

Backward-compatible entrypoint at repository root:

- `demo_app.py` -> forwards to `apps.drpai_demo.demo_app`

## Required files/folders outside this repository

```text
<workspace>/
├── drp-ai-deployment/                    # This repository
├── test_image/                           # Input test images
├── mera-2.5.1-cp312-cp312-linux_aarch64.whl
├── mera2_runtime-2.5.1-cp312-cp312-linux_aarch64.whl
├── tvm-0.7.0.dev1600+g638371a9c-cp312-cp312-linux_aarch64.whl
├── hrnetv2_hands_fhd_crop/               # Compiled model folder
├── mp_handlandmark_fhd_crop/             # Compiled model folder
├── yolov8_rps/                           # Compiled model folder
├── yolov8n_obb_soft_objects/             # Compiled model folder
└── yolox_hand_fhd_crop/                  # Compiled model folder
```

- Wheel packages are available from Renesas:
  `https://github.com/renesas-rz/rzv_drp-ai_tvm/tree/main/apps/python`

## Environment setup (RZV2H-RDK board)

On Ubuntu/Debian, based on PEP 668, the system Python environment is protected from direct `pip` installations to avoid breaking OS packages. It is recommended to use a virtual environment for installing Python packages.

If you already have Python 3.12 and `pyenv` installed, activate the environment:

```bash
source ~/.bashrc
pyenv local 3.12.3
python -m venv .venv
source .venv/bin/activate
```

For a first-time setup, follow these steps:

1. Install build dependencies:

```bash
sudo apt update
sudo apt install -y build-essential curl git \
  libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
  libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
  libffi-dev liblzma-dev ca-certificates
```

2. Install `pyenv`:

```bash
curl https://pyenv.run | bash
```

Add the following to `~/.bashrc`:

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
```

Reload the shell:

```bash
source ~/.bashrc
```

3. Install Python 3.8:

```bash
pyenv install 3.12.3
```

4. Use Python 3.8 for a project:

```bash
pyenv local 3.12.3
```

5. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python --version
python3 -m pip install ../*.whl
pip install opencv-python==4.10.0.84
```

This keeps Python 3.12 isolated from the system OS package.

## CLI usage

Canonical command from repository root:

```bash
python3 -m apps.drpai_demo.demo_app --help
```

Backward-compatible command:

```bash
python3 demo_app.py --help
```

Common arguments:

- `--model` (required): `hrnetv2`, `mediapipe`, `yolov8_detect`, `yolov8_obb`, `yolox`
- `--model_path` (required): compiled model deployment folder
- `--image` (required): input image (`jpg`/`png`)
- `--model_key` (optional): key in `models_config.yaml`
- `--models_config` (optional): custom YAML path (default: `apps/drpai_demo/models_config.yaml`)

Debug mode:

- `DEBUG=1 python3 -m apps.drpai_demo.demo_app ...`
- `python3 -m apps.drpai_demo.demo_app ... DEBUG=1`

## Example runs

### MediaPipe

```bash
python3 -m apps.drpai_demo.demo_app --model mediapipe --model_path ../mp_handlandmark_fhd_crop --image ../test_image/hand_2.jpg
python3 -m apps.drpai_demo.demo_app --model mediapipe --model_path ../mp_handlandmark_fhd_crop --image ../test_image/hand_5.png
```

### YOLOv8 Detect

```bash
python3 -m apps.drpai_demo.demo_app --model yolov8_detect --model_path ../yolov8_rps --model_key yolov8_rps --image ../test_image/rps_game.jpg
python3 -m apps.drpai_demo.demo_app --model yolov8_detect --model_path ../yolov8_rps --model_key yolov8_rps --image ../test_image/paper_hand_test.jpg
```

### YOLOv8 OBB

```bash
python3 -m apps.drpai_demo.demo_app --model yolov8_obb --model_path ../yolov8n_obb_soft_objects --model_key yolov8n_obb_soft_objects --image ../test_image/test.png
```

### HRNetV2

```bash
python3 -m apps.drpai_demo.demo_app --model hrnetv2 --model_path ../hrnetv2_hands_fhd_crop --image ../test_image/hand_2.jpg
python3 -m apps.drpai_demo.demo_app --model hrnetv2 --model_path ../hrnetv2_hands_fhd_crop --image ../test_image/hand_5.png
```

### YOLOX

```bash
python3 -m apps.drpai_demo.demo_app --model yolox --model_path ../yolox_hand_fhd_crop --model_key yolox_hand --image ../test_image/hand_2.jpg
python3 -m apps.drpai_demo.demo_app --model yolox --model_path ../yolox_hand_fhd_crop --model_key yolox_hand --image ../test_image/hand_5.png
```
