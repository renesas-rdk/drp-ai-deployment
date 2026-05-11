# DRP-AI Deployment

This repository provides the DRP-AI Python API implementation and a sample application for deploying AI models using DRP-AI and TVM.

Supported DRP-AI Python models:

- YOLOv8 Detect
- YOLOv8 OBB
- YOLOX
- MediaPipe
- HRNetV2

## 1. Folder structure

```bash
├── drp-ai-deployment
│   ├── demo_app.py                       <---- Main application
│   ├── drpai/                            <---- DRP-AI Development Solution
│   │   ├── __init__.py
│   │   ├── drp_model.py
│   │   ├── model_registry.py
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── hrnetv2.py
│   │   │   ├── mediapipe.py
│   │   │   ├── yolov8_detect.py
│   │   │   ├── yolov8_obb.py
│   │   │   └── yolox.py
│   │   ├── runtime.py
│   │   └── types.py
│   └── README.md                         <--- This document
├── test_image/                           <--- Self-prepare test image
├── mera-2.5.1-cp38-cp38-linux_aarch64.whl                      <--- Wheel python package
├── mera2_runtime-2.5.1-cp38-cp38-linux_aarch64.whl             <--- Wheel python package
├── tvm-0.7.0.dev1602+g7c46cf6dc-cp38-cp38-linux_aarch64.whl    <--- Wheel python package
├── hrnetv2_hands_fhd_crop/               <--- Self-prepare AI model compile (HRNetV2)
├── mp_handlandmark_fhd_crop/             <--- Self-prepare AI model compile (MediaPipe)
├── yolov8n_onnx/                         <--- Self-prepare AI model compile (YOLOv8)
└── yolox_s_onnx/                         <--- Self-prepare AI model compile (YOLOX)
```

**Notes**

- Wheel packages for the Python runtime and TVM (whl files) are available from the Renesas repository:
  https://github.com/renesas-rz/rzv_drp-ai_tvm/tree/main/apps/python
- Compile AI models for the target runtime ahead of deployment (e.g. `hrnetv2_hands_fhd_crop`, `yolov8n_onnx`).

## 2. pyenv setup (RZV2H-RDK board)

TVM and the provided wheel packages are built for Python 3.8, while Ubuntu 24.04 uses Python 3.12 by default. We recommend using `pyenv` to install and manage Python 3.8 on the board.

If you already have Python 3.8 and `pyenv` installed, activate the environment:

```bash
source ~/.bashrc
pyenv local 3.8.18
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
pyenv install 3.8.18
```

4. Use Python 3.8 for a project:

```bash
mkdir myproject
cd myproject
pyenv local 3.8.18
```

5. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python --version
python3 -m pip install *.whl
pip install opencv-python
```

This keeps Python 3.8 isolated from the system Python.

## 3. AI Model demo app

The `demo_app.py` script demonstrates how to use the DRP-AI Python API. It supports quick switching between registered models via command-line arguments.

Common arguments:

- `--model` : Registered model name (e.g. `hrnetv2`, `yolov8`)
- `--model_path` : Path to the model's compiled deployment folder
- `--image` : Path to the verification image

Note: To enabled debug mode, using flag `DEBUG=1` in arugment to display more information about the inference result.

### 3.1 MediaPipe model

```bash
python3 demo_app.py --model mediapipe --model_path ../mp_handlandmark_fhd_crop --image ../test_image/hand_5.png
```

### 3.2 YOLOv8 Detection model

```bash
python3 demo_app.py --model yolov8_detect --model_path ../yolov8_rps --model_key yolov8_rps --image ../test_image/rps_game.jpg
```

### 3.3 YOLOv8 OBB model

```bash
python3 demo_app.py --model yolov8_obb --model_path ../yolov8n_onnx --image ../test_image/object_1.jpg
```

### 3.4 HRNetV2 model

```bash
python3 demo_app.py --model hrnetv2 --model_path ../hrnetv2_hands_fhd_crop --image ../test_image/hand_5.png
```

### 3.5 YOLOX model

```bash
python3 demo_app.py --model yolox --model_path ../yolox_hand_fhd_crop --model_key yolox_hand --image ../test_image/hand_5.png
```
