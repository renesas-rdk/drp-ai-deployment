# DRP-AI Deployment

This repository provides the DRP-AI Python API implementation and a sample application for deploying AI models using DRP-AI and TVM.

Supported built-in model implementations:

- YOLOv8 Detect
- YOLOv8 OBB
- YOLOX
- MediaPipe Hand Landmark
- HRNetV2

## 1. Folder structure

```bash
drp-ai-deployment/
├── drpai/                            <--- DRP-AI Python framework
│   ├── __init__.py
│   ├── debug.py
│   ├── drp_model.py
│   ├── model_registry.py
│   ├── ops.py
│   ├── preprocess.py
│   ├── regression.py
│   ├── runtime.py
│   ├── types.py
│   ├── utils.py
│   └── models/
│       ├── __init__.py
│       ├── hrnetv2.py
│       ├── mediapipe.py
│       ├── yolov8_detect.py
│       ├── yolov8_obb.py
│       └── yolox.py
├── demo_app.py                       <--- Demo application
├── model_config_loader.py            <--- YAML model-config loader
├── models_config.yaml                <--- Label-map/override profiles by model_key
├── utility.py                        <--- Visualization helper
└── README.md                         <--- This document
```

**Required files/folders outside this repository**

```bash
├── drp-ai-deployment/                    <--- This repository
├── test_image/                           <--- Input test images
├── mera-2.5.1-cp312-cp312-linux_aarch64.whl                      <--- Python wheel
├── mera2_runtime-2.5.1-cp312-cp312-linux_aarch64.whl             <--- Python wheel
├── tvm-0.7.0.dev1600+g638371a9c-cp312-cp312-linux_aarch64.whl    <--- Python wheel
├── hrnetv2_hands_fhd_crop/               <--- Compiled model folder (HRNetV2)
├── mp_handlandmark_fhd_crop/             <--- Compiled model folder (MediaPipe)
├── yolov8_rps/                           <--- Compiled model folder (YOLOv8 Detect)
├── yolov8n_obb_soft_objects/             <--- Compiled model folder (YOLOv8 OBB)
└── yolox_hand_fhd_crop/                  <--- Compiled model folder (YOLOX)
```

- Wheel packages for the Python runtime and TVM (whl files) are available from the Renesas repository:
  https://github.com/renesas-rz/rzv_drp-ai_tvm/tree/main/apps/python
- Compile AI models for the target runtime before deployment (for example: `hrnetv2_hands_fhd_crop`, `yolov8_rps`).

## 2. pyenv setup (RZV2H-RDK board)

On Ubuntu/Debian, based on PEP 668, the system Python environment is protected from direct `pip` installations to avoid breaking OS packages. It is recommended to use a virtual environment for installing Python packages.qqq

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

## 3. AI Model demo app

The `demo_app.py` script demonstrates how to use the DRP-AI Python API. It supports quick switching between registered models via command-line arguments.

Common arguments:

- `--model` (required): Registered model name. Valid values: `hrnetv2`, `mediapipe`, `yolov8_detect`, `yolov8_obb`, `yolox`
- `--model_path` (required): Path to the compiled model deployment folder
- `--image` (required): Path to the input image (`jpg`/`png`)
- `--model_key` (optional): Key in `models_config.yaml` for label names and preprocess/postprocess overrides
- `--models_config` (optional): Custom path to a models config YAML file (default: `drp-ai-deployment/models_config.yaml`)

Debug mode:
- Enable detailed tensor/debug logs by setting `DEBUG=1`.
- You can pass it as an environment variable (`DEBUG=1 python3 demo_app.py ...`) or as a CLI token (`python3 demo_app.py ... DEBUG=1`).

### 3.1 MediaPipe model

```bash
python3 demo_app.py --model mediapipe --model_path ../mp_handlandmark_fhd_crop --image ../test_image/hand_2.jpg
python3 demo_app.py --model mediapipe --model_path ../mp_handlandmark_fhd_crop --image ../test_image/hand_5.png
```

### 3.2 YOLOv8 Detection model

```bash
python3 demo_app.py --model yolov8_detect --model_path ../yolov8_rps --model_key yolov8_rps --image ../test_image/rps_game.jpg
python3 demo_app.py --model yolov8_detect --model_path ../yolov8_rps --model_key yolov8_rps --image ../test_image/paper_hand_test.jpg
```

### 3.3 YOLOv8 OBB model

```bash
python3 demo_app.py --model yolov8_obb --model_path ../yolov8n_obb_soft_objects --model_key yolov8n_obb_soft_objects --image ../test_image/test.png
```

### 3.4 HRNetV2 model

```bash
python3 demo_app.py --model hrnetv2 --model_path ../hrnetv2_hands_fhd_crop --image ../test_image/hand_2.jpg
python3 demo_app.py --model hrnetv2 --model_path ../hrnetv2_hands_fhd_crop --image ../test_image/hand_5.png
```

### 3.5 YOLOX model

```bash
python3 demo_app.py --model yolox --model_path ../yolox_hand_fhd_crop --model_key yolox_hand --image ../test_image/hand_2.jpg
python3 demo_app.py --model yolox --model_path ../yolox_hand_fhd_crop --model_key yolox_hand --image ../test_image/hand_5.png
```
