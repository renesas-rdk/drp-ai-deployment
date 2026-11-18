# DRP-AI Deployment

DRP-AI Deployment evaluates and profiles AI models compiled with DRP-AI TVM for the DRP-AI
accelerator of the Renesas RZ/V2H. For a compiled model, it answers two questions:

- Does the model produce correct results?
- Is the model fast and light enough for the target?

One command on the host PC runs the complete flow. The tool copies the code, the
compiled model, and the images to the RZ/V2H RDK board, runs the inference on the board,
copies the results back, and computes the accuracy and the profiling reports on the
host PC. The tool does not compile models.

Figure 1 shows the flow.

![Figure 1. Deployment flow over the host PC and the RZ/V2H RDK](docs/images/deployment_flow.svg)

## Documentation

The following documents describe the tool:

| Document | Read it to |
| --- | --- |
| This README | Set up the board and the host PC, and run the example model. |
| [User Guide](docs/USER_GUIDE.md) | Evaluate your own compiled models: settings, command line, reports, metrics, datasets, and troubleshooting. |
| [Adding a Model](docs/ADDING_A_MODEL.md) | Add a model type that the tool does not support. |

## Supported Models

The tool supports the following model types:

| Model name | Task | Description |
| --- | --- | --- |
| `mediapipe` | `keypoint_2d` | MediaPipe hand landmark |
| `hrnetv2` | `keypoint_2d` | HRNetV2 hand keypoints |
| `yolox` | `detection` | YOLOX hand detection |
| `yolov8_detect` | `detection` | YOLOv8 rock-paper-scissors gesture detection |
| `yolov8_obb` | `obb_detection` | YOLOv8 oriented bounding box (OBB) detection |

The DRP-AI TVM model compilation tutorials compile these models.

## Requirements

The host PC and the board need the following software:

| Item | Host PC | RZ/V2H RDK |
| --- | --- | --- |
| OS | Ubuntu 24.04 LTS | Ubuntu 24.04 |
| Python | 3.12 | 3.12 (system Python) |
| Python packages | PyYAML (`python3-yaml`). Optional: `pandas`, for tables in the terminal. | `mera`, `mera2_runtime`, and `tvm` wheels from [DRP-AI TVM v2.8.0-hotfix2](https://github.com/renesas-rz/rzv_drp-ai_tvm/tree/v2.8.0-hotfix2/how-to/python); `python3-opencv` 4.6.0, preinstalled on the RZ/V2H RDK Ubuntu image |
| Tools | `ssh`, `rsync`, and `sshpass` for password login | SSH server, `rsync`, `python3-venv` |

## Setup

### Set Up the RZ/V2H RDK

On Ubuntu 24.04, the system Python does not accept `pip` installations (PEP 668), so the MERA
and TVM wheels go into a virtual environment. The virtual environment also uses the OpenCV
4.6.0 package that is preinstalled on the RZ/V2H RDK Ubuntu image. The board needs internet
access while `pip` installs the wheel dependencies.

Run the following steps on the board:

1. Install the Python `venv` module and `rsync`:

   ```bash
   sudo apt update
   sudo apt install -y python3-venv rsync
   ```

2. Create the workspace and the virtual environment. Check that Python is 3.12 and OpenCV is
   4.6.0:

   ```bash
   mkdir -p ~/drpai_ws
   cd ~/drpai_ws
   python3 --version
   python3 -c "import cv2; print(cv2.__version__)"
   python3 -m venv --system-site-packages .venv
   source .venv/bin/activate
   ```

   The `--system-site-packages` option gives the virtual environment access to the
   preinstalled OpenCV package.

3. Download the MERA and TVM wheels:

   ```bash
   TVM_REF=v2.8.0-hotfix2
   BASE=https://raw.githubusercontent.com/renesas-rz/rzv_drp-ai_tvm/${TVM_REF}/how-to/python
   for whl in \
       mera-2.6.0-cp312-cp312-linux_aarch64.whl \
       mera2_runtime-2.6.0-cp312-cp312-linux_aarch64.whl \
       tvm-0.7.0.dev1619+g57142b014-cp312-cp312-linux_aarch64.whl; do
     curl -fL -o "$whl" "$BASE/$whl"
   done
   ```

4. Install the wheels into the virtual environment:

   ```bash
   pip install ./*.whl
   ```

The tool creates the rest of the workspace (the repository mirror, the model folders, and the
job directories) when it runs.

With the default setup, the workspace is `/home/ubuntu/drpai_ws` and the virtual environment is
`/home/ubuntu/drpai_ws/.venv`. The bundled `settings.json` uses these paths. If you use another
user or another path, change `board.workspace` and `board.venv` in `settings.json`.

### Set Up the Host PC

Run the following steps on the host PC:

1. Install the tools:

   ```bash
   sudo apt install -y rsync sshpass python3-yaml
   ```

2. Clone the repository:

   ```bash
   git clone https://github.com/renesas-rdk/drp-ai-deployment.git
   cd drp-ai-deployment
   ```

3. Check that you can log in to the board:

   ```bash
   ssh ubuntu@<board_ip>
   ```

4. Set up the login for the tool. The tool runs `ssh` and `rsync` several times for each run,
   so it cannot ask you for a password. Use one of the following methods:

   - Password login: the `settings.json` file in the repository reads the board password
     from the `BOARD_PASSWORD` environment variable. Export the variable in the terminal
     that runs the tool:

     ```bash
     export BOARD_PASSWORD=ubuntu
     ```

   - Key-based login: copy your public key to the board, and remove the `password_env` line
     from `settings.json`:

     ```bash
     ssh-copy-id ubuntu@<board_ip>
     ```

   Note: `password_env` holds the name of the environment variable, not the password. The
   default password of the `ubuntu` user on the RZ/V2H RDK is `ubuntu`; if you changed it,
   export your password instead.

## Quick Start

The repository includes a compiled MediaPipe hand landmark model in
`examples/mediapipe_hand_landmark/`. The bundled `settings.json` runs it against the
`mediapipe_hand_keypoints` dataset. Run it to check the setup before you evaluate your own
models:

1. Open `settings.json` and set `board.host` to the IP address of your board.

2. Run the tool from the repository root:

   ```bash
   python3 drpai.py
   ```

   The tool runs detection mode on one image and evaluation mode on the dataset, and prints the
   path of each report.

3. Open `reports/summary.md`. It lists each run of the invocation with its status and its main
   metrics.

4. Open `reports/mediapipe/evaluation/evaluation_summary.md`. The example gives a mean end-point
   error (EPE) of about 3.80 px and a percentage of correct keypoints (PCK) of about 0.91.
   `reports/mediapipe/evaluation/profiling_report.md` shows the latency, the CPU usage, and the
   memory usage.

To evaluate your own compiled models, add runs to `settings.json` as described in the
[User Guide](docs/USER_GUIDE.md#worked-examples).

## License

DRP-AI Deployment is licensed under the [GNU Affero General Public License v3.0](LICENSE).

The post-processing code in `drpai/models/` targets third-party models that have their own
licenses. See [drpai/models/LICENSE.md](drpai/models/LICENSE.md).

The compiled MediaPipe hand landmark model in `examples/mediapipe_hand_landmark/` is
distributed under the Apache License 2.0.
