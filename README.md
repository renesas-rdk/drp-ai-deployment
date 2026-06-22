# DRP-AI Deployment

This repository is provide shared DRP-AI Python libraries, embedded applications, and Host PC evaluation tooling.

## Documents

Each main functional folder owns its own `README.md`.
Use this root document as an index, then open each folder README for detailed usage.

## Folder hierarchy

```text
drp-ai-deployment/
├── README.md
├── apps/                            # Embedded/target board applications
│   ├── README.md
│   ├── drpai_demo/
│   │   ├── README.md
│   │   ├── __init__.py
│   │   ├── demo_app.py
│   │   ├── model_config_loader.py
│   │   ├── models_config.yaml
│   │   └── utility.py
│   └── embedded_inference_server/
│       ├── README.md
│       ├── inference_runner.py
│       ├── model_config_loader.py
│       ├── models_config.yaml
│       └── server_app.py
├── drpai/                           # Shared Python library (models/runtime abstractions)
│   └── README.md
├── evaluation/                      # Host PC evaluation tool
│   └── README.md
├── profiling/                       # Host PC model performance reports
│   └── README.md
└── datasets_ground_truth/           # Ground-truth datasets for evaluation
    └── README.md
```

## Main folders

- [`apps/README.md`](apps/README.md): app-level organization and app portfolio direction.
- [`apps/drpai_demo/README.md`](apps/drpai_demo/README.md): DRP-AI demo app usage and CLI examples.
- [`apps/embedded_inference_server/README.md`](apps/embedded_inference_server/README.md): embedded ROS2 inference node for Host PC evaluation.
- [`drpai/README.md`](drpai/README.md): shared `drpai` Python framework overview.
- [`evaluation/README.md`](evaluation/README.md): evaluation tool on Host PC.
- [`profiling/README.md`](profiling/README.md): Host PC latency, FPS, CPU, and memory profiling reports.
- [`datasets_ground_truth/README.md`](datasets_ground_truth/README.md): dataset contracts and task formats.

## Quick start

- Demo app: `python3 apps/drpai_demo/demo_app.py --help`
- Embedded inference app: `python3 apps/embedded_inference_server/server_app.py --help`
- Evaluation tool: `python3 evaluation/python_evaluation_tool.py --help`
- Profiling tool: `python3 profiling/python_profiling_tool.py --help`
