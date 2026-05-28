# DRP-AI Python Library (`drpai`)

`drpai` is the shared Python framework for model lifecycle handling on DRP-AI deployments.

## Key responsibilities

- Base model lifecycle (`preprocess -> inference -> postprocess`)
- Runtime abstraction for MERA/TVM execution
- Model registry and factory for built-in model implementations
- Shared output types (`Detections`, `OBBDetections`, `Keypoints`)
- Shared preprocess/postprocess and geometric utility helpers

## Main modules

- `drp_model.py`: base model abstraction
- `runtime.py`: DRP-AI runtime wrapper
- `model_registry.py`: model registration and construction
- `models/`: built-in task/model implementations
- `types.py`: typed output containers
- `utils.py`, `preprocess.py`, `ops.py`, `regression.py`: common operations

Import from this package in apps and tools, for example:

```python
from drpai.model_registry import ModelRegistry
```
