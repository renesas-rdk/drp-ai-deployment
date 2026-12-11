# Adding a Model

This guide describes how to add a model that the DRP-AI Deployment tool does not support, so that
the tool measures the accuracy and the performance of the model on the RZ/V2H RDK. It is for a developer
who has compiled the model with RUHMI MPU DRP-AI3 v3.0.0. At the end, you have the evaluation report and
the profiling report of the model.

If the model is a new compiled version of a supported type, for example a YOLOX model trained on your own
data, you do not need this guide. Add a run with the supported `model` name, as described in
[Worked Examples](USER_GUIDE.md#worked-examples) of the User Guide.

The guide uses the YOLOX-S model of [How to convert yolox_onnx models](https://github.com/renesas/ruhmi-mpu-drp-ai3/blob/main/docs/model_list/how_to_convert/How_to_convert_yolox_onnx_models.md) of RUHMI MPU DRP-AI3 as the example.

For the shared utilities, the contracts in detail, and the debugging procedures, see the [Model Reference](MODEL_REFERENCE.md).

## Before You Start

The tool scores the following three tasks. The task of the model must be one of them. Start from the
existing model file of the same task:

| Task | Result type | Metrics | Start from |
| --- | --- | --- | --- |
| `detection` | `Detections` | Precision, recall, and mean average precision (mAP) | `drpai/models/yolox.py`, `drpai/models/yolov8_detect.py` |
| `obb_detection` | `OBBDetections` | The same metrics with oriented boxes (not available, see the note) | - |
| `keypoint_2d` | `Keypoints` | End-point error (EPE) and percentage of correct keypoints (PCK) | `drpai/models/hrnetv2.py` (heatmaps), `drpai/models/mediapipe.py` (coordinates) |

A model with another task, for example image classification, is not supported.

Note: Oriented bounding box (OBB) detection with the `OBBDetections` result type is not available.
It is not verified on hardware with RUHMI 3.0. You can use it with your own model, but correct
results are not guaranteed.

You need the following items:

- The compiled model folder of the DRP-AI Translator i8 (`prepost_*.yaml`, `addr_map.txt`,
  `data_in_list.txt`, `data_out_list.txt`, `weight.bin`, `drp_*`, `aimac_*`, `preprocess/`).
- The compile script and the compile command that produced the folder.
- Images with annotations for evaluation mode.

The following figure shows where the model file runs in a board job. The numbers in the figure are the
steps of this guide that edit each file:

![Model class in the board job, and the files that each step edits](images/adding_a_model_overview.svg)

## Step 1: Write the Model File

A model is one file in `drpai/models/`, for example `drpai/models/yolox_drpai.py`. The file contains one
model class that derives from `BaseModel`. The tool calls the three methods that this section describes,
and the model class inherits model loading, `inference()`, and `close()` from `BaseModel`.

### `__init__()`

```python
__init__(self, *, runtime=None, config=None, post_config=None, model_metadata=None) -> None
```

- Explanation
    - Calls `super().__init__()`. The registry creates the model with these keyword arguments.
- Arguments
    - `runtime`, `model_metadata`: Pass them to `super().__init__()`. `model_metadata` holds context
      values, such as the model key, and is read-only.
    - `config`, `post_config` (*Optional*): The configuration objects of the model. The registry always
      passes them, with the value `None` for a model without configuration classes, so accept them even
      if the model does not use them. To make values tunable from `models_config.yaml`, see
      [Configuration Classes](MODEL_REFERENCE.md#configuration-classes).
- Restrictions
    - The board runner sets `self.label_map` (class ID to name) after construction. The model does not
      need it to produce correct results.

### `preprocess()`

```python
preprocess(self, input_data: np.ndarray) -> np.ndarray
```

- Explanation
    - Converts one image into the input tensor of the compiled model, and stores the resize geometry on
      the instance for `postprocess()`.
- Arguments
    - `input_data` (*np.ndarray*): The image in height, width, channel (HWC) layout, `uint8`, RGB, values
      0 to 255, at the original size of the image file.
- Returns
    - *np.ndarray*: The tensor in the shape and the data type of the compiled model, for example
      (1, 3, 640, 640) `float32`.
- Restrictions
    - An instance processes one image at a time, because it stores per-image geometry.

### `postprocess()`

```python
postprocess(self, model_output: Any) -> Detections | OBBDetections | Keypoints
```

- Explanation
    - Decodes the output tensors into one result object.
- Arguments
    - `model_output` (*np.ndarray or list of np.ndarray*): The raw output tensors. A model with one output
      receives a bare `ndarray`, not a list. A model with more outputs receives a list in output order.
- Returns
    - *Detections, OBBDetections, or Keypoints*: Coordinates in pixels of the original image, clamped to
      the image bounds. No later component rescales them. All arrays in one result have the same length.
- Restrictions
    - When nothing is found, return a result with zero rows, not `None`. `None` stops the board job.

### YOLOX-S Example

The YOLOX-S model is converted and cut as described in [How to convert yolox_onnx models](https://github.com/renesas/ruhmi-mpu-drp-ai3/blob/main/docs/model_list/how_to_convert/How_to_convert_yolox_onnx_models.md), and
compiled with `tutorials/compile_onnx_model_quant.py` as follows. The normalization values make the
calibration input RGB with values 0 to 255:

```bash
python3 compile_onnx_model_quant.py ./yolox-s_cut.onnx \
    -o yolox_s_cut \
    -t $SDK -d $TRANSLATOR -c $QUANTIZER \
    --images /path/to/calibration_images \
    --norm_mean "[0,0,0]" \
    --norm_std "[0.0039215686,0.0039215686,0.0039215686]" \
    -s 1,3,640,640
```

The compiled model returns three tensors of shape (1, 85, 80, 80), (1, 85, 40, 40), and (1, 85, 20, 20).
Write the following code to `drpai/models/yolox_drpai.py`. The example also uses
[`demo_utils.py`](https://github.com/Megvii-BaseDetection/YOLOX/blob/0.3.0/yolox/utils/demo_utils.py) of YOLOX 0.3.0 in `drpai/models/` for the decoding and the NMS:

```python
"""
YOLOX-S COCO, compiled with RUHMI MPU DRP-AI3 v3.0.0 with the cut at the head concatenations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from ..drp_model import BaseModel
from ..types import Detections
from .demo_utils import demo_postprocess, multiclass_nms


class YOLOXDRPAIModel(BaseModel):
    def __init__(self, *, runtime=None, config=None, post_config=None, model_metadata=None):
        # The registry always passes config and post_config; this model has no configuration classes.
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)
        self._orig_size = (640, 640)

    def preprocess(self, input_data: Any) -> np.ndarray:
        self._orig_size = (input_data.shape[1], input_data.shape[0])  # saved for postprocess
        im = Image.fromarray(input_data)                # array in, no Image.open()
        im = im.resize((640,640),Image.BILINEAR)
        im_np = np.asarray(im)
        im_np = im_np.transpose(2,0,1)
        im_np = im_np.astype(np.float32)
        return np.ascontiguousarray(im_np[None])        # add batch dim, no tofile()

    def postprocess(self, model_output: Any) -> Detections:
        model_in_shape = (640, 640)
        # Three outputs in a list, (1, 85, H, W) each, no output_*.bin files
        outputs = [np.asarray(o, dtype=np.float32).reshape(1, o.shape[1], -1) for o in model_output]
        output = np.concatenate(outputs, 2)
        output = output.transpose(0,2,1)       # Transpose to (1, 8400, num_classes+5)

        # Run post-processing
        predictions = demo_postprocess(output[0], model_in_shape)
        boxes = predictions[:, :4]
        scores = predictions[:, 4:5] * predictions[:, 5:]

        # Center coordinates to x0y0 , x1y1
        boxes_xyxy = np.ones_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2]/2.
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3]/2.
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2]/2.
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3]/2.
        orig_w, orig_h = self._orig_size
        boxes_xyxy[:, [0, 2]] *= orig_w / model_in_shape[1]  # map to the original image, not the 640x640 copy
        boxes_xyxy[:, [1, 3]] *= orig_h / model_in_shape[0]
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, orig_w - 1)  # clamp to the image bounds
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, orig_h - 1)

        dets = multiclass_nms(boxes_xyxy, scores, nms_thr=0.45, score_thr=0.1)
        if dets is None:  # return an empty result, not None
            return Detections(boxes=np.zeros((0, 4), np.float32), scores=np.zeros((0,), np.float32), labels=np.zeros((0,), np.int64))
        final_boxes, final_scores, final_cls_inds = dets[:, :4], dets[:, 4], dets[:, 5]
        return Detections(boxes=final_boxes.astype(np.float32), scores=final_scores.astype(np.float32), labels=final_cls_inds.astype(np.int64))  # result object, no vis() or cv2.imwrite()
```

## Step 2: Declare the Model

The host checks the run before it contacts the board, and it does not import the model registry, so
that the host check needs no board runtime. Declare the model name in the following four files:

| File | Edit | Result if missing |
| --- | --- | --- |
| `drpai/models/__init__.py` | Import the class and register it. | The board job fails with `KeyError: "Model 'yolox_drpai' is not registered"` (exit code `3`). |
| `apps/board_runner/task_map.py` | Add the model to `MODEL_TO_TASK`. | The detection-mode run stops on the host with a traceback that ends with `ValueError: Unsupported model: yolox_drpai` (exit code `1`). |
| `cli/config.py` | Add the model to `VALID_MODELS`. | The host fails with `unsupported model 'yolox_drpai'` (exit code `1`). |
| `models_config.yaml` | Add an entry with `names`. | With `model_key` in the run, the host stops with `Model key 'yolox_s_drpai_coco' not found in ...` (exit code `1`). Without `model_key`, the model runs with the configuration defaults and no label map. |

Add the registration to `drpai/models/__init__.py`, before the other `register_model()` calls:

```python
from .yolox_drpai import YOLOXDRPAIModel

ModelRegistry.register_model("yolox_drpai", YOLOXDRPAIModel)
```

Add `"yolox_drpai": "detection",` to `MODEL_TO_TASK` in `apps/board_runner/task_map.py`:

```python
MODEL_TO_TASK = {
  ...
  "yolox_drpai": "detection",
}
```

Add `"yolox_drpai"` to `VALID_MODELS` in `cli/config.py`:

```python
VALID_MODELS = {..., "yolox_drpai"}
```

Add an entry to `models_config.yaml`. The entry key is the `model_key` of the run, and `names` maps each
class ID to a name:

```yaml
models:
  yolox_s_drpai_coco:
    names:
      0: person
      1: bicycle
      # ... one line per class, 80 classes for COCO
```

`models_config.yaml` must be inside the repository, because the host copies the repository to the board.

## Step 3: Add a Dataset and a Run

Create the ground-truth dataset. The following example creates a dataset for the YOLOX-S model:

```bash
python3 scripts/prepare_ground_truth_dataset.py \
  --format coco --task detection \
  --dataset-name coco_val_yolox_drpai \
  --images /path/to/val2017 \
  --annotations /path/to/instances_val2017.json \
  --classes /path/to/coco_classes.txt \
  --model-name yolox_drpai \
  --random-images 100
```
For the other options, see [Ground-Truth Datasets](USER_GUIDE.md#ground-truth-datasets) of the User Guide.

Add a run to `settings.json`. Set `--model-name` to the `model` of the run, because the host checks that they match.

```json
{
  "name": "yolox_s_drpai_eval",
  "model": "yolox_drpai",
  "model_key": "yolox_s_drpai_coco",
  "model_path": "/path/to/yolox_s_cut",
  "detection": { "images": ["/path/to/val2017/000000002261.jpg"] },
  "evaluation": { "dataset": "datasets_ground_truth/coco_val_yolox_drpai" }
}
```


## Step 4: Run and Verify

Run the following steps in order. Each step finds one kind of fault:

1. Check the host declarations on the host PC. The command prints `True detection`:

   ```bash
   python3 -c "from cli.config import VALID_MODELS; from apps.board_runner.task_map import task_for_model; print('yolox_drpai' in VALID_MODELS, task_for_model('yolox_drpai'))"
   ```

2. On the host PC, run detection mode with one image. The tool runs the job on the board. If
   the board job fails, read
   `reports/yolox_s_drpai_eval/detection/board_stderr.log`:

   ```bash
   python3 drpai.py --run yolox_s_drpai_eval --mode detection
   ```

3. On the host PC, open the overlay in `reports/yolox_s_drpai_eval/detection/visualizations/`. The boxes lie on the objects, at
   the original image size. A wrong mapping and a wrong threshold both give low accuracy, and only the
   overlay separates them, so check it before you change a threshold.
4. On the host PC, run evaluation mode, and read `evaluation_summary.md` and `profiling_report.md` in
   `reports/yolox_s_drpai_eval/evaluation/`:

   ```bash
   python3 drpai.py --run yolox_s_drpai_eval --mode evaluation
   ```

The YOLOX-S model of this guide gives the following results on 100 random COCO val2017 images:

| Precision | Recall | mAP at 0.50 | mAP at 0.50:0.95 | Preprocess, inference, postprocess (mean) | FPS |
| --- | --- | --- | --- | --- | --- |
| 0.651 | 0.438 | 0.467 | 0.335 | 51.5 ms, 25.8 ms, 48.3 ms | 7.96 |

If the results are wrong, trace the tensors on the board. See
[Trace Tensors on the Board](MODEL_REFERENCE.md#trace-tensors-on-the-board). To find the number, the
shape, and the score domain of the outputs before you run on the board, see
[Check Outputs Without the Board](MODEL_REFERENCE.md#check-outputs-without-the-board).

## Troubleshooting

For a missing declaration, see the table in [Step 2](#step-2-declare-the-model). The following table lists
the other failures that are specific to a new model:

| Symptom | Cause |
| --- | --- |
| `dataset target model ... does not match run model 'yolox_drpai'` (exit code `1`) | The dataset names another model. Create it with `--model-name yolox_drpai`, or edit `target_model.model_name` in `dataset_meta.json`. |
| `YOLOX expects list/tuple outputs with multi-scale tensors [1,C,H,W]` in `board_stderr.log` (exit code `3`) | The run uses the built-in `yolox` model, and the model is compiled without the cut and returns one (1, 8400, 85) tensor. Cut the ONNX model at the three head concatenations, as described in [YOLOX-S Example](#yolox-s-example), and compile it again. |
| `Model 'yolox_drpai' does not expose a 'postprocess' config object` in `board_stderr.log` | The model entry in `models_config.yaml` has `preprocess:` or `postprocess:` keys, but the model has no configuration classes. Keep only `names`, or add the classes as described in [Configuration Classes](MODEL_REFERENCE.md#configuration-classes). |
| `AttributeError` on the output in `postprocess()` | The model has one output and receives an `ndarray`, but the code expects a list. |
| Boxes have the right shape but are small or offset in the image | The coordinates are in model input space, or a direct resize is mapped with `map_coordinates_to_original()`. |
| The boxes lie on the objects, but the accuracy is low for some classes only | The class IDs of the dataset do not match the model. For COCO, create the dataset with `--classes`. |
| The tensors look reasonable but the accuracy is close to zero | The preprocessing differs from the compile-time value, most often the scale or the channel order. |
| `NativeBuildError: building libdrpai_shim-....so failed` with `bad value 'cortex-a55' for '-mtune=' switch` on the host PC | A script loaded a model with `DRPAIRuntime` on the host PC. The native runtime builds and runs only on the board. |
| `TypeError: int() argument must be ... not 'NoneType'` in `_draw_label()` in `board_stderr.log` | A box lies partly outside the image. Clamp the coordinates to the image bounds in `postprocess()`. |
| Every cell is detected, or none is | Logits are treated as probabilities, or the other way round. |
| Empty prediction (exit code `4`) for a keypoint model | `postprocess()` returns an empty `Keypoints` result. |
| A change to `score_threshold` has no effect | `conf_thres` of the run is higher and applies. |
