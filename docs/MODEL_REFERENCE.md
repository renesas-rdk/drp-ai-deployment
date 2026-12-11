# Model Reference

This reference describes the contracts, the shared utilities, and the debugging procedures for a model type
in the DRP-AI Deployment tool. It supports [Adding a Model](ADDING_A_MODEL.md), which gives the procedure.
Look up an entry when the procedure names it; the file is not meant to be read from start to end.

- [API List](#api-list)
- [Model Class Contract](#model-class-contract)
- [Preprocessing](#preprocessing)
- [Postprocessing](#postprocessing)
- [Result Payload Format](#result-payload-format)
- [Declaration Points](#declaration-points)
- [Check Outputs Without the Board](#check-outputs-without-the-board)
- [Trace Tensors on the Board](#trace-tensors-on-the-board)
- [Files](#files)
- [API Entries](#api-entries)

## API List

The following table lists the classes and the functions that a model file uses:

| Module | Class or function | Category | Description |
| --- | --- | --- | --- |
| `drpai.drp_model` | [`BaseModel`](#class-members) | Base class | Base class of every model. Loads the compiled folder and runs `inference()`. See [Class Members](#class-members). |
| `drpai.types` | [`Detections`](#detections) | Result type | Axis-aligned boxes, scores, and labels. |
| `drpai.types` | [`OBBDetections`](#obbdetections) | Result type | Oriented boxes as centers, sizes, and angles. |
| `drpai.types` | [`Keypoints`](#keypoints) | Result type | Keypoint coordinates with optional scores. |
| `drpai.preprocess` | [`LetterboxResult`](#letterboxresult) | Data class | Padded image and geometry of a letterbox resize. |
| `drpai.preprocess` | [`ensure_numpy_array()`](#ensure_numpy_array) | Check | Checks the input type. |
| `drpai.preprocess` | [`infer_hw()`](#infer_hw) | Check | Returns the height and the width for any layout. |
| `drpai.preprocess` | [`validate_input_size()`](#validate_input_size) | Check | Compares the image size with the model input size. |
| `drpai.preprocess` | [`letterbox_resize()`](#letterbox_resize) | Resize | Resizes with the aspect ratio kept, then pads. |
| `drpai.preprocess` | [`direct_resize_if_needed()`](#direct_resize_if_needed) | Resize | Resizes without keeping the aspect ratio. |
| `drpai.preprocess` | [`build_letterbox_transform()`](#build_letterbox_transform) | Transform | Stores the geometry for the inverse mapping. |
| `drpai.preprocess` | [`format_image_for_model()`](#format_image_for_model) | Layout | Applies the color order, the scale, the layout, and the batch dimension in one pass. |
| `drpai.preprocess` | [`convert_to_chw_if_needed()`](#convert_to_chw_if_needed) | Layout | Transposes to channel-first layout. |
| `drpai.preprocess` | [`add_batch_dim_if_needed()`](#add_batch_dim_if_needed) | Layout | Adds a batch axis. |
| `drpai.ops` | [`sigmoid()`](#sigmoid) | Activation | Logistic sigmoid, with optional input clipping. |
| `drpai.ops` | [`softmax()`](#softmax) | Activation | Numerically stable softmax along one axis. |
| `drpai.ops` | [`probability_to_logit_threshold()`](#probability_to_logit_threshold) | Threshold | Converts a probability threshold into a logit threshold. |
| `drpai.ops` | [`score_threshold_with_mode()`](#score_threshold_with_mode) | Threshold | Applies a threshold in the probability, the logit, or the detected domain. |
| `drpai.ops` | [`nms_xyxy()`](#nms_xyxy) | Suppression | Non-maximum suppression (NMS) across all classes. |
| `drpai.ops` | [`batched_nms_xyxy()`](#batched_nms_xyxy) | Suppression | NMS per class. |
| `drpai.ops` | [`filter_boxes_min_size()`](#filter_boxes_min_size) | Cleanup | Removes boxes below a minimum size. |
| `drpai.ops` | [`clip_boxes_xyxy()`](#clip_boxes_xyxy) | Cleanup | Clamps boxes to the image bounds. |
| `drpai.utils` | [`TransformParams`](#transformparams) | Data class | Preprocessing geometry for the inverse mapping. |
| `drpai.utils` | [`map_coordinates_to_original()`](#map_coordinates_to_original) | Mapping | Maps model input coordinates to the original image. |
| `drpai.debug` | [`log_tensor_debug()`](#log_tensor_debug) | Debug | Prints a tensor summary when tracing is enabled. |
| `drpai.debug` | [`log_debug_message()`](#log_debug_message) | Debug | Prints one message when tracing is enabled. |
| `drpai.debug` | [`is_debug_enabled()`](#is_debug_enabled) | Debug | Returns whether tracing is enabled. |
| `drpai.debug` | [`set_debug_enabled()`](#set_debug_enabled) | Debug | Enables or disables tracing at run time. |

## Model Class Contract

### Class Members

The following table lists the members of the model class and shows which members you write:

| Member | Required | Description |
| --- | --- | --- |
| `postprocess(model_output)` | Yes | The only abstract method. Returns one of the three result types. |
| `preprocess(input_data)` | Yes in practice | The inherited implementation returns the input unchanged, which matches no compiled model. |
| `__init__()` | Yes | Accepts the keyword arguments that the registry passes. See [Step 1](ADDING_A_MODEL.md#step-1-write-the-model-file) of Adding a Model and [Configuration Classes](#configuration-classes). |
| `inference(model_input)` | No | The inherited implementation calls `DRPAIRuntime.infer()`. Override it only for a model that needs more than one pass; the profiling reports the whole override as the inference latency. |
| `load()` | No | Override it only when the model needs resources beyond the compiled folder, and call `super().load(...)` from the override. |
| `close()` | No | Do not override it. The inherited implementation releases the DRP-AI runtime. |
| `run(input_data)` | No | Runs the three stages for the demo app. The board runner does not call it. |
| `get_shape_info()` | No | Returns `self._shape_info`. No part of the run flow uses it. |

### Configuration Classes

Configuration classes are optional. Add them when a value of the model, such as the input size or a
threshold, must be tunable from `models_config.yaml` without a code change. A model has up to two
configuration classes: one for the preprocessing values and one for the decoding values. Each field of the
class becomes a key under `preprocess:` or `postprocess:` of the model entry:

```python
# ... MyModelPreprocessConfig has the same form, with fields such as input_size and scale.
@dataclass
class MyModelPostprocessConfig:
    # Matches conf_thres of the evaluation, so that a change to either value has an effect.
    score_threshold: float = 0.25
    iou_threshold: float = 0.45


class MyModel(BaseModel):
    def __init__(self, *, runtime=None, config=None, post_config=None, model_metadata=None):
        self.config = config or MyModelPreprocessConfig()
        self.post_config = post_config or MyModelPostprocessConfig()
        super().__init__(preprocessor=None, postprocessor=None, runtime=runtime, model_metadata=model_metadata)


ModelRegistry.register_model(
    "my_model",
    MyModel,
    preprocess_config_cls=MyModelPreprocessConfig,
    postprocess_config_cls=MyModelPostprocessConfig,
)
```

```yaml
models:
  my_model_thing_detector:
    names:
      0: thing
    postprocess:
      score_threshold: 0.30
```

Follow these rules:

- Register the classes with `preprocess_config_cls` and `postprocess_config_cls`. The registry then
  creates a default instance of each class and passes it to `__init__()` as `config` and `post_config`.
- Store the objects as `self.config` and `self.post_config`. The board runner applies the overrides to the
  objects with these names. A model that uses other names receives no overrides, and no error is
  reported.
- The board runner applies the overrides after `__init__()` returns, so read the values in `preprocess()`
  and `postprocess()`, not in `__init__()`.
- Do not declare the classes with `frozen=True`, because the overrides use `setattr()`.
- Give every field a default that is correct for the model as compiled, so that a run without a tuning
  entry works. Use `Optional` with a default of `None` for a value that means disabled or automatic. The
  YAML value `null` maps to it.
- Write a comment with the reason for every threshold whose value is not obvious.
- The board runner rejects a key that is not a field. The error `Unknown postprocess override key(s)`
  lists the valid fields.
- A model without configuration classes accepts only `names` in its entry. A `preprocess:` or
  `postprocess:` key stops the board job with `Model '<name>' does not expose a 'postprocess' config
  object`.

### Input Contract

The board runner reads each image with Pillow, converts it to RGB, and passes it to
`preprocess()` as a numpy array with the following properties:

| Property | Value |
| --- | --- |
| Layout | Height, width, channel (HWC) |
| Data type | `uint8` |
| Color order | RGB |
| Size | The original size of the image file |
| Value range | 0 to 255 |

Call `ensure_numpy_array()` at the start of `preprocess()`. The inherited input check of
`BaseModel` runs only in `run()`, which the board runner does not call.

`preprocess()` returns the tensor in the layout and the data type of the compiled model.
`format_image_for_model()` applies the color swap, the conversion to `float32`, the scaling,
the transpose to channel-first layout, and the batch dimension in one pass. Use it instead of a
chain of `astype()`, `transpose()`, and multiplications, because `preprocess()` runs inside the
measured latency window, where every intermediate copy adds time.
### Empty Results

When the model detects nothing, return a result with zero rows, not `None`:

```python
return Detections(
    boxes=np.zeros((0, 4), dtype=np.float32),
    scores=np.zeros((0,), dtype=np.float32),
    labels=np.zeros((0,), dtype=np.int64),
)
```

The tool handles the empty result as follows:

- An empty `Detections` or `OBBDetections` result is valid. The evaluation counts the
  ground-truth objects of the image as false negatives.
- An empty `Keypoints` result stops the evaluation with `Empty prediction` (exit code `4`).
- `None` stops the board job (exit code `3`), because the payload serializer cannot convert it.
## Preprocessing

### Resize Strategy

The resize strategy decides how `postprocess()` maps the coordinates back:

| Strategy | Utility | Use when | Coordinate mapping |
| --- | --- | --- | --- |
| Letterbox: keeps the aspect ratio and pads | `letterbox_resize()` | The model is a detector, or training kept the aspect ratio. | `map_coordinates_to_original()` with `TransformParams`. |
| Direct resize: ignores the aspect ratio | `direct_resize_if_needed()` | Calibration used stretched images. The keypoint models in this repository use it. | Manual, with separate horizontal and vertical ratios. |

Use letterbox resizing unless the calibration used stretched input.
### Recording the Transform

`postprocess()` receives only the output tensors. It cannot recover the original image size or
the padding that `preprocess()` added, so `preprocess()` stores them on the instance.

For letterbox resizing, convert the `letterbox_resize()` result into a `TransformParams` object
with `build_letterbox_transform()`:

```python
lb = letterbox_resize(image, (target_h, target_w), pad_value=self.config.pad_value)
self._transform = build_letterbox_transform(orig_w, orig_h, scale=lb.scale, left=lb.left, top=lb.top)
```

For direct resizing, store the original height and width.

Because the instance holds per-image state, a model instance processes one image at a time.
Do not share an instance between concurrent calls.
### Data Flow

The following diagram shows the data through both stages for the YOLOX model of the
repository: a 640 x 640 input and three output maps with strides 8, 16,
and 32:

![Data flow and tensor shapes through preprocess, inference, and postprocess](images/adding_a_model_data_flow.svg)

The order of the stages has two effects:

- Thresholding comes before box decoding, so the decoding work depends on the number of kept
  candidates, not on the full output size.
- Non-maximum suppression (NMS) comes before coordinate mapping, so fewer boxes are mapped.
  The intersection over union (IoU) is the same in both coordinate spaces, because the
  letterbox mapping is a uniform scale and offset.
## Postprocessing

### Decoding Sequence

Write `postprocess()` in the following order:

| Step | Action | Utilities |
| --- | --- | --- |
| 1 | Interpret the tensors: reshape, split, or transpose them, and check the shapes. | - |
| 2 | Convert the scores to probabilities if necessary, and apply the score threshold. | `sigmoid()`, `softmax()`, `score_threshold_with_mode()` |
| 3 | Decode the boxes of the kept candidates to xyxy in model input pixels. | - |
| 4 | Remove boxes that are too small. | `filter_boxes_min_size()` |
| 5 | Apply NMS. | `batched_nms_xyxy()`, `nms_xyxy()` |
| 6 | Map the coordinates to the original image. | `map_coordinates_to_original()` |
| 7 | Clamp to the image bounds, if step 6 did not. | `clip_boxes_xyxy()` |
| 8 | Limit the count and create the result object. | `Detections`, `OBBDetections`, `Keypoints` |

Whether a compiled model outputs probabilities or logits depends on where the activation ends up
during compilation. If you do not know, use `score_threshold_with_mode()` with `mode=2`, which
detects the domain. Check also that every score channel carries a signal: in the
YOLOX hand model of the repository, the objectness channel of the compiled model is weak for some
images.

Add `log_tensor_debug()` calls at each step while you write the method. The calls print nothing
unless debug output is enabled, and the trace is the only view into a numerical fault on the
board.
### Mapping Coordinates to the Original Image

The `preprocessed_roi_scale` field of `TransformParams` is one scale for both axes, and
`map_coordinates_to_original()` divides both axes by it. The mapping depends on the resize
strategy:

| Resize strategy | Mapping |
| --- | --- |
| Letterbox | Call `map_coordinates_to_original()` with the `TransformParams` from `preprocess()`. The function removes the padding, undoes the scale, and clamps to the image bounds. |
| Direct resize | Multiply the horizontal coordinates by `orig_w / in_w` and the vertical coordinates by `orig_h / in_h`, then clamp with `clip_boxes_xyxy()`. `TransformParams` cannot describe this transform. See `drpai/models/hrnetv2.py`. |

Map the corner points, not a center point and a size. Scaling only the width and the height is
correct only while the padding is symmetric:

```python
x1m, y1m = map_coordinates_to_original(boxes[:, 0], boxes[:, 1], self._transform)
x2m, y2m = map_coordinates_to_original(boxes[:, 2], boxes[:, 3], self._transform)
mapped = np.stack([x1m, y1m, x2m, y2m], axis=1).astype(np.float32)
```
## Result Payload Format

The board runner converts the result object into the `result` field of each prediction in
`embedded_prediction_set.json` (`result_to_payload()` in
`apps/board_runner/inference_runner.py`). The evaluation reads the following formats.

`Detections`:

```json
{
  "boxes_xyxy": [[50.0, 25.2, 135.1, 223.0]],
  "scores": [0.72],
  "labels": [0]
}
```

`OBBDetections`:

```json
{
  "centers_xy": [[320.5, 210.0]],
  "sizes_wh": [[80.0, 40.0]],
  "angles_deg": [37.5],
  "scores": [0.88],
  "labels": [0]
}
```

`Keypoints`, with one instance of K points (two points shown):

```json
{
  "keypoints_xy": [[[101.2, 180.4], [96.7, 151.0]]],
  "scores": [[0.94, 0.91]]
}
```

All coordinates are absolute pixels in the original image. `Keypoints.scores` can be `null`, a
flat list, or a list per instance.
## Declaration Points

The host checks the settings file before it contacts the board, and it does not import the
registry, so that the host check needs no board runtime. The model name is therefore declared in more than one file. Step 2 of
[Adding a Model](ADDING_A_MODEL.md#step-2-declare-the-model) lists the four required declarations. One more
declaration is optional: add the model to `MODEL_TASK_MAP` in `apps/drpai_demo/utility.py` for the demo
application. It has no effect on the tool, because `draw_result()` selects the renderer by the result type.

Registration runs at import time: `drpai/__init__.py` imports `drpai.models`, whose
`__init__.py` calls `register_model()`. Registering a name twice raises `KeyError`.

## Check Outputs Without the Board

The compiled folder holds the reference outputs that the compiler calculated for its own test input:
`interpreter_out/ref_result_<n>_fp16.bin`, one float16 file per output, in output order. Read them on the
host PC to find the number of outputs, their sizes, and their value range before you write
`postprocess()`:

```python
import numpy as np
from pathlib import Path

for path in sorted(Path("yolox_onnx/interpreter_out").glob("ref_result_*_fp16.bin")):
    values = np.fromfile(path, dtype=np.float16).astype(np.float32)
    print(path.name, values.size, values.min(), values.max())
```

Divide each size by the expected channel count to confirm the shape, for example 714000 / 85 = 8400 for
the YOLOX-S model of `how-to/python`, which has one output of shape (1, 8400, 85). Negative values in a
score channel show that the scores are logits, so `postprocess()` applies the sigmoid. The test input of
these files is random data, so the outputs contain no real detections: use them for the shapes and the
score domain, not to check the decoding.

## Trace Tensors on the Board

Run these checks on the board, from `<workspace>/drp-ai-deployment` with the virtual environment
activated.

If the board job fails with a registry error, list the registered models:

```bash
python3 -c "from drpai import ModelRegistry; print(ModelRegistry.list_models())"
```

The list contains the new model name.

If the results are wrong, trace the tensors. The tool keeps only the standard error output of the board
job, so the trace that `--debug` prints is not shown on the host PC. Run the job of the
detection run again by hand:

```bash
DEBUG=1 python3 -m apps.board_runner.run_job \
  --job ../.drpai_runs/<run>_detection/job.json --out /tmp/<run>_out
```

Every `log_tensor_debug()` call prints a line that starts with `drpai.debug:<model>:<task>:<name>`. Each
line appears once per image. The warmup runs on only the first image, so the lines of the first image
appear three times: two warmup passes and one measured pass.

A wrong coordinate mapping and an unsuitable threshold both show as low accuracy, and only the overlay
separates them. Check the overlay before you change a threshold. The following figure shows the
verification sequence and the corrective action for each failure:

![Verification flow with the corrective action for each failure](images/adding_a_model_verification.svg)

## Files

The following table lists the files that you read or change when you add a model:

| File | Role |
| --- | --- |
| `drpai/drp_model.py` | `BaseModel`, the base class of every model. |
| `drpai/models/<your_model>.py` | Your model class and its two configuration classes. |
| `drpai/models/__init__.py` | Model registration. |
| `drpai/model_registry.py` | `ModelRegistry`. |
| `drpai/runtime.py` | `DRPAIRuntime`, the runtime for RUHMI 3.0 model folders. It shapes the outputs from `prepost_*.yaml`. |
| `drpai/model_dir.py` | Model folder validation and the `prepost_*.yaml` parser, shared by the host preflight and the board runtime. |
| `drpai/native/` | The vendored `DrpAiRuntimeWrapper` of RUHMI 3.0, the `extern "C"` shim, the ctypes binding, and the board build of the shim. |
| `drpai/types.py` | The result types. |
| `drpai/preprocess.py` | Preprocessing utilities. |
| `drpai/ops.py` | Activation, threshold, and suppression utilities. |
| `drpai/utils.py` | `TransformParams` and `map_coordinates_to_original()`. |
| `drpai/debug.py` | Tensor tracing. |
| `apps/board_runner/task_map.py` | `MODEL_TO_TASK`. |
| `apps/board_runner/inference_runner.py` | Applies the overrides, times the stages, and converts the results to payloads. |
| `cli/config.py` | `VALID_MODELS`. |
| `models_config.yaml` | Label maps and tuning values. |
| `drpai/models/hrnetv2.py`, `yolox.py`, `yolov8_detect.py`, `mediapipe.py` | Reference implementations. |

## API Entries

### `drpai.types`

`drpai/types.py` defines the three result types. They are frozen, so create a new object instead
of changing an existing one. All coordinates are absolute pixels in the original image, with the
origin at the top-left corner, and all arrays in one object have the same length.

#### `Detections`

```python
Detections(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray)
```

- Explanation
    - Result of a detector with axis-aligned boxes:
- Fields

| Field | Type | Shape | Description |
| --- | --- | --- | --- |
| `boxes` | `np.ndarray` | (N, 4) | Boxes as (x1, y1, x2, y2). Use `float32`. |
| `scores` | `np.ndarray` | (N,) | Confidence per box. Use `float32`. |
| `labels` | `np.ndarray` | (N,) | Class ID per box. Use `int64`. |

#### `OBBDetections`

```python
OBBDetections(centers: np.ndarray, sizes: np.ndarray, angles: np.ndarray,
              scores: np.ndarray, labels: np.ndarray)
```

Note: OBB detection with this result type is not available. It is not verified on hardware with
RUHMI 3.0. You can use it with your own model, but correct results are not guaranteed.

- Explanation
    - Result of a detector with oriented boxes. The evaluation converts the center, the size, and the angle into four polygon corners, so the angle convention must match the ground truth:
- Fields

| Field | Type | Shape | Description |
| --- | --- | --- | --- |
| `centers` | `np.ndarray` | (N, 2) | Box centers as (cx, cy). Use `float32`. |
| `sizes` | `np.ndarray` | (N, 2) | Box sizes as (w, h). Use `float32`. |
| `angles` | `np.ndarray` | (N,) | Rotation per box in degrees. Use `float32`. |
| `scores` | `np.ndarray` | (N,) | Confidence per box. Use `float32`. |
| `labels` | `np.ndarray` | (N,) | Class ID per box. Use `int64`. |

#### `Keypoints`

```python
Keypoints(keypoints: np.ndarray, scores: Optional[np.ndarray] = None)
```

- Explanation
    - Result of a keypoint or landmark model. The scores are optional, because some landmark models have no confidence per point:
- Fields

| Field | Type | Shape | Description |
| --- | --- | --- | --- |
| `keypoints` | `np.ndarray` | (N, K, 2) | Coordinates (x, y) of K points for N instances. Use `float32`. |
| `scores` | `Optional[np.ndarray]` | (N, K) or (N,) | Confidence per point or per instance. `None` when the model has no confidence. |

### `drpai.preprocess`

`format_image_for_model()` includes the work of `convert_to_chw_if_needed()` and
`add_batch_dim_if_needed()`. Use those two functions only for a model that builds its tensor in
another order.

#### `LetterboxResult`

```python
@dataclass(frozen=True)
class LetterboxResult
```

- Explanation
    - Return type of `letterbox_resize()`. It holds the padded image and the geometry to undo the resize:
- Fields

| Field | Type | Description |
| --- | --- | --- |
| `image` | `np.ndarray` | The resized and padded image at the target size. |
| `scale` | `float` | Scale applied to the source image, the same for both axes. |
| `left` | `int` | Padding on the left, in target pixels. |
| `top` | `int` | Padding on the top, in target pixels. |
| `new_size` | `Tuple[int, int]` | Size of the resized content before padding, as (height, width). |

#### `ensure_numpy_array()`

```python
ensure_numpy_array(input_data: object, *, name: str = "input_data") -> np.ndarray
```

- Explanation
    - Checks that the input is a numpy array and returns it unchanged. Call it first in `preprocess()`.
- Arguments
    - `input_data` (*object*): Value to check.
    - `name` (*str*): Name in the error message.
- Returns
    - *np.ndarray*: The same object.
- Restrictions
    - Raises `TypeError` if the input is not a numpy array.

#### `infer_hw()`

```python
infer_hw(data: np.ndarray) -> tuple[int, int]
```

- Explanation
    - Returns the height and the width of an image tensor in HW, HWC, CHW, NHWC, or NCHW layout. A last axis of size 1 or 3 is treated as the channel axis.
- Arguments
    - `data` (*np.ndarray*): Image tensor with two, three, or four dimensions.
- Returns
    - *tuple[int, int]*: The height and the width.
- Restrictions
    - Raises `ValueError` for an unsupported number of dimensions.

#### `validate_input_size()`

```python
validate_input_size(data: np.ndarray, input_size: Optional[Tuple[int, int]]) -> None
```

- Explanation
    - Checks that the size of a tensor equals the configured model input size, and raises `ValueError` if it does not. Use it after a resize to detect a configuration value that does not match the compiled model.
- Arguments
    - `data` (*np.ndarray*): Image tensor in any supported layout.
    - `input_size` (*Optional[Tuple[int, int]]*): Expected size as (height, width). `None` skips the check.

#### `letterbox_resize()`

```python
letterbox_resize(input_data: np.ndarray, target_size: Tuple[int, int], *,
                 pad_value: float = 114.0) -> LetterboxResult
```

- Explanation
    - Resizes an image to the target size with the aspect ratio kept, centers it, and pads the border. The scale is the same for both axes, so `TransformParams` can undo it. The function skips the resize when the size already matches, and skips the padding when the aspect ratio already matches.
- Arguments
    - `input_data` (*np.ndarray*): Source image, HW or HWC.
    - `target_size` (*Tuple[int, int]*): Output size as (height, width).
    - `pad_value` (*float*): Value of the border pixels. 114 is the convention of the YOLO model family.
- Returns
    - *LetterboxResult*: The padded image and its geometry.

#### `direct_resize_if_needed()`

```python
direct_resize_if_needed(input_data: np.ndarray,
                        input_size: Optional[Tuple[int, int]]) -> np.ndarray
```

- Explanation
    - Resizes an image to the target size without keeping the aspect ratio. The two axes scale independently, so `TransformParams` cannot undo the resize, and the model maps the coordinates back with two ratios. Use it only when the calibration used stretched input.
- Arguments
    - `input_data` (*np.ndarray*): Source image, HW or HWC.
    - `input_size` (*Optional[Tuple[int, int]]*): Target size as (height, width). `None` returns the input unchanged.
- Returns
    - *np.ndarray*: The resized image. The input is returned unchanged when the size already matches, when OpenCV is not available, or when the input is not a two-dimensional or three-dimensional image.

#### `build_letterbox_transform()`

```python
build_letterbox_transform(orig_w: int, orig_h: int, *, scale: float,
                          left: int, top: int) -> TransformParams
```

- Explanation
    - Creates the inverse-mapping parameters of a letterbox resize. Call it in `preprocess()` with the fields of the `LetterboxResult`, store the result on the instance, and pass it to `map_coordinates_to_original()` in `postprocess()`.
- Arguments
    - `orig_w` (*int*): Source image width in pixels.
    - `orig_h` (*int*): Source image height in pixels.
    - `scale` (*float*): `LetterboxResult.scale`.
    - `left` (*int*): `LetterboxResult.left`.
    - `top` (*int*): `LetterboxResult.top`.
- Returns
    - *TransformParams*: A software letterbox transform whose region covers the full source image.

#### `format_image_for_model()`

```python
format_image_for_model(image: np.ndarray, *, scale: Optional[float], to_chw: bool,
                       add_batch_dim: bool, input_color_space: str = "rgb",
                       model_color_space: str = "rgb") -> np.ndarray
```

- Explanation
    - Converts an image into the model tensor layout. The color swap, the conversion to `float32`, the scaling, the transpose, and the batch dimension run in one pass into one buffer.
- Arguments
    - `image` (*np.ndarray*): Source image, HWC with one or three channels, or a tensor already in channel-first layout.
    - `scale` (*Optional[float]*): Multiplication factor, such as 1/255 for a model compiled with normalized input. `None` or 1.0 skips the multiplication.
    - `to_chw` (*bool*): Transposes to channel-first layout.
    - `add_batch_dim` (*bool*): Adds a batch axis of 1 to a three-dimensional result.
    - `input_color_space` (*str*): Channel order of `image`, `"rgb"` or `"bgr"`. The board runner supplies RGB.
    - `model_color_space` (*str*): Channel order of the compiled model. The channels are reversed when the two values differ.
- Returns
    - *np.ndarray*: A `float32` tensor in the requested layout.
- Restrictions
    - Raises `ValueError` if a color space is not `"rgb"` or `"bgr"`.

#### `convert_to_chw_if_needed()`

```python
convert_to_chw_if_needed(data: np.ndarray, *, enabled: bool = True) -> np.ndarray
```

- Explanation
    - Transposes an image tensor to channel-first layout if it is not in that layout. The function finds the layout from the axis of size 3, so a tensor already in channel-first layout is not changed.
- Arguments
    - `data` (*np.ndarray*): HWC, CHW, NHWC, or NCHW tensor.
    - `enabled` (*bool*): `False` returns the input unchanged.
- Returns
    - *np.ndarray*: The tensor in CHW or NCHW layout.
- Restrictions
    - Raises `ValueError` if the layout cannot be found.

#### `add_batch_dim_if_needed()`

```python
add_batch_dim_if_needed(data: np.ndarray, *, enabled: bool = True) -> np.ndarray
```

- Explanation
    - Adds a batch axis of 1 to a three-dimensional tensor.
- Arguments
    - `data` (*np.ndarray*): Image tensor. Only a three-dimensional tensor is changed.
    - `enabled` (*bool*): `False` returns the input unchanged.
- Returns
    - *np.ndarray*: A four-dimensional tensor, or the input unchanged.

### `drpai.ops`

#### `sigmoid()`

```python
sigmoid(values: np.ndarray, *, clip: Optional[float] = None) -> np.ndarray
```

- Explanation
    - Applies the logistic sigmoid to each element. Set `clip` for logits with a wide range: clipping before the exponential avoids an overflow warning and does not change the result at `float32` precision.
- Arguments
    - `values` (*np.ndarray*): Input array of any shape.
    - `clip` (*Optional[float]*): Limit of the input magnitude. 30.0 clips to -30 to 30. `None` disables clipping.
- Returns
    - *np.ndarray*: A `float32` array of the same shape, with values from 0 to 1.

#### `softmax()`

```python
softmax(values: np.ndarray, axis: int = -1) -> np.ndarray
```

- Explanation
    - Applies a softmax along one axis. The function subtracts the maximum before the exponential and adds a small epsilon to the denominator, so the result is finite for any finite input. Use it for mutually exclusive class scores instead of a sigmoid per class.
- Arguments
    - `values` (*np.ndarray*): Input array.
    - `axis` (*int*): Axis to normalize. Default: the last axis.
- Returns
    - *np.ndarray*: A `float32` array of the same shape, with a sum of about 1 along `axis`.

#### `probability_to_logit_threshold()`

```python
probability_to_logit_threshold(threshold: float) -> float
```

- Explanation
    - Converts a probability threshold into the equivalent logit threshold. Because the sigmoid is monotonic, a comparison of raw logits with the converted threshold keeps the same candidates as a conversion of every candidate, at a lower cost.
- Arguments
    - `threshold` (*float*): Probability from 0 to 1.
- Returns
    - *float*: The logit. For 0.0 or 1.0 and beyond, the value saturates to the largest negative or positive `float32` value instead of infinity.

#### `score_threshold_with_mode()`

```python
score_threshold_with_mode(max_pred: np.ndarray, *, score_threshold: float, mode: int,
                          auto_detect_score_domain: bool = True,
                          sigmoid_clip: Optional[float] = None
                          ) -> tuple[np.ndarray, np.ndarray]
```

- Explanation
    - Applies a score threshold to scores in the probability domain or the logit domain. Use mode 2 when the domain is not known. The `mode` argument accepts the following values:
- Arguments
    - `max_pred` (*np.ndarray*): Score per candidate, shape (N,).
    - `score_threshold` (*float*): Threshold as a probability, for every mode.
    - `mode` (*int*): Score domain of `max_pred`. See the next table.
    - `auto_detect_score_domain` (*bool*): Enables the range check of mode 2. With `False`, mode 2 always uses the logit path.
    - `sigmoid_clip` (*Optional[float]*): Passed to `sigmoid()`.
- Returns
    - *tuple[np.ndarray, np.ndarray]*: The probabilities of all N candidates, and the indices of the candidates above the threshold.
- Values

| Value | Behavior |
| --- | --- |
| `0` | The values are probabilities and are compared directly. |
| `1` | The values are logits. The sigmoid is applied before the comparison. |
| `2` | Automatic. If all values are from 0 to 1 and `auto_detect_score_domain` is set, the values are treated as probabilities; otherwise as logits. |

#### `nms_xyxy()`

```python
nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]
```

- Explanation
    - Applies NMS across all classes: every box competes with every other box. Use it for a single-class detector, or when two classes cannot overlap.
- Arguments
    - `boxes` (*np.ndarray*): Candidate boxes, shape (N, 4) as (x1, y1, x2, y2).
    - `scores` (*np.ndarray*): Confidence per box, shape (N,).
    - `iou_threshold` (*float*): A box that overlaps a kept box by more than this IoU is removed.
- Returns
    - *list[int]*: Indices of the kept boxes, by descending score. Empty for an empty input.

#### `batched_nms_xyxy()`

```python
batched_nms_xyxy(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                 iou_threshold: float) -> list[int]
```

- Explanation
    - Applies NMS per class, so two overlapping boxes of different classes both stay. Use it for a multi-class detector. The run time grows with the square of the candidate count, so apply the score threshold first.
- Arguments
    - `boxes` (*np.ndarray*): Candidate boxes, shape (N, 4) as (x1, y1, x2, y2).
    - `scores` (*np.ndarray*): Confidence per box, shape (N,).
    - `labels` (*np.ndarray*): Class ID per box, shape (N,). Defines the suppression groups.
    - `iou_threshold` (*float*): A box that overlaps a kept box of the same class by more than this IoU is removed.
- Returns
    - *list[int]*: Indices of the kept boxes, by descending score across all classes. Empty for an empty input.

#### `filter_boxes_min_size()`

```python
filter_boxes_min_size(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, *,
                      min_size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

- Explanation
    - Removes boxes that are narrower or shorter than a minimum size.
- Arguments
    - `boxes` (*np.ndarray*): Boxes, shape (N, 4) as (x1, y1, x2, y2).
    - `scores` (*np.ndarray*): Confidence per box, shape (N,).
    - `labels` (*np.ndarray*): Class ID per box, shape (N,).
    - `min_size` (*float*): Minimum width and height in pixels. A box must meet both.
- Returns
    - *tuple[np.ndarray, np.ndarray, np.ndarray]*: The kept boxes, scores, and labels. When nothing is removed, the inputs are returned without a copy.

#### `clip_boxes_xyxy()`

```python
clip_boxes_xyxy(boxes: np.ndarray, *, width: float, height: float) -> np.ndarray
```

- Explanation
    - Clamps boxes to the image bounds. A model that uses `map_coordinates_to_original()` does not need it, because that function clamps.
- Arguments
    - `boxes` (*np.ndarray*): Boxes, shape (N, 4) as (x1, y1, x2, y2).
    - `width` (*float*): Image width in pixels.
    - `height` (*float*): Image height in pixels.
- Returns
    - *np.ndarray*: A new `float32` array, clamped to 0 to width - 1 and 0 to height - 1. The input is not changed.

### `drpai.utils`

`drpai/utils.py` provides the inverse mapping.

#### `TransformParams`

```python
@dataclass
class TransformParams
```

- Explanation
    - Holds the preprocessing geometry that `postprocess()` needs to return coordinates in the original image. Create it with `build_letterbox_transform()`, not field by field: Because `preprocessed_roi_scale` is one value for both axes, the class describes a letterbox but not a direct resize with different horizontal and vertical scales.
- Fields

| Field | Type | Description |
| --- | --- | --- |
| `original_size` | `Tuple[float, float]` | Source image size as (width, height). |
| `original_roi` | `Tuple[float, float, float, float]` | Region of the source image used by the preprocessing, as (x, y, width, height). The full image for a whole-image model. |
| `original_scale` | `float` | Scale to the region. Used only when `sw_preprocess` is `False`. |
| `preprocessed_roi` | `Tuple[float, float, float, float]` | Target region in the model input, as (x, y, width, height). Used only when `sw_preprocess` is `False`. |
| `preprocessed_roi_scale` | `float` | Resize factor from region pixels to model input pixels, the same for both axes. 0 is treated as 1.0. |
| `preprocessed_roi_padding` | `Tuple[float, float, float, float]` | Padding as (left, top, right, bottom). Only left and top affect the inverse mapping. |
| `sw_preprocess` | `bool` | `True` selects the inverse for software preprocessing (remove the padding, then undo the scale). `False` selects the inverse for DRP-AI preprocessing. |
| `processed` | `bool` | `False` marks the coordinates as already in the original image; `map_coordinates_to_original()` then returns them unchanged. |

#### `map_coordinates_to_original()`

```python
map_coordinates_to_original(x: np.ndarray, y: np.ndarray,
                            params: TransformParams) -> tuple[np.ndarray, np.ndarray]
```

- Explanation
    - Maps coordinates from the model input to the original image by inverting `params`. For software preprocessing, the function removes the padding, undoes the resize, adds the region offset, and clamps to the image bounds.
- Arguments
    - `x` (*np.ndarray*): Horizontal coordinates in the model input, any shape.
    - `y` (*np.ndarray*): Vertical coordinates in the model input, the same shape as `x`.
    - `params` (*TransformParams*): Geometry from `preprocess()`.
- Returns
    - *tuple[np.ndarray, np.ndarray]*: The horizontal and vertical coordinates as `float32` in original image pixels, clamped to the image. Unchanged when `params.processed` is `False`.

### `drpai.debug`

`drpai/debug.py` provides the tracing functions. They print nothing unless the `DEBUG`
environment variable is set to a true value, so the calls cost nothing in a normal run. The
trace goes to the standard output of the board job; see
[Trace Tensors on the Board](#trace-tensors-on-the-board) to read it.

#### `log_tensor_debug()`

```python
log_tensor_debug(name: str, arr: Any, *, model: Optional[str] = None,
                 task: Optional[str] = None, max_elements: int = 8,
                 decimals: int = 4) -> None
```

- Explanation
    - Prints a short summary of a tensor: the shape, the data type, the number of dimensions, the element count, the minimum, the maximum, the mean, the standard deviation, the 1st, 50th, and 99th percentiles, and the first values. For a four-dimensional tensor, the summary also has the mean of each channel, with axis 1 as the channel axis. The function never raises an exception. Set `model` and `task` on every call, so that each trace line names its source.
- Arguments
    - `name` (*str*): Label of the value, such as the decoding step.
    - `arr` (*Any*): Value to summarize: any object that `np.asarray()` accepts.
    - `model` (*Optional[str]*): Model name in the trace line.
    - `task` (*Optional[str]*): Task name in the trace line.
    - `max_elements` (*int*): Number of first values in the summary.
    - `decimals` (*int*): Decimal places of the values. An invalid value becomes 4.

#### `log_debug_message()`

```python
log_debug_message(message: str) -> None
```

- Explanation
    - Prints one message when tracing is enabled. Use it for facts that a tensor summary does not show, such as the decoding branch that the code took.
- Arguments
    - `message` (*str*): Text to print.

#### `is_debug_enabled()`

```python
is_debug_enabled() -> bool
```

- Explanation
    - Returns `True` when tracing is enabled. The function checks the environment and the command line on each call. Use it to skip an expensive diagnostic calculation in a normal run.

#### `set_debug_enabled()`

```python
set_debug_enabled(enabled: bool) -> None
```

- Explanation
    - Enables or disables tracing at run time, independent of the environment variable.
- Arguments
    - `enabled` (*bool*): `True` enables tracing. `False` disables it.

