# DRP-AI Deployment: Adding a Custom Model

This document expands section 6.2 of ARCHITECTURE.md into a working procedure for adding a
custom model. It covers only that task. For the host and board split, the run lifecycle, and
the measurement windows, see ARCHITECTURE.md. For the result payload and dataset formats, see
CONTRACTS.md. For host and board environment setup, see README.md. For the settings file and
the command line, see USAGE.md.

Diagrams are PlantUML. Render them with the PlantUML VS Code extension, `plantuml *.puml`,
or by pasting the code block into https://www.plantuml.com/plantuml.

---

## Table of Contents

- [DRP-AI Deployment: Adding a Custom Model](#drp-ai-deployment-adding-a-custom-model)
  - [Table of Contents](#table-of-contents)
  - [1. Introduction](#1-introduction)
    - [1.1 Purpose](#11-purpose)
    - [1.2 What You Implement, Inherit, and Declare](#12-what-you-implement-inherit-and-declare)
    - [1.3 Supported Tasks and Result Types](#13-supported-tasks-and-result-types)
  - [2. Prerequisites](#2-prerequisites)
    - [2.1 Required Artifacts and Information](#21-required-artifacts-and-information)
    - [2.2 Obtaining the Tensor Specifications](#22-obtaining-the-tensor-specifications)
  - [3. Anatomy of a Model File](#3-anatomy-of-a-model-file)
    - [3.1 File Structure](#31-file-structure)
    - [3.2 Class Diagram](#32-class-diagram)
    - [3.3 Class Members](#33-class-members)
    - [3.4 Constructor Contract](#34-constructor-contract)
    - [3.5 Configuration Dataclasses](#35-configuration-dataclasses)
  - [4. Writing preprocess](#4-writing-preprocess)
    - [4.1 Input Contract](#41-input-contract)
    - [4.2 Selecting the Resize Strategy](#42-selecting-the-resize-strategy)
    - [4.3 Recording the Transform](#43-recording-the-transform)
    - [4.4 Data Flow](#44-data-flow)
  - [5. Writing postprocess](#5-writing-postprocess)
    - [5.1 Output Contract](#51-output-contract)
    - [5.2 Decoding Sequence](#52-decoding-sequence)
    - [5.3 Mapping Coordinates to Original Space](#53-mapping-coordinates-to-original-space)
    - [5.4 Empty Results](#54-empty-results)
  - [6. Utility Reference](#6-utility-reference)
    - [6.1 Result Types](#61-result-types)
      - [Detections](#detections)
      - [OBBDetections](#obbdetections)
      - [Keypoints](#keypoints)
    - [6.2 Preprocessing Utilities](#62-preprocessing-utilities)
      - [LetterboxResult](#letterboxresult)
      - [ensure\_numpy\_array](#ensure_numpy_array)
      - [infer\_hw](#infer_hw)
      - [validate\_input\_size](#validate_input_size)
      - [letterbox\_resize](#letterbox_resize)
      - [direct\_resize\_if\_needed](#direct_resize_if_needed)
      - [build\_letterbox\_transform](#build_letterbox_transform)
      - [format\_image\_for\_model](#format_image_for_model)
      - [convert\_to\_chw\_if\_needed](#convert_to_chw_if_needed)
      - [add\_batch\_dim\_if\_needed](#add_batch_dim_if_needed)
    - [6.3 Numerical Operations](#63-numerical-operations)
      - [sigmoid](#sigmoid)
      - [softmax](#softmax)
      - [probability\_to\_logit\_threshold](#probability_to_logit_threshold)
      - [score\_threshold\_with\_mode](#score_threshold_with_mode)
      - [nms\_xyxy](#nms_xyxy)
      - [batched\_nms\_xyxy](#batched_nms_xyxy)
      - [filter\_boxes\_min\_size](#filter_boxes_min_size)
      - [clip\_boxes\_xyxy](#clip_boxes_xyxy)
    - [6.4 Coordinate Mapping](#64-coordinate-mapping)
      - [TransformParams](#transformparams)
      - [map\_coordinates\_to\_original](#map_coordinates_to_original)
    - [6.5 Debug Tracing](#65-debug-tracing)
      - [log\_tensor\_debug](#log_tensor_debug)
      - [log\_debug\_message](#log_debug_message)
      - [is\_debug\_enabled](#is_debug_enabled)
      - [set\_debug\_enabled](#set_debug_enabled)
  - [7. Registration and Configuration](#7-registration-and-configuration)
    - [7.1 Declaration Points](#71-declaration-points)
    - [7.2 Model Tuning Entry](#72-model-tuning-entry)
    - [7.3 Run Entry](#73-run-entry)
  - [8. Bring-Up and Verification](#8-bring-up-and-verification)
    - [8.1 Verification Sequence](#81-verification-sequence)
    - [8.2 Verification Flow](#82-verification-flow)
  - [9. Worked Example](#9-worked-example)
    - [9.1 Model Assumptions](#91-model-assumptions)
    - [9.2 Complete Implementation](#92-complete-implementation)
    - [9.3 Registration and Configuration](#93-registration-and-configuration)
  - [10. Troubleshooting](#10-troubleshooting)
  - [Related Documents](#related-documents)

---

## 1. Introduction

### 1.1 Purpose

This document describes how to add a custom Artificial Intelligence (AI) model to the
toolchain by implementing a subclass of `drpai.drp_model.BaseModel`.

The intended reader is a developer who has a model already compiled for the Renesas RZ/V2H
DRP-AI accelerator and who needs the toolchain to measure the accuracy and the performance of
that model.

The toolchain is model-agnostic. The host orchestrator, the board runner, the evaluation
metrics, and the profiling reports depend only on the `BaseModel` interface and on the result
types defined in `drpai/types.py`. Adding a model therefore changes no orchestration,
transport, evaluation, or reporting code.

### 1.2 What You Implement, Inherit, and Declare

Table 1-1 divides the work into the three categories that structure this document.

**Table 1-1. Work required to add a model**

| Category | Items | Covered in |
|---|---|---|
| Implement | The `preprocess` method, the `postprocess` method, a constructor, and two configuration dataclasses. | Sections 3, 4, and 5. |
| Inherit | Model loading, inference dispatch, resource release, and the combined pipeline method. Do not reimplement these. | Section 3.3. |
| Declare | The registry entry, two name lists, one tuning entry, and one run entry. | Section 7. |

Only two methods carry real work. The `postprocess` method is the single abstract method of
`BaseModel`, and the `preprocess` method has a default implementation that returns its input
unchanged, which matches no compiled model. Everything else in the first category is a short
contract that the framework requires, described in section 3.

### 1.3 Supported Tasks and Result Types

The task of the custom model must map onto one of the three result types that the toolchain
scores and renders. Table 1-2 lists the mappings and the reference implementation for each.

**Table 1-2. Task to result type mapping**

| Task | Result type | Reference implementation | Source lines |
|---|---|---|---|
| Object detection with axis-aligned boxes | `Detections` | `drpai/models/yolov8_detect.py` | 442 |
| Object detection with oriented boxes | `OBBDetections` | `drpai/models/yolov8_obb.py` | 669 |
| 2D keypoint or landmark regression | `Keypoints` | `drpai/models/hrnetv2.py` | 277 |

Read `drpai/models/hrnetv2.py` before starting. The file is the shortest complete
implementation in the repository and shows the full structure of a model without the extensive
tuning logic that makes `drpai/models/yolox.py` difficult to read as an example.

A task outside Table 1-2 is a larger change than adding a model. It additionally requires a
result dataclass in `drpai/types.py`, a payload serializer in
`apps/board_runner/inference_runner.py`, a metric family under `evaluation/metrics/`, and a
renderer branch. That work is outside the scope of this document.

---

## 2. Prerequisites

### 2.1 Required Artifacts and Information

Table 2-1 lists the three items required before implementation starts.

**Table 2-1. Required artifacts and information**

| Item | Description |
|---|---|
| Compiled MERA deployment folder | Produced offline by the DRP-AI TVM toolchain. The folder path becomes `model_path` in the run entry. Compilation is outside the scope of the toolchain. See https://github.com/renesas-rz/rzv_drp-ai_tvm. |
| Input tensor specification | Tensor shape, data type, layout, color space, and normalization factor, exactly as used at compile time. |
| Output tensor specification | Number of output tensors, and the shape and the semantics of each one. |

Confirm the normalization factor and the channel order against the compilation script rather
than assuming them. Preprocessing that disagrees with the compile-time specification produces
plausible but incorrect results instead of an error, which makes the fault expensive to locate
after implementation is complete.

### 2.2 Obtaining the Tensor Specifications

When the compilation log is not available, recover the output specification on the board with
the Python Application Programming Interface (API) sample supplied with DRP-AI TVM. The
`inference.py` script in that sample prints the shape of every output tensor and writes each
tensor to a binary file:

1. Copy the compiled deployment folder to the board.
2. Run `inference.py` with the `--model_path` and `--input_shape` options that match the
   compiled model.
3. Record the printed output shapes and data types.
4. Retain the generated `output_<N>_*.bin` files.

Retain the binary files for use during bring-up. Comparing them against the tensor that the
custom model receives separates a preprocessing fault from a decoding fault. A tensor that
differs indicates a preprocessing fault, while a matching tensor with incorrect final
coordinates indicates a decoding fault.

---

## 3. Anatomy of a Model File

### 3.1 File Structure

A model occupies one file under `drpai/models/`. The file contains three definitions in the
following order:

```python
# drpai/models/my_model.py

@dataclass
class MyModelPreprocessConfig:
    """Fields here become the preprocess override surface in models_config.yaml."""

@dataclass
class MyModelPostprocessConfig:
    """Fields here become the postprocess override surface in models_config.yaml."""

class MyModel(BaseModel):
    def __init__(self, *, runtime=None, config=None, post_config=None, model_metadata=None):
        # Assign self.config and self.post_config, then call super().__init__().
        ...

    def preprocess(self, input_data):
        # Image to model input tensor. Record the resize geometry on the instance.
        ...

    def postprocess(self, model_output):
        # Model output tensor to a result dataclass in original image coordinates.
        ...
```

No other method is required. The file imports the shared utilities described in section 6
rather than implementing equivalent logic locally.

### 3.2 Class Diagram

Figure 3-1 shows the classes that a custom model defines and the relationships it establishes.
For the wider `drpai` class structure, see Figure 5 of ARCHITECTURE.md.

```plantuml
@startuml custom_model_classes
title Custom model - class diagram

skinparam shadowing false

abstract class BaseModel {
  + runtime
  + model_metadata
  + load(model_path, device, start_address, frequency_index, target) : bool
  + is_loaded() : bool
  + close()
  + run(input_data)
  + preprocess(input_data)
  + inference(model_input)
  + {abstract} postprocess(model_output)
}

class MyModel {
  + config : MyModelPreprocessConfig
  + post_config : MyModelPostprocessConfig
  - _transform : TransformParams
  + preprocess(input_data) : ndarray
  + postprocess(model_output) : Detections
}

class MyModelPreprocessConfig <<dataclass>> {
  + input_size : tuple
  + input_color_space : str
  + model_color_space : str
  + to_chw : bool
  + add_batch_dim : bool
  + scale : float
  + pad_value : float
}

class MyModelPostprocessConfig <<dataclass>> {
  + score_threshold : float
  + iou_threshold : float
  + min_box_size : float
  + max_detections : int
}

class TransformParams <<dataclass>> {
  + original_size
  + original_roi
  + preprocessed_roi_scale
  + preprocessed_roi_padding
  + sw_preprocess
}

class Detections <<dataclass>> {
  + boxes : ndarray
  + scores : ndarray
  + labels : ndarray
}

class DRPAIRuntime {
  + infer(data)
  + close()
}

BaseModel <|-- MyModel
MyModel *-- MyModelPreprocessConfig : config
MyModel *-- MyModelPostprocessConfig : post_config
MyModel ..> TransformParams : records in preprocess,\nconsumes in postprocess
MyModel ..> Detections : returns
BaseModel o-- DRPAIRuntime : runtime, attached by load()

@enduml
```

*Figure 3-1. Class structure of a custom model*

### 3.3 Class Members

Table 3-1 lists the members of the model class and states which of them the developer supplies.

**Table 3-1. Model class members**

| Member | Required | Description |
|---|---|---|
| `postprocess(model_output)` | Yes | The only abstract method. Returns one of the three result dataclasses. |
| `preprocess(input_data)` | In practice | The inherited implementation returns the input unchanged, which matches no compiled model. |
| `__init__` | Yes | Must accept the keyword contract that the registry uses. See section 3.4. |
| `inference(model_input)` | No | The inherited implementation delegates to `DRPAIRuntime.infer`. Override it only for a model that requires more than one pass, noting that the whole override is reported as a single inference latency value. |
| `load()` | No | Override it only when the model needs resources beyond the MERA deployment, and call `super().load(...)` from the override. |
| `close()` | No | Do not override. DRP-AI allocations outlive the Python objects that reference them, so a model that fails to release cleanly causes the next model loaded in the same process to fail, not itself. |
| `run(input_data)` | No | Combines the three stages for manual and demo use. The board runner does not call it. See section 5.1. |
| `get_shape_info()` | No | Populate `self._shape_info` when tensor shapes need to be introspectable. No part of the run flow depends on the value. |

### 3.4 Constructor Contract

The `ModelRegistry.create` method instantiates the model with a fixed keyword contract:

```python
model_cls(config=config, post_config=post_config, model_metadata=model_metadata, **kwargs)
```

The constructor must therefore accept keyword-only arguments in the following form:

```python
class MyModel(BaseModel):
    def __init__(
        self,
        *,
        runtime: Optional[Any] = None,
        config: Optional[MyModelPreprocessConfig] = None,
        post_config: Optional[MyModelPostprocessConfig] = None,
        model_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config or MyModelPreprocessConfig()
        self.post_config = post_config or MyModelPostprocessConfig()
        self._transform: Optional[TransformParams] = None
        super().__init__(preprocessor=None, postprocessor=None,
                         runtime=runtime, model_metadata=model_metadata)
```

Assign `self.config` and `self.post_config` before calling `super().__init__()`, and use
exactly those two attribute names. The board runner resolves the configuration objects by
those names when it applies the `models_config.yaml` overrides. A model that names its
configuration attributes differently receives no overrides and reports no error.

The `model_metadata` argument carries contextual values such as the resolved model key and
label map. Treat it as read-only.

The label map is assigned to the instance after construction, when the run entry supplies a
model key. Read it defensively with `getattr(self, "label_map", {})`, and do not depend on it
for correctness. The renderer resolves class names independently.

### 3.5 Configuration Dataclasses

The fields of the two dataclasses form the entire override surface that `models_config.yaml`
exposes. An override key that is not a field of the corresponding dataclass is rejected at load
time, and the error message lists the valid field names, so a misspelled key fails immediately
instead of being ignored.

Observe the following rules:

- Declare the dataclasses without `frozen=True`, because overrides are applied with `setattr`.
- Declare every tunable value as a field with a default that is correct for the model as
  compiled, so that a run without a tuning entry still succeeds.
- Use `Optional` with a default of `None` for a value that means disabled or automatic. The
  YAML value `null` maps onto it directly.
- Comment every threshold whose value is not self-evident with the reason for the value.

Keep the division honest. The preprocess configuration governs what enters the accelerator and
the postprocess configuration governs what leaves it. A value used by both belongs in the
preprocess configuration, because the model instance can read either object from either stage.

---

## 4. Writing preprocess

### 4.1 Input Contract

The board runner loads each image with the Python Imaging Library, converts it to red-green-blue
(RGB) order, and passes it as a numpy array. The `preprocess` method therefore always receives
an array with the properties listed in Table 4-1.

**Table 4-1. Properties of the input array**

| Property | Value |
|---|---|
| Layout | Height, width, channel. |
| Data type | 8-bit unsigned integer. |
| Color order | RGB. |
| Resolution | The original resolution of the image file, not resized. |
| Value range | 0 to 255, not normalized. |

Validate the input inside `preprocess` with `ensure_numpy_array`. The inherited validation in
`BaseModel` executes only from `run`, which the board runner does not call. See section 5.1.

The method returns the tensor in the layout and the data type for which the model was compiled.
The `format_image_for_model` utility performs the color swap, the conversion to 32-bit float,
the scaling, the transpose to channel-first layout, and the batch dimension in a single pass.
Use it instead of a local chain of `astype`, `transpose`, and multiply operations, because
preprocessing runs inside the measured latency window where the intermediate copies are visible.

### 4.2 Selecting the Resize Strategy

Two resize strategies are available, and the choice determines how `postprocess` maps
coordinates back. Table 4-2 lists them.

**Table 4-2. Resize strategies**

| Strategy | Utility | Select when | Coordinate mapping |
|---|---|---|---|
| Letterbox, preserving aspect ratio with padding | `letterbox_resize` | The model is a detector, or the training pipeline preserved aspect ratio. | Supported directly by `TransformParams`. See section 5.3. |
| Direct resize, ignoring aspect ratio | `direct_resize_if_needed` | The model was calibrated on squashed input. The keypoint models in this repository use it. | Requires manual mapping with separate horizontal and vertical ratios. See section 5.3. |

Select letterbox resizing unless the compile-time calibration used squashed input. Letterbox
resizing matches the training convention of most detection models and keeps the coordinate
mapping on the supported path.

### 4.3 Recording the Transform

State passes from `preprocess` to `postprocess` through the instance. No context object exists.
The `postprocess` method receives only the output tensor and has no other way to recover the
original image dimensions or the padding that `preprocess` applied.

For letterbox resizing, convert the result of `letterbox_resize` into a `TransformParams`
object with `build_letterbox_transform` and store it on the instance:

```python
lb = letterbox_resize(input_arr, (target_h, target_w), pad_value=self.config.pad_value)
self._transform = build_letterbox_transform(orig_w, orig_h,
                                            scale=lb.scale, left=lb.left, top=lb.top)
```

For direct resizing, store the original height and width, because the mapping needs both
ratios.

Because the instance carries per-image state, the model is stateful and processes one image at
a time. Do not share one instance across concurrent calls.

### 4.4 Data Flow

Figure 4-1 shows the transformation of the data through both stages, the tensor shape at each
point, and the two places that the transform object is used. The figure assumes a detector with
a model input size of 640 by 640 pixels and a single output tensor.

```plantuml
@startuml custom_model_data_flow
title Custom model - data flow and tensor shapes

skinparam shadowing false
skinparam componentStyle rectangle

|#E8F0FE|preprocess|
start
:Input image
(H, W, 3) uint8 RGB
original resolution;
:letterbox_resize()
(640, 640, 3) uint8
aspect preserved, padded;
:format_image_for_model()
(1, 3, 640, 640) float32
color order, scale, layout;
:build_letterbox_transform()
store TransformParams
on the instance;
note right #FFF2CC
  Records scale, left and top
  padding, and original size.
end note

|#E6F4EA|inference|
:DRPAIRuntime.infer()
accelerator forward pass;
:Raw output
single tensor or list;
note right
  A model with one output
  returns a bare array,
  not a list of length one.
end note

|#FCE8E6|postprocess|
:Interpret and reshape
(N, 5 + num_classes);
:Threshold scores
(K, 5 + num_classes), K <= N;
:Decode geometry
(K, 4) xyxy in model
input pixels;
:Non-Maximum Suppression
(M, 4), M <= K;
:map_coordinates_to_original()
(M, 4) xyxy in original
image pixels;
note right #FFF2CC
  Consumes the TransformParams
  recorded in preprocess.
end note
:Cap to max_detections
and return Detections;
stop
@enduml
```

*Figure 4-1. Data flow and tensor shapes through both stages*

Figure 4-1 shows two properties that affect the design of the stages:

- Thresholding precedes geometry decoding. Reducing the candidate count first keeps the
  per-candidate work proportional to the number of surviving candidates rather than to the
  full output size.
- Non-Maximum Suppression (NMS) precedes coordinate mapping. Suppressing first reduces the
  number of boxes that require mapping, and the Intersection over Union (IoU) comparison gives
  the same result in either coordinate space because letterbox mapping is a uniform scale and
  offset.

---

## 5. Writing postprocess

### 5.1 Output Contract

The method receives the raw output of the accelerator and returns one of the three result
dataclasses. Four properties of the contract are not evident from the class definition:

1. **A model with one output receives a bare array.** The `DRPAIRuntime.infer` method unwraps a
   single-element output list, so a single-output model passes an `ndarray` to `postprocess`,
   while a multiple-output model passes a list of arrays. Handle the form that the model
   actually produces, and guard the shape explicitly. When the guard raises, name the shape
   received, because an incorrect assumption about the output shape is the most common
   implementation fault.
2. **The `run` method does not execute in the orchestrated flow.** The board runner calls the
   three stages individually so that it can time each one. Because `run` is the method that
   performs the inherited input validation, that validation never executes during an
   orchestrated run.
3. **The returned coordinates are final.** The contract requires absolute pixels in original
   image space with the origin at the top left. No downstream component rescales them. A model
   that returns coordinates in model input space produces a near-zero score rather than an
   error, because the ground truth is expressed in original image space. See section 1 of
   CONTRACTS.md.
4. **All arrays in one result must have the same length.** The validation in the evaluation and
   the profiling tools rejects a payload whose arrays disagree.

### 5.2 Decoding Sequence

Implement the method in the order listed in Table 5-1. The order keeps the per-candidate work
bounded and places each utility where it applies.

**Table 5-1. Decoding sequence**

| Step | Action | Utilities |
|---|---|---|
| 1 | Interpret the tensor. Reshape, split, or transpose it into the semantics of the model, and guard the shape. | - |
| 2 | Convert scores to the probability domain and apply the score threshold. | `sigmoid`, `softmax`, `score_threshold_with_mode` |
| 3 | Decode the geometry of the surviving candidates into xyxy coordinates in model input pixels. | - |
| 4 | Remove degenerate boxes. | `filter_boxes_min_size` |
| 5 | Apply NMS. | `batched_nms_xyxy`, `nms_xyxy` |
| 6 | Map the coordinates to original image space. | `map_coordinates_to_original` |
| 7 | Clamp to the image bounds, if step 6 did not already do so. | `clip_boxes_xyxy` |
| 8 | Cap the count and construct the result dataclass. | `Detections`, `OBBDetections`, `Keypoints` |

Use `score_threshold_with_mode` in step 2 when the score domain of the compiled model is
uncertain. Whether a compiled model emits probabilities or raw logits depends on where the
activation ended up during compilation, and the function selects the domain automatically when
its `mode` argument is 2. When the domain is known, an explicit `sigmoid` call followed by a
comparison is clearer.

Insert `log_tensor_debug` calls at each step while writing the method. The calls produce no
output unless debug logging is enabled, and tensor tracing is the only visibility available into
a numerical fault on the board. Adding the calls after a fault appears costs a full transfer and
run cycle for each attempt.

### 5.3 Mapping Coordinates to Original Space

The `preprocessed_roi_scale` field of `TransformParams` is a single isotropic scalar, and
`map_coordinates_to_original` divides both axes by it. The dataclass has no anisotropic form.
Table 5-2 lists the mapping method for each resize strategy.

**Table 5-2. Coordinate mapping by resize strategy**

| Resize strategy | Mapping method |
|---|---|
| Letterbox | Call `map_coordinates_to_original` with the `TransformParams` recorded in `preprocess`. The function removes the padding, undoes the scale, applies the region offset, and clamps to the image bounds. |
| Direct resize | Multiply the horizontal coordinates by `orig_w / in_w` and the vertical coordinates by `orig_h / in_h`, then clamp. `TransformParams` cannot express the transform, and passing a direct resize through `map_coordinates_to_original` applies the scale of one axis to both. See `drpai/models/hrnetv2.py` for a worked example. |

Transform corner points rather than a center point and a size. Scaling the width and the height
alone produces a correct result only while the padding is symmetric and the region offset is
zero, so the shortcut fails as soon as either condition changes:

```python
x1m, y1m = map_coordinates_to_original(boxes[:, 0], boxes[:, 1], self._transform)
x2m, y2m = map_coordinates_to_original(boxes[:, 2], boxes[:, 3], self._transform)
mapped = np.stack([x1m, y1m, x2m, y2m], axis=1).astype(np.float32)
```

Because `map_coordinates_to_original` already clamps to the image bounds, a following
`clip_boxes_xyxy` call is redundant. Use `clip_boxes_xyxy` in a model that maps coordinates
manually.

### 5.4 Empty Results

Return a valid zero-length result rather than `None` when the model detects nothing:

```python
return Detections(
    boxes=np.zeros((0, 4), dtype=np.float32),
    scores=np.zeros((0,), dtype=np.float32),
    labels=np.zeros((0,), dtype=np.int64),
)
```

The payload serializer and the renderer both accept an empty result. A return value of `None`
raises an exception and fails the whole job because of one image, which is a poor outcome for a
dataset in which some images legitimately contain no object.

---

## 6. Utility Reference

The modules in this section are the shared building blocks for a model. Use them instead of
equivalent local code. They are exercised by the existing models, and they avoid intermediate
allocations inside the measured latency window.

Each function below is listed with its signature, a description, its arguments, and its return
value. Argument types are the declared annotations. An argument shown after `*` is
keyword-only.

### 6.1 Result Types

The module `drpai/types.py` defines the three result dataclasses. All three are frozen, so
construct a new instance rather than modifying an existing one. All coordinates are absolute
pixels in original image space with the origin at the top left, and all arrays within one
instance must have the same length.

#### Detections

```python
Detections(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray)
```

Result of an axis-aligned object detector. Table 6-1 lists the fields.

**Table 6-1. Fields of Detections**

| Field | Type | Shape | Description |
|---|---|---|---|
| `boxes` | `np.ndarray` | (N, 4) | Bounding boxes as (x1, y1, x2, y2). Use `float32`. |
| `scores` | `np.ndarray` | (N,) | Confidence per box. Use `float32`. |
| `labels` | `np.ndarray` | (N,) | Class identifier per box. Use `int64`. |

#### OBBDetections

```python
OBBDetections(centers: np.ndarray, sizes: np.ndarray, angles: np.ndarray,
              scores: np.ndarray, labels: np.ndarray)
```

Result of an oriented object detector. The evaluator converts the center, size, and angle
values into four polygon corners for matching, so the angle convention must be consistent with
the ground truth. Table 6-2 lists the fields.

**Table 6-2. Fields of OBBDetections**

| Field | Type | Shape | Description |
|---|---|---|---|
| `centers` | `np.ndarray` | (N, 2) | Box centers as (cx, cy). Use `float32`. |
| `sizes` | `np.ndarray` | (N, 2) | Box extents as (w, h). Use `float32`. |
| `angles` | `np.ndarray` | (N,) | Rotation per box in degrees. Use `float32`. |
| `scores` | `np.ndarray` | (N,) | Confidence per box. Use `float32`. |
| `labels` | `np.ndarray` | (N,) | Class identifier per box. Use `int64`. |

#### Keypoints

```python
Keypoints(keypoints: np.ndarray, scores: Optional[np.ndarray] = None)
```

Result of a keypoint or landmark model. Unlike the two detection types, the score field is
optional, because some landmark models expose no per-point confidence. Table 6-3 lists the
fields.

**Table 6-3. Fields of Keypoints**

| Field | Type | Shape | Description |
|---|---|---|---|
| `keypoints` | `np.ndarray` | (N, K, 2) | Coordinates as (x, y) per point, for N instances of K points. Use `float32`. |
| `scores` | `Optional[np.ndarray]` | (N, K) or (N,) | Per-point or per-instance confidence. Pass `None` when the model exposes no confidence. |

### 6.2 Preprocessing Utilities

The module `drpai/preprocess.py` provides the input validation, resize, layout, and transform
helpers used by `preprocess`. Table 6-4 indexes them.

**Table 6-4. Functions in drpai/preprocess.py**

| Function | Category | Purpose |
|---|---|---|
| `ensure_numpy_array` | Validation | Asserts the input type. |
| `infer_hw` | Validation | Infers the height and the width across layouts. |
| `validate_input_size` | Validation | Checks the spatial size against the model input size. |
| `letterbox_resize` | Resize | Resizes preserving aspect ratio, then pads. |
| `direct_resize_if_needed` | Resize | Resizes ignoring aspect ratio. |
| `build_letterbox_transform` | Transform | Records the geometry for the inverse mapping. |
| `format_image_for_model` | Layout | Applies color order, scale, layout, and batch dimension in one pass. |
| `convert_to_chw_if_needed` | Layout | Transposes to channel-first layout. |
| `add_batch_dim_if_needed` | Layout | Prepends a batch axis. |

The `format_image_for_model` function performs the work of `convert_to_chw_if_needed` and
`add_batch_dim_if_needed` as part of its single pass, so a model that calls it does not call
those two functions. They remain available for a model that assembles its tensor in a different
order.

#### LetterboxResult

```python
@dataclass(frozen=True)
class LetterboxResult
```

Return type of `letterbox_resize`. Carries the padded image together with the geometry needed to
invert the resize. Table 6-5 lists the fields.

**Table 6-5. Fields of LetterboxResult**

| Field | Type | Description |
|---|---|---|
| `image` | `np.ndarray` | The resized and padded image at the target size. |
| `scale` | `float` | Isotropic factor applied to the source image. |
| `left` | `int` | Padding added on the left, in target pixels. |
| `top` | `int` | Padding added on the top, in target pixels. |
| `new_size` | `Tuple[int, int]` | Size of the resized content before padding, as (height, width). |

#### ensure_numpy_array

```python
ensure_numpy_array(input_data: object, *, name: str = "input_data") -> np.ndarray
```

Asserts that the input is a numpy array and returns it unchanged. Call it as the first statement
of `preprocess`, because the inherited validation in `BaseModel` executes only from `run`, which
the board runner does not call. Raises `TypeError` when the input is not a numpy array.
Table 6-6 lists the interface.

**Table 6-6. Interface of ensure_numpy_array**

| Item | Type | Description |
|---|---|---|
| `input_data` | `object` | Value to check. |
| `name` | `str` | Name used in the error message. |
| Return | `np.ndarray` | The same object, typed as an array. |

#### infer_hw

```python
infer_hw(data: np.ndarray) -> tuple[int, int]
```

Infers the height and the width of an image tensor whose layout is not known, handling HW, HWC,
CHW, NHWC, and NCHW. A trailing extent of 1 or 3 is treated as a channel axis. Raises
`ValueError` for an array with an unsupported number of dimensions. Table 6-7 lists the
interface.

**Table 6-7. Interface of infer_hw**

| Item | Type | Description |
|---|---|---|
| `data` | `np.ndarray` | Image tensor with two, three, or four dimensions. |
| Return | `tuple[int, int]` | The height and the width, in that order. |

#### validate_input_size

```python
validate_input_size(data: np.ndarray, input_size: Optional[Tuple[int, int]]) -> None
```

Checks that the spatial size of a tensor matches the configured model input size, and raises
`ValueError` when it does not. Use it after a resize as a guard against a configuration value
that disagrees with the compiled deployment. Table 6-8 lists the interface.

**Table 6-8. Interface of validate_input_size**

| Item | Type | Description |
|---|---|---|
| `data` | `np.ndarray` | Image tensor in any supported layout. |
| `input_size` | `Optional[Tuple[int, int]]` | Expected size as (height, width). A value of `None` skips the check. |
| Return | `None` | No return value. The function raises or returns silently. |

#### letterbox_resize

```python
letterbox_resize(input_data: np.ndarray, target_size: Tuple[int, int], *,
                 pad_value: float = 114.0) -> LetterboxResult
```

Resizes an image to the target size preserving aspect ratio, then pads the remaining border. The
content is scaled by a single factor and centered. Because the scale is isotropic, the result can
be inverted through `TransformParams`, which makes this the preferred strategy for a detector.
The resize is skipped when the size already matches, and the padding is skipped when the aspect
ratio already matches. Table 6-9 lists the interface.

**Table 6-9. Interface of letterbox_resize**

| Item | Type | Description |
|---|---|---|
| `input_data` | `np.ndarray` | Source image, HW or HWC. |
| `target_size` | `Tuple[int, int]` | Output size as (height, width). |
| `pad_value` | `float` | Fill value for the border. The value 114 matches the convention of the YOLO model family. |
| Return | `LetterboxResult` | The padded image and the geometry needed to invert the resize. See Table 6-5. |

#### direct_resize_if_needed

```python
direct_resize_if_needed(input_data: np.ndarray,
                        input_size: Optional[Tuple[int, int]]) -> np.ndarray
```

Resizes an image to the target size, ignoring aspect ratio. The horizontal and the vertical axes
are scaled independently, so the result cannot be inverted through `TransformParams`. A model
that uses this function maps coordinates back with two separate ratios. Select it only when the
compile-time calibration used squashed input. Table 6-10 lists the interface.

**Table 6-10. Interface of direct_resize_if_needed**

| Item | Type | Description |
|---|---|---|
| `input_data` | `np.ndarray` | Source image, HW or HWC. |
| `input_size` | `Optional[Tuple[int, int]]` | Target size as (height, width). A value of `None` returns the input unchanged. |
| Return | `np.ndarray` | The resized image. Returns the input unchanged when the size already matches, when OpenCV is unavailable, or when the layout is not a plain two-dimensional or three-dimensional image. |

#### build_letterbox_transform

```python
build_letterbox_transform(orig_w: int, orig_h: int, *, scale: float,
                          left: int, top: int) -> TransformParams
```

Builds the inverse-mapping parameters for a letterbox preprocess. Call it in `preprocess` with
the fields of the `LetterboxResult`, store the return value on the model instance, and pass that
value to `map_coordinates_to_original` in `postprocess`. Table 6-11 lists the interface.

**Table 6-11. Interface of build_letterbox_transform**

| Item | Type | Description |
|---|---|---|
| `orig_w` | `int` | Source image width in pixels. |
| `orig_h` | `int` | Source image height in pixels. |
| `scale` | `float` | Isotropic resize factor, from `LetterboxResult.scale`. |
| `left` | `int` | Left padding, from `LetterboxResult.left`. |
| `top` | `int` | Top padding, from `LetterboxResult.top`. |
| Return | `TransformParams` | A whole-frame software letterbox transform, with the region of interest covering the full source image. |

#### format_image_for_model

```python
format_image_for_model(image: np.ndarray, *, scale: Optional[float], to_chw: bool,
                       add_batch_dim: bool, input_color_space: str = "rgb",
                       model_color_space: str = "rgb") -> np.ndarray
```

Converts an image into the model tensor layout. The color swap, the conversion to 32-bit float,
the scaling, the transpose to channel-first layout, and the batch dimension are combined into a
single pass that writes directly into one preallocated buffer on the common path. Prefer it over
a local chain of `astype`, `transpose`, and multiply operations, because preprocessing runs
inside the measured latency window where the intermediate copies are visible. Raises
`ValueError` when either color space value is not `"rgb"` or `"bgr"`. Table 6-12 lists the
interface.

**Table 6-12. Interface of format_image_for_model**

| Item | Type | Description |
|---|---|---|
| `image` | `np.ndarray` | Source image, HWC with one or three channels, or a tensor already in channel-first layout. |
| `scale` | `Optional[float]` | Multiplicative factor, such as 1/255 for a deployment compiled with normalized input. A value of `None` or 1.0 skips the multiply. |
| `to_chw` | `bool` | Transposes to channel-first layout. |
| `add_batch_dim` | `bool` | Prepends a batch axis of 1 to a three-dimensional result. |
| `input_color_space` | `str` | Channel order of `image`, `"rgb"` or `"bgr"`. The board runner supplies RGB. |
| `model_color_space` | `str` | Channel order the compiled deployment expects. The channels are reversed when the two values differ. |
| Return | `np.ndarray` | A 32-bit float tensor in the requested layout. |

#### convert_to_chw_if_needed

```python
convert_to_chw_if_needed(data: np.ndarray, *, enabled: bool = True) -> np.ndarray
```

Transposes an image tensor to channel-first layout when it is not already in that layout. The
current layout is detected from the axis whose extent is 3, so calling the function on a tensor
already in channel-first layout has no effect. Raises `ValueError` when the layout cannot be
identified. Table 6-13 lists the interface.

**Table 6-13. Interface of convert_to_chw_if_needed**

| Item | Type | Description |
|---|---|---|
| `data` | `np.ndarray` | Image tensor, three-dimensional as HWC or CHW, or four-dimensional as NHWC or NCHW. |
| `enabled` | `bool` | A value of `False` returns the input unchanged. |
| Return | `np.ndarray` | The tensor in CHW or NCHW layout. |

#### add_batch_dim_if_needed

```python
add_batch_dim_if_needed(data: np.ndarray, *, enabled: bool = True) -> np.ndarray
```

Prepends a batch axis of 1 to a three-dimensional tensor. Table 6-14 lists the interface.

**Table 6-14. Interface of add_batch_dim_if_needed**

| Item | Type | Description |
|---|---|---|
| `data` | `np.ndarray` | Image tensor. Only a three-dimensional tensor is modified. |
| `enabled` | `bool` | A value of `False` returns the input unchanged. |
| Return | `np.ndarray` | A four-dimensional tensor, or the input unchanged when it was not three-dimensional. |

### 6.3 Numerical Operations

The module `drpai/ops.py` provides the activation, thresholding, and suppression helpers used by
`postprocess`. Table 6-15 indexes them.

**Table 6-15. Functions in drpai/ops.py**

| Function | Category | Purpose |
|---|---|---|
| `sigmoid` | Activation | Applies the logistic sigmoid, with optional input clipping. |
| `softmax` | Activation | Applies a numerically stable softmax along one axis. |
| `probability_to_logit_threshold` | Threshold | Converts a probability threshold into a logit threshold. |
| `score_threshold_with_mode` | Threshold | Thresholds scores in the probability, logit, or detected domain. |
| `nms_xyxy` | Suppression | Applies class-agnostic non-maximum suppression. |
| `batched_nms_xyxy` | Suppression | Applies class-aware non-maximum suppression. |
| `filter_boxes_min_size` | Cleanup | Removes boxes below a minimum size. |
| `clip_boxes_xyxy` | Cleanup | Clamps boxes to the image bounds. |

#### sigmoid

```python
sigmoid(values: np.ndarray, *, clip: Optional[float] = None) -> np.ndarray
```

Applies the logistic sigmoid element-wise. Supply `clip` when the input contains wide-range
logits, because clipping the magnitude before exponentiation avoids an overflow warning without
changing the result to available precision. Table 6-16 lists the interface.

**Table 6-16. Interface of sigmoid**

| Item | Type | Description |
|---|---|---|
| `values` | `np.ndarray` | Input array of any shape. |
| `clip` | `Optional[float]` | Symmetric magnitude limit applied before exponentiation. The value 30.0 clips to the range -30 to 30. A value of `None` disables clipping. |
| Return | `np.ndarray` | A 32-bit float array of the same shape, with values in the range 0 to 1. An empty input returns an empty array. |

#### softmax

```python
softmax(values: np.ndarray, axis: int = -1) -> np.ndarray
```

Applies a numerically stable softmax along one axis. The maximum is subtracted before
exponentiation and a small epsilon is added to the denominator, so the result is finite for any
finite input. Use it for a model whose class scores are mutually exclusive, in place of a
per-class sigmoid. Table 6-17 lists the interface.

**Table 6-17. Interface of softmax**

| Item | Type | Description |
|---|---|---|
| `values` | `np.ndarray` | Input array. |
| `axis` | `int` | Axis to normalize over. The default is the last axis. |
| Return | `np.ndarray` | A 32-bit float array of the same shape, summing to approximately 1 along `axis`. |

#### probability_to_logit_threshold

```python
probability_to_logit_threshold(threshold: float) -> float
```

Converts a probability threshold into the equivalent logit threshold. Because the sigmoid is
monotonic, comparing raw logits against the converted threshold selects the same candidates as
converting every candidate first, at lower cost. Table 6-18 lists the interface.

**Table 6-18. Interface of probability_to_logit_threshold**

| Item | Type | Description |
|---|---|---|
| `threshold` | `float` | Probability in the range 0 to 1. |
| Return | `float` | The corresponding logit. The value saturates to the negative or the positive 32-bit float maximum for an input at or beyond 0.0 and 1.0, so the comparison remains well defined instead of producing infinity. |

#### score_threshold_with_mode

```python
score_threshold_with_mode(max_pred: np.ndarray, *, score_threshold: float, mode: int,
                          auto_detect_score_domain: bool = True,
                          sigmoid_clip: Optional[float] = None
                          ) -> tuple[np.ndarray, np.ndarray]
```

Thresholds candidate scores, handling both the probability domain and the logit domain. Whether a
compiled deployment emits probabilities or raw logits depends on where the activation ended up
during compilation, so the domain is selectable rather than assumed. Use mode 2 when the domain
is not known. Table 6-19 lists the interface.

**Table 6-19. Interface of score_threshold_with_mode**

| Item | Type | Description |
|---|---|---|
| `max_pred` | `np.ndarray` | Per-candidate score, shape (N,). |
| `score_threshold` | `float` | Cutoff, expressed in the probability domain for every mode. |
| `mode` | `int` | Score domain of `max_pred`. See Table 6-20. |
| `auto_detect_score_domain` | `bool` | Enables the range check used by mode 2. A value of `False` makes mode 2 always take the logit path. |
| `sigmoid_clip` | `Optional[float]` | Passed to `sigmoid` to bound the input magnitude. |
| Return | `tuple[np.ndarray, np.ndarray]` | The probabilities and the surviving indices. The first element is the full length-N score array converted to the probability domain, so the caller can index scores without repeating the conversion. The second element holds the indices that exceed the threshold. |

Table 6-20 lists the accepted values of the `mode` argument.

**Table 6-20. Values of the mode argument**

| Value | Behavior |
|---|---|
| 0 | The values are probabilities and are compared directly. |
| 1 | The values are logits. The sigmoid is applied, then the comparison is made. |
| 2 | Automatic. The probability domain is used when the input lies within the range 0 to 1 and `auto_detect_score_domain` is set. Otherwise the input is treated as logits and compared against the converted threshold. |

#### nms_xyxy

```python
nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]
```

Applies class-agnostic non-maximum suppression, in which every box competes with every other box
regardless of class. Select it for a single-class detector, or for a model in which two classes
cannot legitimately overlap. Table 6-21 lists the interface.

**Table 6-21. Interface of nms_xyxy**

| Item | Type | Description |
|---|---|---|
| `boxes` | `np.ndarray` | Candidate boxes, shape (N, 4) as (x1, y1, x2, y2). |
| `scores` | `np.ndarray` | Confidence per box, shape (N,). |
| `iou_threshold` | `float` | A box overlapping a kept box by more than this Intersection over Union value is discarded. |
| Return | `list[int]` | Indices of the kept boxes, ordered by descending score. Empty for an empty input. |

#### batched_nms_xyxy

```python
batched_nms_xyxy(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                 iou_threshold: float) -> list[int]
```

Applies class-aware non-maximum suppression. Suppression occurs independently within each class,
so two overlapping boxes of different classes both survive. Select it for a multiple-class
detector. Table 6-22 lists the interface.

**Table 6-22. Interface of batched_nms_xyxy**

| Item | Type | Description |
|---|---|---|
| `boxes` | `np.ndarray` | Candidate boxes, shape (N, 4) as (x1, y1, x2, y2). |
| `scores` | `np.ndarray` | Confidence per box, shape (N,). |
| `labels` | `np.ndarray` | Class identifier per box, shape (N,). Defines the suppression groups. |
| `iou_threshold` | `float` | A box overlapping a kept box of the same class by more than this Intersection over Union value is discarded. |
| Return | `list[int]` | Deduplicated indices of the kept boxes, sorted by descending score across all classes. Empty for an empty input. |

#### filter_boxes_min_size

```python
filter_boxes_min_size(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, *,
                      min_size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

Removes boxes narrower or shorter than a minimum size, discarding the degenerate and sub-pixel
boxes that survive decoding but cannot be real detections. Table 6-23 lists the interface.

**Table 6-23. Interface of filter_boxes_min_size**

| Item | Type | Description |
|---|---|---|
| `boxes` | `np.ndarray` | Boxes to filter, shape (N, 4) as (x1, y1, x2, y2). |
| `scores` | `np.ndarray` | Confidence per box, shape (N,). |
| `labels` | `np.ndarray` | Class identifier per box, shape (N,). |
| `min_size` | `float` | Minimum width and height in pixels. A box must satisfy both. |
| Return | `tuple[np.ndarray, np.ndarray, np.ndarray]` | The boxes, the scores, and the labels restricted to the surviving rows. The inputs are returned unchanged when nothing is removed, so the common case costs no copy. |

#### clip_boxes_xyxy

```python
clip_boxes_xyxy(boxes: np.ndarray, *, width: float, height: float) -> np.ndarray
```

Clamps boxes to the image bounds. A model that maps coordinates with
`map_coordinates_to_original` does not need this function, because that function clamps as part
of the mapping. Use it in a model that maps coordinates manually. Table 6-24 lists the interface.

**Table 6-24. Interface of clip_boxes_xyxy**

| Item | Type | Description |
|---|---|---|
| `boxes` | `np.ndarray` | Boxes to clip, shape (N, 4) as (x1, y1, x2, y2). |
| `width` | `float` | Image width in pixels. |
| `height` | `float` | Image height in pixels. |
| Return | `np.ndarray` | A new 32-bit float array with every coordinate clamped to the range 0 to width minus 1, or 0 to height minus 1. The input is not modified. |

### 6.4 Coordinate Mapping

The module `drpai/utils.py` provides the inverse mapping described in section 5.3.

#### TransformParams

```python
@dataclass
class TransformParams
```

Records the preprocessing geometry that `postprocess` needs in order to return coordinates in
original image space. Construct it with `build_letterbox_transform` rather than field by field.
Table 6-25 lists the fields.

**Table 6-25. Fields of TransformParams**

| Field | Type | Description |
|---|---|---|
| `original_size` | `Tuple[float, float]` | Source image size as (width, height) in pixels. |
| `original_roi` | `Tuple[float, float, float, float]` | Region of the source image that was fed to preprocessing, as (x, y, width, height). The full frame for a whole-image model. |
| `original_scale` | `float` | Scale applied to reach the region of interest. Used only when `sw_preprocess` is `False`. |
| `preprocessed_roi` | `Tuple[float, float, float, float]` | Destination region within the model input, as (x, y, width, height). Used only when `sw_preprocess` is `False`. |
| `preprocessed_roi_scale` | `float` | Isotropic resize factor from region pixels to model input pixels. Treated as 1.0 when the value is zero. |
| `preprocessed_roi_padding` | `Tuple[float, float, float, float]` | Padding added when fitting the region into the model input, as (left, top, right, bottom). Only the left and the top values affect the inverse mapping. |
| `sw_preprocess` | `bool` | A value of `True` selects the pad-then-unscale inverse used for software preprocessing. A value of `False` selects the hardware-preprocessing inverse. |
| `processed` | `bool` | A value of `False` marks the coordinates as already in original space, and `map_coordinates_to_original` passes them through unchanged. |

The `preprocessed_roi_scale` field is a single isotropic scalar. The dataclass therefore
describes an aspect-preserving letterbox but not a direct resize whose horizontal and vertical
scales differ. See section 5.3.

#### map_coordinates_to_original

```python
map_coordinates_to_original(x: np.ndarray, y: np.ndarray,
                            params: TransformParams) -> tuple[np.ndarray, np.ndarray]
```

Maps coordinates from model input space to original image space by inverting the geometry
recorded in `params`. For software preprocessing the function removes the letterbox padding,
undoes the resize, adds the region offset, and clamps to the image bounds. Every result the
toolchain reports passes through this function or an equivalent, because the prediction contract
requires absolute pixels in original image space. Table 6-26 lists the interface.

**Table 6-26. Interface of map_coordinates_to_original**

| Item | Type | Description |
|---|---|---|
| `x` | `np.ndarray` | Horizontal coordinates in model input space, any shape. |
| `y` | `np.ndarray` | Vertical coordinates in model input space, matching the shape of `x`. |
| `params` | `TransformParams` | Geometry recorded during preprocessing. |
| Return | `tuple[np.ndarray, np.ndarray]` | The horizontal and the vertical coordinates as 32-bit float arrays in original image pixels, clamped to the image bounds. The inputs are returned unchanged when `params.processed` is `False`. |

Transform corner points rather than a center point and a size, as shown in section 5.3.

### 6.5 Debug Tracing

The module `drpai/debug.py` provides the tracing helpers. Tracing produces no output unless the
`DEBUG` environment variable is set to an affirmative value, which the board runner controls from
the `debug` value in the run entry. Leaving the calls in place therefore costs nothing in a
normal run.

#### log_tensor_debug

```python
log_tensor_debug(name: str, arr: Any, *, model: Optional[str] = None,
                 task: Optional[str] = None, max_elements: int = 8,
                 decimals: int = 4) -> None
```

Logs a compact numeric summary of a tensor: the shape, the data type, the number of dimensions,
the element count, the minimum, the maximum, the mean, the standard deviation, the 1st, 50th, and
99th percentiles, and a short sample of leading values. For a four-dimensional tensor the
function also reports the per-channel means, assuming that axis 1 is the channel axis. The
function never raises, so a call left in a decoding path cannot turn a numerical problem into a
crash. Table 6-27 lists the interface.

**Table 6-27. Interface of log_tensor_debug**

| Item | Type | Description |
|---|---|---|
| `name` | `str` | Label for the traced value, such as the decoding step. |
| `arr` | `Any` | Value to summarize. Any object that `np.asarray` accepts. A value that cannot be converted is reported as such instead of raising. |
| `model` | `Optional[str]` | Model name recorded in the trace line. |
| `task` | `Optional[str]` | Task name recorded in the trace line. |
| `max_elements` | `int` | Number of leading values to include in the sample. |
| `decimals` | `int` | Decimal places used to format the numeric values. An invalid value falls back to 4. |
| Return | `None` | No return value. The summary is printed and logged at debug level. |

Supply `model` and `task` on every call, so that a trace from a multiple-model run identifies its
source.

#### log_debug_message

```python
log_debug_message(message: str) -> None
```

Logs one message when tracing is enabled. Use it for control-flow facts that a tensor summary
does not convey, such as which decoding branch was taken. Table 6-28 lists the interface.

**Table 6-28. Interface of log_debug_message**

| Item | Type | Description |
|---|---|---|
| `message` | `str` | Text to log. |
| Return | `None` | No return value. |

#### is_debug_enabled

```python
is_debug_enabled() -> bool
```

Reports whether tracing is enabled. The function rechecks the environment and the command line on
each call, so tracing enabled after module import is still detected. Use it to guard an expensive
diagnostic computation that would otherwise run in a normal run. Returns `True` when tracing is
enabled.

#### set_debug_enabled

```python
set_debug_enabled(enabled: bool) -> None
```

Enables or disables tracing at run time, independently of the environment variable. Table 6-29
lists the interface.

**Table 6-29. Interface of set_debug_enabled**

| Item | Type | Description |
|---|---|---|
| `enabled` | `bool` | A value of `True` enables tracing. A value of `False` disables it. |
| Return | `None` | No return value. |

---

## 7. Registration and Configuration

### 7.1 Declaration Points

Table 7-1 lists each declaration point, the required edit, and the failure that results when
the edit is omitted. The model name is declared in several locations by design, because the
host validates the settings file before contacting the board and cannot import the registry to
do so. The registry imports the vendor runtime, which exists only on the board.

**Table 7-1. Model declaration points**

| No. | File | Required edit | Result when omitted |
|---|---|---|---|
| 1 | `drpai/models/__init__.py` | Import the classes and add a `ModelRegistry.register_model` call with the preprocess and postprocess configuration classes. | The board raises `KeyError: Model 'my_model' is not registered`. |
| 2 | `apps/board_runner/task_map.py` | Add the entry to `MODEL_TO_TASK`, which selects the metric family. | The host raises `ValueError: Unsupported model` while building the job manifest. |
| 3 | `cli/config.py` | Add the name to `VALID_MODELS`. | The host raises `ConfigError: unsupported model` before any other validation runs. |
| 4 | `models_config.yaml` | Add an entry with `names` and the tuning overrides. | The model runs with the dataclass defaults and reports numeric class identifiers instead of class names. |
| 5 | `apps/drpai_demo/utility.py` | Add the entry to `MODEL_TASK_MAP`. Optional. | No functional effect. The `draw_result` function dispatches on the result type first and consults the map only for a result that is not one of the three dataclasses. |

Registration occurs at import time. The `drpai/__init__.py` module imports `drpai.models`, whose
`__init__.py` executes the `register_model` calls. Registering a name twice raises `KeyError`, so
a duplicated registration block fails immediately instead of overriding the earlier entry.

### 7.2 Model Tuning Entry

Add one entry to `models_config.yaml` for each trained weight set, not for each architecture. The
registered name identifies the model class, while the entry key identifies a specific trained
model with its own labels and thresholds. A run selects the entry with `model_key`.

```yaml
models:
  my_model_thing_detector:
    names:                       # Class identifier to class name.
      0: thing
      1: other_thing
    preprocess:                  # Keys must be fields of the preprocess dataclass.
      scale: 0.00392156862       # 1/255. This deployment was compiled with normalized input.
    postprocess:                 # Keys must be fields of the postprocess dataclass.
      score_threshold: 0.30
      iou_threshold: 0.45
      max_detections: 50
```

Keep the `score_threshold` value aligned with the `conf_thres` value of the run. The two
thresholds stack and the higher value governs, so a mismatch makes a change to either threshold
appear to have no effect. See section 5.4 of CONTRACTS.md.

In evaluation mode the label map comes from the `classes` list of the ground-truth dataset
instead of from `names`, so the class identifiers must agree between the two. The tuning
overrides continue to come from this entry.

### 7.3 Run Entry

Add a run to `settings.json`:

```jsonc
{
  "name": "my_model",
  "model": "my_model",                       // Registered name.
  "model_key": "my_model_thing_detector",    // Key in models_config.yaml.
  "model_path": "/absolute/path/to/compiled_deployment",
  "detection": { "images": ["path/to/one.jpg"] },
  "evaluation": { "dataset": "datasets_ground_truth/my_dataset" }
}
```

Detection mode requires only the image list. Evaluation mode requires a ground-truth dataset
that follows the contract in section 2 of CONTRACTS.md, in which every image filename stem
equals its sample identifier. Detection mode alone is sufficient to bring a model up, so author
the dataset after the coordinates are confirmed correct.

---

## 8. Bring-Up and Verification

### 8.1 Verification Sequence

Table 8-1 lists the verification steps in order. Each step is ordered so that a failure has one
plausible cause.

**Table 8-1. Verification sequence**

| No. | Action | Confirms |
|---|---|---|
| 1 | Run `python3 -c "from drpai import ModelRegistry; print(ModelRegistry.list_models())"`. | Imports and registration. Requires no board and no compiled artifacts. |
| 2 | Run `python3 drpai.py --dry-run --run my_model`. | Settings parsing, the two name lists, model key resolution, and every path. |
| 3 | Run `python3 drpai.py --mode detection --run my_model` with one image. | The model loads on the board, the tensor shapes are as expected, and one result is produced end to end. |
| 4 | Inspect the overlay in `reports/my_model/detection/visualizations/`. | Coordinate mapping. |
| 5 | Set `debug` to `true` in the run entry and repeat step 3. | The per-stage tensor trace, when step 3 or step 4 disagrees with expectation. |
| 6 | Run `python3 drpai.py --mode evaluation --run my_model`. | Accuracy metrics against ground truth. |
| 7 | Read `profiling_report.md`. | The latency division across the three stages. |

Step 4 is the step that cannot be replaced by a metric. A coordinate mapping fault and an
unsuitable threshold both appear as poor accuracy, and only the overlay distinguishes them.
Inspect the overlay before adjusting any threshold.

Board-side tracebacks are preserved without modification at
`reports/<run>/<mode>/board_stderr.log`. For the exit code of each failure class, see section 7
of ARCHITECTURE.md.

### 8.2 Verification Flow

Figure 8-1 shows the verification sequence and the corrective action for each failure.

```plantuml
@startuml custom_model_verification
title Custom model - verification flow

skinparam shadowing false

start
:ModelRegistry.list_models();
if (name present?) then (no)
  :Correct the registration
  (Table 7-1, point 1);
  stop
else (yes)
endif

:drpai.py --dry-run --run my_model;
if (plan printed?) then (no)
  :Correct VALID_MODELS,
  MODEL_TO_TASK, the model key,
  or the paths
  (Table 7-1, points 2 to 4);
  stop
else (yes)
endif

:drpai.py --mode detection
--run my_model, one image;
if (result produced?) then (no)
  :Read board_stderr.log.
  Correct the tensor shape
  assumption or the model load
  configuration;
  stop
else (yes)
endif

:Inspect the rendered overlay;
if (boxes on the object at
original resolution?) then (no)
  if (boxes present but
  mispositioned?) then (yes)
    :Correct the coordinate
    mapping (section 5.3);
  else (no)
    :Enable debug and review the
    tensor trace. Correct the
    preprocessing or the score
    domain;
  endif
  stop
else (yes)
endif

:Author the ground-truth dataset;
:drpai.py --mode evaluation
--run my_model;
:Review the accuracy metrics
and the profiling report;
stop
@enduml
```

*Figure 8-1. Verification flow with corrective actions*

---

## 9. Worked Example

### 9.1 Model Assumptions

The example implements a detector with the properties listed in Table 9-1. Substitute the
values of the target model.

**Table 9-1. Assumptions of the example model**

| Property | Value |
|---|---|
| Input tensor | (1, 3, 640, 640), 32-bit float, channel-first, RGB, value range 0 to 255. |
| Output tensors | One tensor of shape (1, N, 5 + num_classes). |
| Output semantics per candidate | Four box values as (cx, cy, w, h) in model input pixels, one objectness logit, and one logit per class. |
| Preprocessing at training time | Letterbox, preserving aspect ratio, padding value 114. |

The example assumes that the box values are already expressed in model input pixels, so no
stride or grid decoding is required. A model that emits offsets relative to a feature-map cell
requires that decoding in step 3 of Table 5-1. See `drpai/models/yolox.py` for a multiple-scale
example.

### 9.2 Complete Implementation

```python
# drpai/models/my_model.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from ..drp_model import BaseModel
from ..types import Detections
from ..debug import log_tensor_debug
from ..ops import batched_nms_xyxy, filter_boxes_min_size, sigmoid
from ..preprocess import (
    build_letterbox_transform,
    ensure_numpy_array,
    format_image_for_model,
    letterbox_resize,
)
from ..utils import TransformParams, map_coordinates_to_original


@dataclass
class MyModelPreprocessConfig:
    # Model input size as (height, width), matching the compiled deployment.
    input_size: Optional[Tuple[int, int]] = (640, 640)
    # The board runner supplies RGB. This deployment was compiled for RGB.
    input_color_space: str = "rgb"
    model_color_space: str = "rgb"
    to_chw: bool = True
    add_batch_dim: bool = True
    # 1.0 because the deployment was compiled without input normalization.
    scale: float = 1.0
    # 114 matches the padding value used during training.
    pad_value: float = 114.0


@dataclass
class MyModelPostprocessConfig:
    score_threshold: float = 0.30
    iou_threshold: float = 0.45
    # Removes sub-pixel boxes that survive decoding but cannot be real detections.
    min_box_size: float = 4.0
    # None disables the cap.
    max_detections: Optional[int] = 100


class MyModel(BaseModel):
    """Detector with a single decoded output tensor of shape (1, N, 5 + num_classes)."""

    def __init__(
        self,
        *,
        runtime: Optional[Any] = None,
        config: Optional[MyModelPreprocessConfig] = None,
        post_config: Optional[MyModelPostprocessConfig] = None,
        model_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        # Assign before super().__init__() and use these exact attribute names, because
        # the board runner resolves the override targets by name.
        self.config = config or MyModelPreprocessConfig()
        self.post_config = post_config or MyModelPostprocessConfig()
        self._transform: Optional[TransformParams] = None
        super().__init__(
            preprocessor=None,
            postprocessor=None,
            runtime=runtime,
            model_metadata=model_metadata,
        )

    def preprocess(self, input_data: Any) -> np.ndarray:
        # Validate here. The inherited validation runs only from BaseModel.run(), which
        # the board runner does not call.
        input_arr = ensure_numpy_array(input_data)
        if self.config.input_size is None:
            raise ValueError("MyModelPreprocessConfig.input_size must be set")

        target_h, target_w = self.config.input_size
        orig_h, orig_w = int(input_arr.shape[0]), int(input_arr.shape[1])

        lb = letterbox_resize(
            input_arr, (target_h, target_w), pad_value=float(self.config.pad_value)
        )
        data = format_image_for_model(
            lb.image,
            scale=self.config.scale,
            to_chw=bool(self.config.to_chw),
            add_batch_dim=bool(self.config.add_batch_dim),
            input_color_space=self.config.input_color_space,
            model_color_space=self.config.model_color_space,
        )

        # postprocess() receives only the output tensor, so the geometry needed to invert
        # this resize is recorded on the instance.
        self._transform = build_letterbox_transform(
            orig_w, orig_h, scale=lb.scale, left=lb.left, top=lb.top
        )
        log_tensor_debug("model_input", data, model="my_model", task="detection")
        return data

    def postprocess(self, model_output: Any) -> Detections:
        # Step 1. Interpret the tensor. A single-output model arrives as a bare array
        # because DRPAIRuntime.infer() unwraps a one-element list.
        if isinstance(model_output, (list, tuple)):
            if not model_output:
                raise ValueError("MyModel postprocess received an empty output list")
            model_output = model_output[0]
        arr = np.asarray(model_output, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError(
                f"MyModel output must be (1, N, 5 + num_classes), got {np.shape(model_output)}"
            )
        log_tensor_debug("raw_output", arr, model="my_model", task="detection")

        # Step 2. Convert to the probability domain and threshold before any per-box work.
        objectness = sigmoid(arr[:, 4])
        class_probabilities = sigmoid(arr[:, 5:])
        class_ids = np.argmax(class_probabilities, axis=1).astype(np.int64)
        confidence = objectness * np.max(class_probabilities, axis=1)
        keep = np.flatnonzero(confidence >= float(self.post_config.score_threshold))
        if keep.size == 0:
            return self._empty()

        # Step 3. Decode the geometry to xyxy in model input pixels.
        centers = arr[keep, 0:2]
        sizes = arr[keep, 2:4]
        boxes = np.empty((keep.size, 4), dtype=np.float32)
        boxes[:, 0:2] = centers - sizes * 0.5
        boxes[:, 2:4] = centers + sizes * 0.5
        scores = confidence[keep].astype(np.float32)
        labels = class_ids[keep]

        # Step 4. Remove degenerate boxes.
        boxes, scores, labels = filter_boxes_min_size(
            boxes, scores, labels, min_size=float(self.post_config.min_box_size)
        )
        if boxes.shape[0] == 0:
            return self._empty()

        # Step 5. Class-aware NMS, applied in model input space where it is cheaper.
        kept = batched_nms_xyxy(
            boxes, scores, labels, float(self.post_config.iou_threshold)
        )
        if not kept:
            return self._empty()
        boxes, scores, labels = boxes[kept], scores[kept], labels[kept]

        # Step 6. Map to original image space. Corner points are transformed
        # individually, because scaling the width and the height alone is correct only
        # while the padding is symmetric and the region offset is zero.
        if self._transform is not None:
            x1, y1 = map_coordinates_to_original(boxes[:, 0], boxes[:, 1], self._transform)
            x2, y2 = map_coordinates_to_original(boxes[:, 2], boxes[:, 3], self._transform)
            boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        # Step 7 is unnecessary. map_coordinates_to_original() clamps to the image bounds.

        # Step 8. Cap the count and construct the result.
        limit = self.post_config.max_detections
        if limit is not None and boxes.shape[0] > int(limit):
            order = np.argsort(scores)[::-1][: int(limit)]
            boxes, scores, labels = boxes[order], scores[order], labels[order]

        log_tensor_debug("final_boxes", boxes, model="my_model", task="detection")
        return Detections(boxes=boxes, scores=scores, labels=labels)

    @staticmethod
    def _empty() -> Detections:
        # A zero-length result is valid downstream. None raises and fails the whole job.
        return Detections(
            boxes=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
            labels=np.zeros((0,), dtype=np.int64),
        )
```

### 9.3 Registration and Configuration

Add the registration to `drpai/models/__init__.py`:

```python
from .my_model import (
    MyModel,
    MyModelPreprocessConfig,
    MyModelPostprocessConfig,
)

ModelRegistry.register_model(
    "my_model",
    MyModel,
    preprocess_config_cls=MyModelPreprocessConfig,
    postprocess_config_cls=MyModelPostprocessConfig,
)
```

Add the task mapping to `MODEL_TO_TASK` in `apps/board_runner/task_map.py`:

```python
    "my_model": "detection",
```

Add the name to `VALID_MODELS` in `cli/config.py`:

```python
VALID_MODELS = {"hrnetv2", "mediapipe", "my_model", "yolov8_detect", "yolov8_obb", "yolox"}
```

Add the tuning entry to `models_config.yaml` and the run entry to `settings.json` as shown in
section 7.2 and section 7.3, then verify with the sequence in section 8.1.

---

## 10. Troubleshooting

Table 10-1 lists the failure modes specific to adding a model.

**Table 10-1. Symptoms and causes**

| Symptom | Cause |
|---|---|
| `KeyError: Model 'my_model' is not registered` | The `register_model` call is absent from `drpai/models/__init__.py`. |
| `ConfigError: unsupported model` | The name is absent from `VALID_MODELS` in `cli/config.py`. |
| `ValueError: Unsupported model` from the job builder | The name is absent from `MODEL_TO_TASK` in `apps/board_runner/task_map.py`. |
| `Unknown postprocess override key(s)` | A YAML key is not a field of the dataclass. The message lists the valid field names. |
| Overrides in `models_config.yaml` have no effect | The configuration attributes are not named `config` and `post_config`. |
| `AttributeError` on the output object in `postprocess` | A single-output model was assumed to return a list. `DRPAIRuntime.infer` unwraps a one-element list. |
| Boxes are consistently offset or scaled incorrectly | Coordinate mapping. A direct resize was passed through `map_coordinates_to_original`, which applies the scale of one axis to both. |
| Boxes are correct in shape but small relative to the image | The coordinates were returned in model input space. The mapping step is absent. |
| Tensors appear reasonable but accuracy is near zero | Preprocessing disagrees with the compile-time specification, most often the normalization factor or the channel order. |
| Every candidate is detected, or none is | The score domain is wrong. Logits were treated as probabilities, or the reverse. Use `score_threshold_with_mode`. |
| A change to `score_threshold` has no effect | The `conf_thres` value of the run is higher and governs. See section 5.4 of CONTRACTS.md. |
| The first model succeeds and the second fails to load | `close()` was overridden without releasing the MERA resources. |
| Preprocess latency dominates the total | A local chain of `astype` and `transpose` operations was used instead of `format_image_for_model`. |
| The first image reports a much higher latency than the others | Construction work was deferred into the first `preprocess` call. |

---

## Related Documents

| Document | Contents |
|---|---|
| README.md | Project overview, host and board environment setup, and quick start. |
| ARCHITECTURE.md | Host and board split, component responsibilities, the `drpai` class diagram, measurement windows, and exit codes. |
| CONTRACTS.md | Result payload formats, ground-truth dataset formats, the job manifest, the profiling schema, and metric definitions. |
| USAGE.md | Settings file reference, command-line reference, worked examples, output layout, and troubleshooting. |
