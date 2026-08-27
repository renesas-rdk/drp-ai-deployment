from .yolov8_detect import (
    YOLOv8Model,
    YOLOv8PreprocessConfig,
    YOLOv8PostprocessConfig,
)
from .hrnetv2 import (
    HRNetV2Model,
    HRNetV2PreprocessConfig,
    HRNetV2PostprocessConfig,
)
from .yolov8_obb import (
    YOLOv8OBBModel,
    YOLOv8OBBPreprocessConfig,
    YOLOv8OBBPostprocessConfig,
)
from .yolox import (
    YOLOXModel,
    YOLOXPreprocessConfig,
    YOLOXPostprocessConfig,
)
from .mediapipe import (
    MediaPipeHandLandmarkModel,
    MediaPipePreprocessConfig,
    MediaPipePostprocessConfig,
)

from ..model_registry import ModelRegistry

ModelRegistry.register_model(
    "hrnetv2",
    HRNetV2Model,
    preprocess_config_cls=HRNetV2PreprocessConfig,
    postprocess_config_cls=HRNetV2PostprocessConfig,
)
ModelRegistry.register_model(
    "mediapipe",
    MediaPipeHandLandmarkModel,
    preprocess_config_cls=MediaPipePreprocessConfig,
    postprocess_config_cls=MediaPipePostprocessConfig,
)
ModelRegistry.register_model(
    "yolov8_detect", YOLOv8Model,
    preprocess_config_cls=YOLOv8PreprocessConfig,
    postprocess_config_cls=YOLOv8PostprocessConfig,
)
ModelRegistry.register_model(
    "yolov8_obb",
    YOLOv8OBBModel,
    preprocess_config_cls=YOLOv8OBBPreprocessConfig,
    postprocess_config_cls=YOLOv8OBBPostprocessConfig,
)
ModelRegistry.register_model(
    "yolox",
    YOLOXModel,
    preprocess_config_cls=YOLOXPreprocessConfig,
    postprocess_config_cls=YOLOXPostprocessConfig,
)
