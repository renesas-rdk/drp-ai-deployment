"""Layout check and tensor metadata for RUHMI 3.0 (DRP-AI Translator i8) model folders.

The host preflight and the board runtime share this module, so a folder that
passes on the host also loads on the board.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np
import yaml

# Every file that DrpAiRuntimeWrapper::LoadModel() opens, apart from prepost_*.yaml.
REQUIRED_FILES: tuple[str, ...] = (
    "addr_map.txt",
    "data_in_list.txt",
    "data_out_list.txt",
    "drp_param_info.txt",
    "drp_config.mem",
    "drp_desc.bin",
    "drp_param.bin",
    "aimac_desc.bin",
    "aimac_cmd.bin",
    "aimac_param_desc.bin",
    "aimac_param_cmd.bin",
    "weight.bin",
)

_RUHMI2_FILES = ("mera.plan", "deploy.json")

_YAML_TYPES = {"fp32": "float32", "fp16": "float16", "int32": "int32", "int64": "int64"}


class ModelDirError(ValueError):
    pass


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    order: str
    dtype: str

    @property
    def size(self) -> int:
        return int(prod(self.shape))

    @property
    def np_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)

    @property
    def nbytes(self) -> int:
        return self.size * self.np_dtype.itemsize

    @property
    def result_shape(self) -> tuple[int, ...]:
        """Shape returned to postprocess code, which expects a batch dimension on CHW maps."""
        if self.order == "CHW" and len(self.shape) == 3:
            return (1,) + self.shape
        return self.shape


def validate(model_dir: str | Path) -> Path:
    """Check the folder layout and return the path of its prepost YAML file.

    Raises:
        ModelDirError: If the folder is missing, is a RUHMI 2.x folder, has no
            or several `prepost_*.yaml` files, or lacks a required file.
    """
    path = Path(model_dir)
    if not path.is_dir():
        raise ModelDirError(f"model folder not found: {path}")

    if any((path / name).exists() for name in _RUHMI2_FILES) or any(
        p.is_dir() for p in path.glob("sub_*")
    ):
        raise ModelDirError(
            f"{path} is a RUHMI 2.x (MERA) model folder. Compile the model with RUHMI MPU DRP-AI3 v3.0.0."
        )

    # The wrapper takes the first match in directory order, so more than one is ambiguous.
    prepost = sorted(path.glob("prepost_*.yaml"))
    if not prepost:
        raise ModelDirError(f"{path}: missing prepost_*.yaml")
    if len(prepost) > 1:
        names = ", ".join(p.name for p in prepost)
        raise ModelDirError(f"{path}: more than one prepost_*.yaml ({names})")

    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise ModelDirError(f"{path}: missing {', '.join(missing)}")
    return prepost[0]


def _read_section(model_dir: str | Path, section: str) -> list[TensorSpec]:
    yaml_path = validate(model_dir)
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    nodes = doc.get(section)
    if not isinstance(nodes, list) or not nodes:
        raise ModelDirError(f"{yaml_path}: no {section} node")
    specs = []
    for node in nodes:
        type_name = str(node.get("type"))
        if type_name not in _YAML_TYPES:
            raise ModelDirError(f"{yaml_path}: unsupported type {type_name!r} of node {node.get('name')!r}")
        specs.append(
            TensorSpec(
                name=str(node["name"]),
                shape=tuple(int(v) for v in node["shape"]),
                order=str(node.get("order", "")),
                dtype=_YAML_TYPES[type_name],
            )
        )
    return specs


def read_inputs(model_dir: str | Path) -> list[TensorSpec]:
    """Return the `input_to_pre` nodes in YAML order, the order the wrapper indexes inputs."""
    return _read_section(model_dir, "input_to_pre")


def read_outputs(model_dir: str | Path) -> list[TensorSpec]:
    """Return the `output_from_post` nodes in YAML order, the order the wrapper indexes outputs."""
    return _read_section(model_dir, "output_from_post")
