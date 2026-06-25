#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "drpai_ground_truth_v1"
COORDINATE_FORMAT = "absolute_pixel"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train", "valid", "val", "test"}
TASK_TO_SCHEMA_TASK = {
    "detection": "detection",
    "obb": "obb_detection",
    "keypoint": "keypoint_2d",
}
HAND_KEYPOINT_NAMES = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]


class ConversionError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO, Pascal VOC, or COCO annotations into datasets_ground_truth format."
    )
    parser.add_argument("--format", required=True, choices=["yolo", "voc", "coco"], help="Input annotation format")
    parser.add_argument("--task", required=True, choices=["detection", "obb", "keypoint"], help="Model task type")
    parser.add_argument("--dataset-name", required=True, help="Output dataset folder name")
    parser.add_argument("--images", required=True, type=Path, help="Input image directory")
    parser.add_argument("--annotations", required=True, type=Path, help="Input annotation directory or file")
    parser.add_argument("--classes", type=Path, help="Class file: data.yaml or one class name per line")
    parser.add_argument("--output-dir", type=Path, help="Output root directory. Defaults to datasets_ground_truth/ folder")
    parser.add_argument("--random-images", dest="random_images", type=int, help="Randomly select annotated images")
    parser.add_argument("--model-name", help="target_model.model_name value")
    parser.add_argument("--model-artifact", help="target_model.model_artifact value")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output dataset folder")
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def fail(message: str) -> None:
    raise ConversionError(message)


def load_image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        fail("Pillow is required to read image dimensions. Install it with: python3 -m pip install Pillow")
        raise exc

    with Image.open(path) as image:
        return int(image.width), int(image.height)


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def find_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        fail(f"--images must be a directory: {images_dir}")
    images = sorted(path for path in images_dir.rglob("*") if is_image(path))
    if not images:
        fail(f"No images found under: {images_dir}")
    ensure_unique_image_basenames(images)
    return images


def ensure_unique_image_basenames(images: list[Path]) -> None:
    seen_stems: dict[str, Path] = {}
    seen_names: dict[str, Path] = {}
    for image in images:
        if image.stem in seen_stems:
            fail(f"Duplicate image basename '{image.stem}' found: {seen_stems[image.stem]} and {image}")
        if image.name in seen_names:
            fail(f"Duplicate image filename '{image.name}' found: {seen_names[image.name]} and {image}")
        seen_stems[image.stem] = image
        seen_names[image.name] = image


def image_indexes(images: list[Path]) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name = {image.name: image for image in images}
    by_stem = {image.stem: image for image in images}
    return by_name, by_stem


def strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def parse_inline_yaml_names(raw: str) -> list[str] | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        parsed = None

    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    if isinstance(parsed, dict):
        return [str(parsed[key]) for key in sorted(parsed, key=lambda item: int(item))]

    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1]
        return [strip_quotes(item) for item in inner.split(",") if item.strip()]
    if "," in raw:
        return [strip_quotes(item) for item in raw.split(",") if item.strip()]
    return [strip_quotes(raw)]


def parse_yaml_class_names(text: str) -> list[str]:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or not stripped.startswith("names:"):
            continue

        inline = stripped.split(":", 1)[1].strip()
        inline_names = parse_inline_yaml_names(inline)
        if inline_names:
            return inline_names

        mapping: dict[int, str] = {}
        list_items: list[str] = []
        for block_line in lines[index + 1 :]:
            if not block_line.strip() or block_line.lstrip().startswith("#"):
                continue
            if not block_line.startswith((" ", "\t", "-")):
                break
            item = block_line.strip()
            if item.startswith("-"):
                list_items.append(strip_quotes(item[1:].strip()))
                continue
            match = re.match(r"^(\d+)\s*:\s*(.+)$", item)
            if match:
                mapping[int(match.group(1))] = strip_quotes(match.group(2))
                continue

        if mapping:
            return [mapping[key] for key in sorted(mapping)]
        if list_items:
            return list_items

    fail("Could not find a valid 'names:' entry in class YAML file")


def parse_text_class_names(text: str) -> list[str]:
    names: list[str] = []
    mapping: dict[int, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(\d+)\s*:\s*(.+)$", line)
        if match:
            mapping[int(match.group(1))] = strip_quotes(match.group(2))
        else:
            names.append(strip_quotes(line))
    if mapping and not names:
        return [mapping[key] for key in sorted(mapping)]
    return names


def load_class_names(path: Path | None) -> list[str]:
    if path is None:
        return []
    if not path.is_file():
        fail(f"--classes file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"} or "names:" in text:
        names = parse_yaml_class_names(text)
    else:
        names = parse_text_class_names(text)
    if not names:
        fail(f"No classes found in: {path}")
    return names


def names_for_keypoint_count(
    count: int,
    coco_names: list[str] | None = None,
) -> list[str]:
    if coco_names is not None and len(coco_names) == count:
        return coco_names
    if count == len(HAND_KEYPOINT_NAMES):
        return HAND_KEYPOINT_NAMES
    return [f"keypoint_{index}" for index in range(count)]


def infer_split(image_path: Path, images_root: Path) -> str | None:
    candidates: list[str] = []
    try:
        candidates.extend(image_path.relative_to(images_root).parts)
    except ValueError:
        pass
    candidates.extend(reversed(images_root.parts))
    for part in candidates:
        name = part.lower()
        if name in SPLIT_NAMES:
            return "valid" if name == "val" else name
    return None


def class_name_for_id(class_id: int, class_names: list[str]) -> str:
    if 0 <= class_id < len(class_names):
        return class_names[class_id]
    return f"class_{class_id}"


def ensure_class_capacity(class_names: list[str], class_ids: set[int]) -> list[str]:
    if not class_ids:
        return class_names
    max_class_id = max(class_ids)
    if class_names and max_class_id >= len(class_names):
        fail(f"Class ID {max_class_id} is present, but only {len(class_names)} class names were provided")
    if class_names:
        return class_names
    return [f"class_{index}" for index in range(max_class_id + 1)]


def bbox_xyxy_from_xywh(x: float, y: float, width: float, height: float) -> tuple[list[float], list[float]]:
    bbox_xyxy = [float(x), float(y), float(x + width), float(y + height)]
    bbox_xywh = [float(x), float(y), float(width), float(height)]
    return bbox_xyxy, bbox_xywh


def bbox_from_yolo(cx: float, cy: float, width: float, height: float, image_width: int, image_height: int) -> tuple[list[float], list[float]]:
    abs_cx = cx * image_width
    abs_cy = cy * image_height
    abs_w = width * image_width
    abs_h = height * image_height
    x1 = abs_cx - abs_w / 2.0
    y1 = abs_cy - abs_h / 2.0
    return bbox_xyxy_from_xywh(x1, y1, abs_w, abs_h)


def scale_point_coordinate(value: float, size: int) -> float:
    if 0.0 <= value <= 1.0:
        return float(value * size)
    return float(value)


def build_detection_object(class_id: int, class_name: str, bbox_xyxy: list[float], bbox_xywh: list[float]) -> dict[str, Any]:
    return {
        "class_id": int(class_id),
        "class_name": class_name,
        "bbox_xyxy_abs": [float(value) for value in bbox_xyxy],
        "bbox_xywh_abs": [float(value) for value in bbox_xywh],
    }


def build_obb_object(class_id: int, class_name: str, corners: list[list[float]]) -> dict[str, Any]:
    return {
        "class_id": int(class_id),
        "class_name": class_name,
        "obb_corners_abs": [[float(x), float(y)] for x, y in corners],
    }


def build_keypoint_object(class_id: int, class_name: str, points: list[tuple[float, float]], names: list[str]) -> dict[str, Any]:
    return {
        "class_id": int(class_id),
        "class_name": class_name,
        "keypoints": [
            {"id": index, "name": names[index], "x": float(x), "y": float(y)}
            for index, (x, y) in enumerate(points)
        ],
    }


def parse_label_values(label_path: Path) -> list[list[float]]:
    rows: list[list[float]] = []
    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append([float(token) for token in line.split()])
        except ValueError as exc:
            fail(f"Invalid numeric value in {label_path}:{line_number}")
            raise exc
    return rows


def yolo_labels_by_stem(annotations_dir: Path) -> dict[str, Path]:
    if not annotations_dir.is_dir():
        fail(f"YOLO --annotations must be a label directory: {annotations_dir}")
    labels: dict[str, Path] = {}
    for path in sorted(annotations_dir.rglob("*.txt")):
        if path.stem in labels:
            fail(f"Duplicate YOLO label basename '{path.stem}' found: {labels[path.stem]} and {path}")
        labels[path.stem] = path
    if not labels:
        fail(f"No YOLO label files found under: {annotations_dir}")
    return labels


def convert_yolo(
    *,
    task: str,
    images_dir: Path,
    annotations: Path,
    class_names: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    images = find_images(images_dir)
    labels = yolo_labels_by_stem(annotations)
    used_class_ids: set[int] = set()
    raw_samples: list[dict[str, Any]] = []

    for image_path in images:
        label_path = labels.get(image_path.stem)
        if label_path is None:
            continue
        width, height = load_image_size(image_path)
        rows = parse_label_values(label_path)
        objects: list[dict[str, Any]] = []
        for row in rows:
            if len(row) < 5:
                fail(f"YOLO row in {label_path} must contain at least 5 values")
            class_id = int(row[0])
            used_class_ids.add(class_id)
            objects.append(
                {
                    "class_id": class_id,
                    "row": row,
                    "image_width": width,
                    "image_height": height,
                    "label_path": str(label_path),
                }
            )
        if objects:
            raw_samples.append(
                {
                    "sample_id": image_path.stem,
                    "image_path": image_path,
                    "width": width,
                    "height": height,
                    "split": infer_split(image_path, images_dir),
                    "objects": objects,
                }
            )

    class_names = ensure_class_capacity(class_names, used_class_ids)
    samples: list[dict[str, Any]] = []
    for sample in raw_samples:
        converted_objects: list[dict[str, Any]] = []
        for raw_object in sample["objects"]:
            class_id = raw_object["class_id"]
            class_name = class_name_for_id(class_id, class_names)
            row = raw_object["row"]
            image_width = raw_object["image_width"]
            image_height = raw_object["image_height"]
            label_path = raw_object["label_path"]

            if task == "detection":
                bbox_xyxy, bbox_xywh = bbox_from_yolo(row[1], row[2], row[3], row[4], image_width, image_height)
                converted_objects.append(build_detection_object(class_id, class_name, bbox_xyxy, bbox_xywh))
            elif task == "obb":
                if len(row) != 9:
                    fail(f"YOLO OBB row in {label_path} must contain exactly 9 values")
                coords = row[1:]
                corners = [
                    [
                        scale_point_coordinate(coords[index], image_width),
                        scale_point_coordinate(coords[index + 1], image_height),
                    ]
                    for index in range(0, 8, 2)
                ]
                converted_objects.append(build_obb_object(class_id, class_name, corners))
            elif task == "keypoint":
                point_values = row[5:]
                if not point_values or len(point_values) % 3 != 0:
                    fail(
                        f"YOLO keypoint row in {label_path} must contain class cx cy w h plus x y visibility triples"
                    )
                keypoint_count = len(point_values) // 3
                keypoint_names = names_for_keypoint_count(keypoint_count)
                points: list[tuple[float, float]] = []
                for index in range(0, len(point_values), 3):
                    x = scale_point_coordinate(point_values[index], image_width)
                    y = scale_point_coordinate(point_values[index + 1], image_height)
                    points.append((x, y))
                converted_objects.append(build_keypoint_object(class_id, class_name, points, keypoint_names))
            else:
                fail(f"Unsupported YOLO task: {task}")

        samples.append({**sample, "objects": converted_objects})

    return samples, class_names


def parse_voc_xml(path: Path) -> tuple[str, list[dict[str, Any]]]:
    root = ET.parse(path).getroot()
    filename = root.findtext("filename")
    if not filename:
        filename = path.with_suffix("").name
    objects: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        class_name = obj.findtext("name")
        bbox = obj.find("bndbox")
        if not class_name or bbox is None:
            continue
        try:
            xmin = float(bbox.findtext("xmin", ""))
            ymin = float(bbox.findtext("ymin", ""))
            xmax = float(bbox.findtext("xmax", ""))
            ymax = float(bbox.findtext("ymax", ""))
        except ValueError as exc:
            fail(f"Invalid Pascal VOC bndbox in {path}")
            raise exc
        bbox_xyxy = [xmin, ymin, xmax, ymax]
        bbox_xywh = [xmin, ymin, xmax - xmin, ymax - ymin]
        objects.append({"class_name": class_name, "bbox_xyxy": bbox_xyxy, "bbox_xywh": bbox_xywh})
    return filename, objects


def find_image_for_annotation(filename: str, image_by_name: dict[str, Path], image_by_stem: dict[str, Path]) -> Path | None:
    direct = image_by_name.get(Path(filename).name)
    if direct is not None:
        return direct
    return image_by_stem.get(Path(filename).stem)


def convert_voc(
    *,
    task: str,
    images_dir: Path,
    annotations: Path,
    class_names: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    if task != "detection":
        fail("Pascal VOC XML conversion currently supports --task detection only")
    if not annotations.is_dir():
        fail(f"VOC --annotations must be an XML directory: {annotations}")

    images = find_images(images_dir)
    image_by_name, image_by_stem = image_indexes(images)
    xml_files = sorted(annotations.rglob("*.xml"))
    if not xml_files:
        fail(f"No Pascal VOC XML files found under: {annotations}")

    parsed_items: list[tuple[Path, Path, list[dict[str, Any]]]] = []
    discovered_names: set[str] = set()
    for xml_path in xml_files:
        filename, objects = parse_voc_xml(xml_path)
        if not objects:
            continue
        image_path = find_image_for_annotation(filename, image_by_name, image_by_stem)
        if image_path is None:
            fail(f"Could not find image for Pascal VOC annotation {xml_path}: {filename}")
        for obj in objects:
            discovered_names.add(str(obj["class_name"]))
        parsed_items.append((xml_path, image_path, objects))

    if not class_names:
        class_names = sorted(discovered_names)
    class_to_id = {name: index for index, name in enumerate(class_names)}

    samples: list[dict[str, Any]] = []
    for _xml_path, image_path, objects in parsed_items:
        width, height = load_image_size(image_path)
        converted_objects: list[dict[str, Any]] = []
        for obj in objects:
            class_name = str(obj["class_name"])
            if class_name not in class_to_id:
                fail(f"VOC class '{class_name}' is not present in --classes")
            converted_objects.append(
                build_detection_object(
                    class_to_id[class_name],
                    class_name,
                    list(obj["bbox_xyxy"]),
                    list(obj["bbox_xywh"]),
                )
            )
        samples.append(
            {
                "sample_id": image_path.stem,
                "image_path": image_path,
                "width": width,
                "height": height,
                "split": infer_split(image_path, images_dir),
                "objects": converted_objects,
            }
        )

    return samples, class_names


def load_coco(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"COCO --annotations must be a JSON file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid COCO JSON file: {path}")
        raise exc
    if not isinstance(data.get("images"), list) or not isinstance(data.get("annotations"), list):
        fail("COCO JSON must contain images and annotations arrays")
    return data


def category_maps_from_coco(
    coco: dict[str, Any],
    used_category_ids: set[int],
    class_names: list[str],
) -> tuple[dict[int, int], list[str]]:
    categories = {
        int(category["id"]): str(category["name"])
        for category in coco.get("categories", [])
        if isinstance(category, dict) and "id" in category and "name" in category
    }
    if not used_category_ids:
        return {}, class_names

    if class_names:
        name_to_id = {name: index for index, name in enumerate(class_names)}
        category_to_class: dict[int, int] = {}
        for category_id in sorted(used_category_ids):
            category_name = categories.get(category_id)
            if category_name in name_to_id:
                category_to_class[category_id] = name_to_id[category_name]
            elif 0 <= category_id < len(class_names):
                category_to_class[category_id] = category_id
            else:
                fail(f"COCO category_id {category_id} is not present in --classes")
        return category_to_class, class_names

    missing = sorted(category_id for category_id in used_category_ids if category_id not in categories)
    if missing:
        fail(f"COCO categories missing definitions for IDs: {missing}")

    ordered_ids = sorted(used_category_ids)
    derived_names = [categories[category_id] for category_id in ordered_ids]
    category_to_class = {category_id: index for index, category_id in enumerate(ordered_ids)}
    return category_to_class, derived_names


def coco_keypoint_names(coco: dict[str, Any], category_id: int) -> list[str] | None:
    for category in coco.get("categories", []):
        if not isinstance(category, dict) or int(category.get("id", -1)) != category_id:
            continue
        names = category.get("keypoints")
        if isinstance(names, list) and names:
            return [str(name) for name in names]
    return None


def convert_coco(
    *,
    task: str,
    images_dir: Path,
    annotations: Path,
    class_names: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    if task == "obb":
        fail("COCO conversion currently supports --task detection and --task keypoint only")

    coco = load_coco(annotations)
    images = find_images(images_dir)
    image_by_name, image_by_stem = image_indexes(images)

    coco_images = {
        int(image["id"]): image
        for image in coco["images"]
        if isinstance(image, dict) and "id" in image and "file_name" in image
    }
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    used_category_ids: set[int] = set()
    for annotation in coco["annotations"]:
        if not isinstance(annotation, dict) or "image_id" not in annotation or "category_id" not in annotation:
            continue
        image_id = int(annotation["image_id"])
        category_id = int(annotation["category_id"])
        if task == "detection" and not annotation.get("bbox"):
            continue
        if task == "keypoint" and not annotation.get("keypoints"):
            continue
        annotations_by_image.setdefault(image_id, []).append(annotation)
        used_category_ids.add(category_id)

    category_to_class, class_names = category_maps_from_coco(coco, used_category_ids, class_names)
    samples: list[dict[str, Any]] = []

    for image_id in sorted(coco_images):
        image_meta = coco_images[image_id]
        image_annotations = annotations_by_image.get(image_id, [])
        if not image_annotations:
            continue
        filename = str(image_meta["file_name"])
        image_path = find_image_for_annotation(filename, image_by_name, image_by_stem)
        if image_path is None:
            fail(f"Could not find image for COCO image_id {image_id}: {filename}")
        width, height = load_image_size(image_path)
        converted_objects: list[dict[str, Any]] = []
        for annotation in image_annotations:
            category_id = int(annotation["category_id"])
            if category_id not in category_to_class:
                continue
            class_id = category_to_class[category_id]
            class_name = class_name_for_id(class_id, class_names)
            if task == "detection":
                bbox = annotation.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    fail(f"Invalid COCO bbox for image_id {image_id}")
                bbox_xyxy, bbox_xywh = bbox_xyxy_from_xywh(
                    float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                )
                converted_objects.append(build_detection_object(class_id, class_name, bbox_xyxy, bbox_xywh))
            elif task == "keypoint":
                raw_keypoints = annotation.get("keypoints")
                if not isinstance(raw_keypoints, list) or len(raw_keypoints) % 3 != 0:
                    fail(f"Invalid COCO keypoints for image_id {image_id}")
                keypoint_count = len(raw_keypoints) // 3
                keypoint_names = names_for_keypoint_count(
                    keypoint_count,
                    coco_keypoint_names(coco, category_id),
                )
                points = [
                    (float(raw_keypoints[index]), float(raw_keypoints[index + 1]))
                    for index in range(0, len(raw_keypoints), 3)
                ]
                converted_objects.append(build_keypoint_object(class_id, class_name, points, keypoint_names))
            else:
                fail(f"Unsupported COCO task: {task}")
        if converted_objects:
            samples.append(
                {
                    "sample_id": image_path.stem,
                    "image_path": image_path,
                    "width": width,
                    "height": height,
                    "split": infer_split(image_path, images_dir),
                    "objects": converted_objects,
                }
            )

    return samples, class_names


def select_samples(samples: list[dict[str, Any]], random_images: int | None) -> list[dict[str, Any]]:
    samples = sorted(samples, key=lambda item: str(item["sample_id"]))
    if not samples:
        fail("No annotated images found after parsing annotations")
    if random_images is None:
        return samples
    if random_images < 1:
        fail("--random-images must be a positive integer")
    if random_images > len(samples):
        fail(f"--random-images {random_images} exceeds annotated image count {len(samples)}")
    selected = random.sample(samples, random_images)
    return sorted(selected, key=lambda item: str(item["sample_id"]))


def prepare_output_dir(output_root: Path, dataset_name: str, overwrite: bool) -> Path:
    dataset_dir = output_root / dataset_name
    if dataset_dir.exists():
        if not overwrite:
            fail(f"Output dataset already exists: {dataset_dir}. Use --overwrite to replace it.")
        shutil.rmtree(dataset_dir)
    (dataset_dir / "images").mkdir(parents=True, exist_ok=False)
    return dataset_dir


def build_ground_truth(
    *,
    dataset_name: str,
    schema_task: str,
    class_names: list[str],
    samples: list[dict[str, Any]],
    target_model: dict[str, str],
) -> dict[str, Any]:
    classes = [{"class_id": index, "class_name": name} for index, name in enumerate(class_names)]
    gt_samples: list[dict[str, Any]] = []
    for sample in samples:
        gt_objects: list[dict[str, Any]] = []
        for object_id, obj in enumerate(sample["objects"]):
            gt_obj = {"object_id": object_id, **obj}
            gt_objects.append(gt_obj)
        gt_sample: dict[str, Any] = {
            "sample_id": sample["sample_id"],
            "image": {
                "path": f"images/{sample['image_path'].name}",
                "width": int(sample["width"]),
                "height": int(sample["height"]),
            },
            "objects": gt_objects,
        }
        if sample.get("split"):
            gt_sample["split"] = sample["split"]
        gt_samples.append(gt_sample)

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "target_model": target_model,
        "task": schema_task,
        "coordinate_format": COORDINATE_FORMAT,
        "classes": classes,
        "samples": gt_samples,
    }


def build_dataset_meta(ground_truth: dict[str, Any]) -> dict[str, Any]:
    samples = ground_truth["samples"]
    object_count = sum(len(sample["objects"]) for sample in samples)
    return {
        "dataset_name": ground_truth["dataset_name"],
        "schema_version": ground_truth["schema_version"],
        "target_model": ground_truth["target_model"],
        "task": ground_truth["task"],
        "coordinate_format": ground_truth["coordinate_format"],
        "image_count": len(samples),
        "object_count": object_count,
        "class_names": [item["class_name"] for item in ground_truth["classes"]],
        "notes": [],
    }


def bounds_check(value: float, lower: float, upper: float, context: str) -> None:
    epsilon = 1e-6
    if value < lower - epsilon or value > upper + epsilon:
        fail(f"{context} is outside image bounds: {value}")


def validate_ground_truth(ground_truth: dict[str, Any], dataset_meta: dict[str, Any], dataset_dir: Path) -> None:
    if ground_truth.get("schema_version") != SCHEMA_VERSION:
        fail("ground_truth.json has the wrong schema_version")
    if ground_truth.get("coordinate_format") != COORDINATE_FORMAT:
        fail("ground_truth.json must use absolute_pixel coordinates")
    samples = ground_truth.get("samples")
    if not isinstance(samples, list) or not samples:
        fail("ground_truth.json contains no samples")
    classes = ground_truth.get("classes")
    if not isinstance(classes, list) or not classes:
        fail("ground_truth.json contains no classes")

    class_map: dict[int, str] = {}
    for cls in classes:
        class_id = cls.get("class_id")
        class_name = cls.get("class_name")
        if not isinstance(class_id, int) or not isinstance(class_name, str):
            fail("Invalid class entry in ground_truth.json")
        class_map[class_id] = class_name

    object_count = 0
    seen_samples: set[str] = set()
    for sample in samples:
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            fail("Invalid sample_id in ground_truth.json")
        if sample_id in seen_samples:
            fail(f"Duplicate sample_id in ground_truth.json: {sample_id}")
        seen_samples.add(sample_id)

        image = sample.get("image")
        objects = sample.get("objects")
        if not isinstance(image, dict) or not isinstance(objects, list) or not objects:
            fail(f"Invalid sample entry for {sample_id}")
        image_path = dataset_dir / str(image.get("path", ""))
        if not image_path.is_file():
            fail(f"Copied image missing for sample {sample_id}: {image_path}")
        width = int(image.get("width", 0))
        height = int(image.get("height", 0))
        if width <= 0 or height <= 0:
            fail(f"Invalid image size for sample {sample_id}")

        for obj in objects:
            object_count += 1
            class_id = obj.get("class_id")
            if not isinstance(class_id, int) or class_id not in class_map:
                fail(f"Invalid class_id for sample {sample_id}: {class_id}")
            if ground_truth["task"] == "detection":
                bbox_xyxy = obj.get("bbox_xyxy_abs")
                bbox_xywh = obj.get("bbox_xywh_abs")
                if not isinstance(bbox_xyxy, list) or len(bbox_xyxy) != 4:
                    fail(f"Invalid bbox_xyxy_abs for sample {sample_id}")
                if not isinstance(bbox_xywh, list) or len(bbox_xywh) != 4:
                    fail(f"Invalid bbox_xywh_abs for sample {sample_id}")
                x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
                if x2 < x1 or y2 < y1:
                    fail(f"Invalid bbox extents for sample {sample_id}")
                for value, upper, label in [(x1, width, "x1"), (x2, width, "x2"), (y1, height, "y1"), (y2, height, "y2")]:
                    bounds_check(value, 0.0, float(upper), f"{sample_id} {label}")
            elif ground_truth["task"] == "obb_detection":
                corners = obj.get("obb_corners_abs")
                if not isinstance(corners, list) or len(corners) != 4:
                    fail(f"Invalid obb_corners_abs for sample {sample_id}")
                for point in corners:
                    if not isinstance(point, list) or len(point) != 2:
                        fail(f"Invalid OBB point for sample {sample_id}")
                    bounds_check(float(point[0]), 0.0, float(width), f"{sample_id} OBB x")
                    bounds_check(float(point[1]), 0.0, float(height), f"{sample_id} OBB y")
            elif ground_truth["task"] == "keypoint_2d":
                keypoints = obj.get("keypoints")
                if not isinstance(keypoints, list) or not keypoints:
                    fail(f"Invalid keypoints for sample {sample_id}")
                for keypoint in keypoints:
                    bounds_check(float(keypoint.get("x")), 0.0, float(width), f"{sample_id} keypoint x")
                    bounds_check(float(keypoint.get("y")), 0.0, float(height), f"{sample_id} keypoint y")
            else:
                fail(f"Unsupported generated task: {ground_truth['task']}")

    if dataset_meta.get("image_count") != len(samples):
        fail("dataset_meta.json image_count does not match ground_truth.json")
    if dataset_meta.get("object_count") != object_count:
        fail("dataset_meta.json object_count does not match ground_truth.json")


def write_dataset(dataset_dir: Path, ground_truth: dict[str, Any], dataset_meta: dict[str, Any], samples: list[dict[str, Any]]) -> None:
    for sample in samples:
        destination = dataset_dir / "images" / sample["image_path"].name
        shutil.copy2(sample["image_path"], destination)

    (dataset_dir / "ground_truth.json").write_text(
        json.dumps(ground_truth, indent=2) + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "dataset_meta.json").write_text(
        json.dumps(dataset_meta, indent=2) + "\n",
        encoding="utf-8",
    )


def convert(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    if args.format == "voc" and args.task != "detection":
        fail("Pascal VOC XML conversion currently supports --task detection only")
    if args.task == "obb" and args.format != "yolo":
        fail("OBB conversion currently supports --format yolo only")

    class_names = load_class_names(args.classes)
    if args.format == "yolo":
        samples, class_names = convert_yolo(
            task=args.task,
            images_dir=args.images,
            annotations=args.annotations,
            class_names=class_names,
        )
    elif args.format == "voc":
        samples, class_names = convert_voc(
            task=args.task,
            images_dir=args.images,
            annotations=args.annotations,
            class_names=class_names,
        )
    elif args.format == "coco":
        samples, class_names = convert_coco(
            task=args.task,
            images_dir=args.images,
            annotations=args.annotations,
            class_names=class_names,
        )
    else:
        fail(f"Unsupported format: {args.format}")

    selected_samples = select_samples(samples, args.random_images)
    output_root = args.output_dir if args.output_dir is not None else repo_root() / "datasets_ground_truth"
    dataset_dir = prepare_output_dir(output_root, args.dataset_name, args.overwrite)
    target_model = {
        "model_name": args.model_name or args.dataset_name,
        "model_artifact": args.model_artifact or args.dataset_name,
    }
    ground_truth = build_ground_truth(
        dataset_name=args.dataset_name,
        schema_task=TASK_TO_SCHEMA_TASK[args.task],
        class_names=class_names,
        samples=selected_samples,
        target_model=target_model,
    )
    dataset_meta = build_dataset_meta(ground_truth)
    write_dataset(dataset_dir, ground_truth, dataset_meta, selected_samples)
    validate_ground_truth(ground_truth, dataset_meta, dataset_dir)
    return dataset_dir, dataset_meta


def main() -> int:
    args = parse_args()
    try:
        dataset_dir, dataset_meta = convert(args)
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote dataset: {dataset_dir}")
    print(f"- images: {dataset_meta['image_count']}")
    print(f"- objects: {dataset_meta['object_count']}")
    print(f"- classes: {', '.join(dataset_meta['class_names'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
