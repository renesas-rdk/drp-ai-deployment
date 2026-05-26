from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_summary_json(out_dir: Path, summary: dict[str, Any]) -> Path:
    path = out_dir / "summary.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def write_per_sample_csv(out_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = out_dir / "per_sample.csv"
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_summary_md(
    out_dir: Path,
    summary: dict[str, Any],
    per_sample_rows: list[dict[str, Any]],
) -> Path:
    path = out_dir / "summary.md"

    overall = summary.get("overall", {})
    per_class = summary.get("per_class", {})
    per_keypoint = summary.get("per_keypoint", {})
    warnings = summary.get("warnings", [])

    lines: list[str] = []
    lines.append("# Evaluation Summary")
    lines.append("")
    lines.append(f"- Dataset: `{summary.get('dataset_name')}`")
    lines.append(f"- Task: `{summary.get('task')}`")
    lines.append(f"- Target model: `{summary.get('target_model')}`")
    lines.append(f"- Prediction file: `{summary.get('prediction_file')}`")
    lines.append(f"- Matched sample: `{summary.get('sample_id')}`")
    lines.append("")

    thresholds = summary.get("thresholds", {})
    lines.append("## Thresholds")
    lines.append("")
    for key, value in thresholds.items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")

    lines.append("## Overall Metrics")
    lines.append("")
    if overall:
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for key, value in overall.items():
            lines.append(f"| {key} | {_format_value(value)} |")
    else:
        lines.append("No overall metrics available.")
    lines.append("")

    if per_class:
        lines.append("## Per-Class Metrics")
        lines.append("")
        lines.append("| class_id | class_name | tp | fp | fn | precision | recall | f1 | mean_iou | mean_obb_iou |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, metrics in sorted(per_class.items(), key=lambda item: int(item[0])):
            lines.append(
                "| {class_id} | {class_name} | {tp} | {fp} | {fn} | {precision} | {recall} | {f1} | {mean_iou} | {mean_obb_iou} |".format(
                    class_id=metrics.get("class_id", ""),
                    class_name=metrics.get("class_name", ""),
                    tp=metrics.get("tp", ""),
                    fp=metrics.get("fp", ""),
                    fn=metrics.get("fn", ""),
                    precision=_format_value(metrics.get("precision", 0.0)),
                    recall=_format_value(metrics.get("recall", 0.0)),
                    f1=_format_value(metrics.get("f1", 0.0)),
                    mean_iou=_format_value(metrics.get("mean_iou", "")) if "mean_iou" in metrics else "",
                    mean_obb_iou=(
                        _format_value(metrics.get("mean_obb_iou", "")) if "mean_obb_iou" in metrics else ""
                    ),
                )
            )
        lines.append("")

    if per_keypoint:
        lines.append("## Per-Keypoint Metrics")
        lines.append("")
        errors = per_keypoint.get("per_keypoint_error_px", [])
        lines.append("| keypoint_id | error_px |")
        lines.append("|---:|---:|")
        for idx, value in enumerate(errors):
            lines.append(f"| {idx} | {_format_value(value)} |")
        lines.append("")

    if per_sample_rows:
        lines.append("## Per-Sample")
        lines.append("")
        sample_headers = list(per_sample_rows[0].keys())
        lines.append("| " + " | ".join(sample_headers) + " |")
        lines.append("|" + "|".join(["---"] * len(sample_headers)) + "|")
        for row in per_sample_rows:
            lines.append("| " + " | ".join(_format_value(row.get(h, "")) for h in sample_headers) + " |")
        lines.append("")

    if warnings:
        lines.append("## Warnings")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")

    metric_reference = summary.get("metric_reference")
    if metric_reference:
        lines.append("## Metric Reference")
        lines.append("")
        lines.append(metric_reference)
        lines.append("")

    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return path
