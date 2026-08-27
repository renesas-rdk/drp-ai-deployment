from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_summary_json(out_dir: Path, summary: dict[str, Any]) -> Path:
    path = out_dir / "evaluation_summary.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def write_per_sample_csv(out_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = out_dir / "evaluation_per_sample.csv"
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
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _render_text_table(headers: list[str], rows: list[list[Any]]) -> str:
    normalized_rows = [[_format_value(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in normalized_rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _format_row(row: list[str]) -> str:
        return "| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"

    separator = "|-" + "-|-".join("-" * width for width in widths) + "-|"
    lines = [_format_row(headers), separator]
    for row in normalized_rows:
        lines.append(_format_row(row))
    return "\n".join(lines)


def print_result_tables(summary: dict[str, Any], per_sample_rows: list[dict[str, Any]]) -> None:
    print("Evaluation Results")
    print(
        _render_text_table(
            headers=["Field", "Value"],
            rows=[
                ["dataset_name", summary.get("dataset_name")],
                ["task", summary.get("task")],
                ["sample_count", summary.get("sample_count")],
                ["sample_id", summary.get("sample_id")],
                ["prediction_file", summary.get("prediction_file")],
            ],
        )
    )

    overall = summary.get("overall")
    if isinstance(overall, dict) and overall:
        print("\nOverall Metrics")
        print(_render_text_table(headers=["Metric", "Value"], rows=[[key, value] for key, value in overall.items()]))

    per_class = summary.get("per_class")
    if isinstance(per_class, dict) and per_class:
        print("\nPer-Class Metrics")
        ordered_items = sorted(
            per_class.items(),
            key=lambda item: int(item[0]) if str(item[0]).isdigit() else str(item[0]),
        )
        class_rows = [
            [
                metrics.get("class_id", ""),
                metrics.get("class_name", ""),
                metrics.get("tp", ""),
                metrics.get("fp", ""),
                metrics.get("fn", ""),
                metrics.get("precision", ""),
                metrics.get("recall", ""),
                metrics.get("f1", ""),
                metrics.get("mean_iou", ""),
                metrics.get("mean_obb_iou", ""),
                metrics.get("ap_50", ""),
                metrics.get("ap_50_95", ""),
            ]
            for _, metrics in ordered_items
        ]
        print(
            _render_text_table(
                headers=[
                    "class_id",
                    "class_name",
                    "tp",
                    "fp",
                    "fn",
                    "precision",
                    "recall",
                    "f1",
                    "mean_iou",
                    "mean_obb_iou",
                    "ap_50",
                    "ap_50_95",
                ],
                rows=class_rows,
            )
        )

    per_keypoint = summary.get("per_keypoint")
    if isinstance(per_keypoint, dict):
        errors = per_keypoint.get("per_keypoint_error_px")
        if isinstance(errors, list) and errors:
            print("\nPer-Keypoint Metrics")
            print(_render_text_table(headers=["keypoint_id", "error_px"], rows=[[idx, value] for idx, value in enumerate(errors)]))

    if per_sample_rows:
        headers = list(per_sample_rows[0].keys())
        rows = [[row.get(header, "") for header in headers] for row in per_sample_rows]
        print("\nPer-Sample Metrics")
        print(_render_text_table(headers=headers, rows=rows))

    warnings = summary.get("warnings")
    if isinstance(warnings, list) and warnings:
        print("\nWarnings")
        for warning in warnings:
            print(f"- {warning}")


def write_summary_md(
    out_dir: Path,
    summary: dict[str, Any],
    per_sample_rows: list[dict[str, Any]],
) -> Path:
    path = out_dir / "evaluation_summary.md"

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
    lines.append(f"- Sample count: `{summary.get('sample_count')}`")
    lines.append(f"- Matched samples: `{summary.get('sample_id')}`")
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
        lines.append(
            "| class_id | class_name | tp | fp | fn | precision | recall | f1 | mean_iou | mean_obb_iou | ap_50 | ap_50_95 |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, metrics in sorted(per_class.items(), key=lambda item: int(item[0])):
            lines.append(
                "| {class_id} | {class_name} | {tp} | {fp} | {fn} | {precision} | {recall} | {f1} | {mean_iou} | {mean_obb_iou} | {ap_50} | {ap_50_95} |".format(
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
                    ap_50=_format_value(metrics.get("ap_50", "")) if "ap_50" in metrics else "",
                    ap_50_95=_format_value(metrics.get("ap_50_95", "")) if "ap_50_95" in metrics else "",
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
        metrics_note = summary.get("metrics_note")
        if metrics_note:
            lines.append("")
            lines.append(str(metrics_note))
        lines.append("")

    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return path
