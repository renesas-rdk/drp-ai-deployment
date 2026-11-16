from __future__ import annotations

import html
from pathlib import Path
from typing import Any


STAT_FIELDS = ("min", "mean", "p50", "p95", "max")
BYTES_PER_MIB = 1024 * 1024
BYTES_PER_GB = 1000 * 1000 * 1000
CPU_SCOPE_LABELS = {
    "worker": "Inference process",
    "board": "Board system",
}
METADATA_FIELD_LABELS = {
    "prediction_file": "Prediction file",
    "prediction_id": "Prediction ID",
    "model_name": "Model name",
    "model_key": "Model key",
    "task": "Task",
    "sample_count": "Sample count",
    "measured_sample_count": "Measured sample count",
    "warmup_samples": "Warm-up samples",
}
MEASUREMENT_FIELD_LABELS = {
    "cpu_window": "CPU measurement window",
    "memory_window": "Memory measurement window",
    "worker_cpu_normalization": "Inference process CPU normalization",
    "board_cpu_normalization": "Board system CPU normalization",
    "board_cpu_count": "CPU core",
    "board_memory_sample_interval_ms": "Board system memory sample interval",
}
MEASUREMENT_VALUE_LABELS = {
    "preprocess_inference_postprocess": "preprocess + inference + postprocess",
    "worker_session_including_model_load": "inference process session including model load",
    "all_cores": "all CPU cores",
}


def _format(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    if value is None:
        return ""
    return str(value)


def _text_table(headers: list[str], rows: list[list[Any]]) -> str:
    normalized = [[_format(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in normalized:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render(row: list[str]) -> str:
        return "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |"

    separator = "|-" + "-|-".join("-" * width for width in widths) + "-|"
    return "\n".join([render(headers), separator, *(render(row) for row in normalized)])


def _latency_rows(report: dict[str, Any]) -> list[list[Any]]:
    return [[stage, *(report["latency_ms"][stage][field] for field in STAT_FIELDS)] for stage in ("preprocess", "inference", "postprocess", "total")]


def _display_field_name(key: str, labels: dict[str, str]) -> str:
    return labels.get(key, key.replace("_", " ").capitalize())


def _metadata_rows(report: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for key, value in report["metadata"].items():
        if key == "board_cpu_count":
            continue
        rows.append([_display_field_name(key, METADATA_FIELD_LABELS), value])
    return rows


def _display_measurement_value(key: str, value: Any) -> Any:
    if key == "board_cpu_count":
        return f"{value} core"
    if key == "board_memory_sample_interval_ms":
        return f"{_format(value)} ms"
    if isinstance(value, str):
        return MEASUREMENT_VALUE_LABELS.get(value, value.replace("_", " "))
    return value


def _measurement_rows(report: dict[str, Any]) -> list[list[Any]]:
    measurement = report["measurement"]
    return [
        [
            _display_field_name(key, MEASUREMENT_FIELD_LABELS),
            _display_measurement_value(key, value),
        ]
        for key, value in measurement.items()
    ]


def _cpu_rows(report: dict[str, Any]) -> list[list[Any]]:
    return [[CPU_SCOPE_LABELS[scope], *(report["cpu_percent"][scope][field] for field in STAT_FIELDS)] for scope in ("worker", "board")]


def _cpu_core_line(report: dict[str, Any]) -> str:
    measurement = report.get("measurement") if isinstance(report.get("measurement"), dict) else {}
    board_cpu_count = measurement.get("board_cpu_count")
    if isinstance(board_cpu_count, int) and not isinstance(board_cpu_count, bool) and board_cpu_count > 0:
        return f"CPU core: {board_cpu_count} core"
    return "CPU core: unknown"


def _mib_to_gb(value_mib: Any) -> float:
    return float(value_mib) * BYTES_PER_MIB / BYTES_PER_GB


def _memory_rows(report: dict[str, Any]) -> list[list[Any]]:
    memory = report["memory_mib"]
    scopes = (("Inference process RSS", "worker_baseline_rss", "worker_after_model_load_rss", "worker_peak_rss", "worker_growth_from_baseline"),
              ("Board system used memory", "board_baseline_used", "board_after_model_load_used", "board_peak_used", "board_growth_from_baseline"))
    return [[label, *(_mib_to_gb(memory[key]) for key in keys)] for label, *keys in scopes]


def _sample_headers() -> list[str]:
    return [
        "Prediction ID",
        "Warm-up",
        "Preprocess (ms)",
        "Inference (ms)",
        "Postprocess (ms)",
        "Total (ms)",
        "Effective FPS",
        "Inference process CPU (%)",
        "Board system CPU (%)",
        "Inference process RSS (GB)",
        "Board system used memory (GB)",
    ]


def _sample_rows(report: dict[str, Any]) -> list[list[Any]]:
    return [
        [row["prediction_id"], row["warmup"], row["preprocess_ms"], row["inference_ms"], row["postprocess_ms"], row["total_ms"], row["effective_fps"], row["worker_cpu_percent"], row["board_cpu_percent"], _mib_to_gb(row["worker_rss_mib"]), _mib_to_gb(row["board_memory_used_mib"])]
        for row in report["samples"]
    ]


def print_report(report: dict[str, Any]) -> None:
    warnings = report.get("warnings") or []
    print("Profiling Results")
    print(_text_table(["Field", "Value"], _metadata_rows(report)))
    print("\nLatency (ms)")
    print(_text_table(["Stage", *STAT_FIELDS], _latency_rows(report)))
    print(f"\nPipeline FPS: {_format(report['pipeline_fps'])}")
    print("\nCPU Usage (%)")
    print(_cpu_core_line(report))
    print(_text_table(["Scope", *STAT_FIELDS], _cpu_rows(report)))
    print("\nMemory (GB)")
    print(_text_table(["Scope", "Baseline", "After model load", "Peak", "Growth"], _memory_rows(report)))
    print("\nPer-Sample")
    print(_text_table(_sample_headers(), _sample_rows(report)))
    if warnings:
        print("\nWarnings")
        for warning in warnings:
            print(f"- {warning}")


def render_markdown(report: dict[str, Any]) -> str:
    warnings = report.get("warnings") or []
    lines = ["# Model Profiling Report", ""]
    for field, value in _metadata_rows(report):
        lines.append(f"- {field}: `{_format(value)}`")
    lines.extend(["", "## Latency", "", "| Stage | Min (ms) | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) |", "|---|---:|---:|---:|---:|---:|"])
    for row in _latency_rows(report):
        lines.append("| " + " | ".join(_format(value) for value in row) + " |")
    lines.extend(["", f"- Pipeline FPS: `{_format(report['pipeline_fps'])}`", "", "## CPU Usage", "", _cpu_core_line(report), "", "| Scope | Min (%) | Mean (%) | P50 (%) | P95 (%) | Max (%) |", "|---|---:|---:|---:|---:|---:|"])
    for row in _cpu_rows(report):
        lines.append("| " + " | ".join(_format(value) for value in row) + " |")
    lines.extend(["", "## Memory", "", "| Scope | Baseline (GB) | After model load (GB) | Peak (GB) | Growth (GB) |", "|---|---:|---:|---:|---:|"])
    for row in _memory_rows(report):
        lines.append("| " + " | ".join(_format(value) for value in row) + " |")
    lines.extend(["", "## Per-Sample", "", "| " + " | ".join(_sample_headers()) + " |", "|" + "|".join("---" for _ in _sample_headers()) + "|"])
    for row in _sample_rows(report):
        lines.append("| " + " | ".join(_format(value) for value in row) + " |")
    lines.extend(["", "## Measurement Notes", ""])
    lines.extend(["| Field | Value |", "|---|---|"])
    for field, value in _measurement_rows(report):
        lines.append(f"| {field} | {_format(value)} |")
    lines.append("- Pipeline latency excludes image decoding, ROS2/base64 transfer, model loading, and visualization.")
    lines.append("- Board system memory is an observed Linux system value and excludes DRP-AI device-reserved memory.")
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.append("")
    return "\n".join(lines)


def write_markdown(path: Path, report: dict[str, Any]) -> Path:
    path.write_text(render_markdown(report), encoding="utf-8")
    return path


def _svg_line_chart(title: str, labels: list[str], series: list[tuple[str, list[float], str]], unit: str) -> str:
    width = max(760, 100 + len(labels) * 80)
    height = 330
    left, top, right, bottom = 70, 45, 30, 70
    plot_width = width - left - right
    plot_height = height - top - bottom
    values = [value for _, points, _ in series for value in points]
    maximum = max(values) if values else 1.0
    maximum = maximum if maximum > 0.0 else 1.0
    x_step = plot_width / max(1, len(labels) - 1)
    tick_format = ".2f" if maximum < 10.0 else ".1f"
    output = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">', f'<text x="{left}" y="24" class="chart-title">{html.escape(title)}</text>', f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" class="axis"/>', f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" class="axis"/>']
    for tick in range(5):
        value = maximum * tick / 4.0
        y = top + plot_height - plot_height * tick / 4.0
        output.extend([f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" class="grid"/>', f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{value:{tick_format}}</text>'])
    for index, label in enumerate(labels):
        x = left + index * x_step
        output.append(f'<text x="{x:.1f}" y="{top + plot_height + 24}" text-anchor="middle" class="tick">{html.escape(label)}</text>')
    for name, points, color in series:
        coordinates = []
        for index, value in enumerate(points):
            x = left + index * x_step
            y = top + plot_height - (value / maximum) * plot_height
            coordinates.append(f"{x:.1f},{y:.1f}")
            output.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"><title>{html.escape(name)}: {value:.3f} {html.escape(unit)}</title></circle>')
        output.append(f'<polyline points="{" ".join(coordinates)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    legend_x = left
    for name, _, color in series:
        output.extend([f'<rect x="{legend_x}" y="{height - 22}" width="12" height="12" fill="{color}"/>', f'<text x="{legend_x + 18}" y="{height - 11}" class="tick">{html.escape(name)}</text>'])
        legend_x += 135
    output.append("</svg>")
    return "".join(output)


def _svg_stacked_latency(report: dict[str, Any]) -> str:
    samples = report["samples"]
    width = max(760, 100 + len(samples) * 90)
    height = 350
    left, top, bottom = 70, 45, 75
    plot_height = height - top - bottom
    maximum = max(float(row["total_ms"]) for row in samples) or 1.0
    bar_width = min(52.0, (width - left - 30) / max(1, len(samples)) * 0.65)
    step = (width - left - 30) / max(1, len(samples))
    stages = (("preprocess_ms", "Preprocess", "#2563eb"), ("inference_ms", "Inference", "#7c3aed"), ("postprocess_ms", "Postprocess", "#ea580c"))
    output = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Pipeline latency by sample">', f'<text x="{left}" y="24" class="chart-title">Pipeline latency by sample</text>', f'<line x1="{left}" y1="{top + plot_height}" x2="{width - 30}" y2="{top + plot_height}" class="axis"/>']
    for index, row in enumerate(samples):
        x = left + index * step + (step - bar_width) / 2.0
        y_bottom = top + plot_height
        for key, label, color in stages:
            value = float(row[key])
            segment_height = (value / maximum) * plot_height
            y_bottom -= segment_height
            output.append(f'<rect x="{x:.1f}" y="{y_bottom:.1f}" width="{bar_width:.1f}" height="{segment_height:.1f}" fill="{color}"><title>{html.escape(str(row["prediction_id"]))} {label}: {value:.3f} ms</title></rect>')
        output.append(f'<text x="{x + bar_width / 2:.1f}" y="{top + plot_height + 22}" text-anchor="middle" class="tick">{html.escape(str(row["prediction_id"]))}</text>')
    legend_x = left
    for _, label, color in stages:
        output.extend([f'<rect x="{legend_x}" y="{height - 22}" width="12" height="12" fill="{color}"/>', f'<text x="{legend_x + 18}" y="{height - 11}" class="tick">{label}</text>'])
        legend_x += 135
    output.append("</svg>")
    return "".join(output)


def _html_table(headers: list[str], rows: list[list[Any]]) -> str:
    header_html = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    rows_html = "".join("<tr>" + "".join(f"<td>{html.escape(_format(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<div class=\"table-wrap\"><table><thead><tr>{header_html}</tr></thead><tbody>{rows_html}</tbody></table></div>"


def render_html(report: dict[str, Any]) -> str:
    samples = report["samples"]
    labels = [str(row["prediction_id"]) for row in samples]
    charts = [
        _svg_stacked_latency(report),
        _svg_line_chart("Total latency", labels, [("Total", [float(row["total_ms"]) for row in samples], "#0f766e")], "ms"),
        _svg_line_chart("Effective FPS", labels, [("FPS", [float(row["effective_fps"]) for row in samples], "#15803d")], "FPS"),
        _svg_line_chart("CPU usage", labels, [("Inference process", [float(row["worker_cpu_percent"]) for row in samples], "#2563eb"), ("Board system", [float(row["board_cpu_percent"]) for row in samples], "#dc2626")], "%"),
        _svg_line_chart("Memory usage", labels, [("Inference process RSS", [_mib_to_gb(row["worker_rss_mib"]) for row in samples], "#7c3aed"), ("Board system used", [_mib_to_gb(row["board_memory_used_mib"]) for row in samples], "#ea580c")], "GB"),
    ]
    metadata_rows = _metadata_rows(report)
    warnings = report.get("warnings") or []
    warnings_html = "" if not warnings else "<section><h2>Warnings</h2><ul>" + "".join(f"<li>{html.escape(warning)}</li>" for warning in warnings) + "</ul></section>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Model Profiling Report</title><style>
body{{font-family:system-ui,sans-serif;margin:0;background:#f8fafc;color:#0f172a}}main{{max-width:1280px;margin:auto;padding:28px}}h1,h2{{margin:0 0 16px}}section{{background:white;border:1px solid #e2e8f0;border-radius:10px;padding:20px;margin:18px 0;box-shadow:0 1px 2px #0000000d}}.table-wrap,.chart{{overflow-x:auto}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #e2e8f0;padding:8px 10px;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#f1f5f9}}.cpu-core{{color:#475569;margin:0 0 12px}}svg{{min-width:720px;width:100%;height:auto}}.axis{{stroke:#334155;stroke-width:1.2}}.grid{{stroke:#e2e8f0;stroke-width:1}}.tick{{font-size:11px;fill:#475569}}.chart-title{{font-size:16px;font-weight:600;fill:#0f172a}}.kpi{{font-size:28px;font-weight:700;color:#0f766e}}
</style></head><body><main><h1>Model Profiling Report</h1>
<section><h2>Run Metadata</h2>{_html_table(["Field", "Value"], metadata_rows)}</section>
<section><h2>Pipeline FPS</h2><div class="kpi">{_format(report['pipeline_fps'])} FPS</div></section>
<section><h2>Latency</h2>{_html_table(["Stage", *STAT_FIELDS], _latency_rows(report))}</section>
<section><h2>CPU Usage</h2><p class="cpu-core">{html.escape(_cpu_core_line(report))}</p>{_html_table(["Scope", *STAT_FIELDS], _cpu_rows(report))}</section>
<section><h2>Memory (GB)</h2>{_html_table(["Scope", "Baseline", "After model load", "Peak", "Growth"], _memory_rows(report))}</section>
{"".join(f'<section class="chart">{chart}</section>' for chart in charts)}
<section><h2>Per-Sample</h2>{_html_table(_sample_headers(), _sample_rows(report))}</section>{warnings_html}
</main></body></html>"""


def write_html(path: Path, report: dict[str, Any]) -> Path:
    path.write_text(render_html(report), encoding="utf-8")
    return path
