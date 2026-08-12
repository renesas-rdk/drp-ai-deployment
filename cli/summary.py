"""Cross-run comparison table at reports/summary.md. Does not recompute metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cli.pipeline import RunOutcome

KEY_METRICS_BY_TASK = {
    "detection": ("precision", "recall", "f1", "map_50"),
    "obb_detection": ("precision", "recall", "f1", "map_50"),
    "keypoint_2d": ("mean_nme", "pck"),
}


def _format(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return "-"
    return str(value)


def _row_for(outcome: RunOutcome) -> list[str]:
    if outcome.error:
        return [outcome.name, outcome.pass_mode, "FAILED", "-", "-", outcome.error]

    summary = outcome.evaluation_summary
    if summary is None:
        return [outcome.name, outcome.pass_mode, "OK", "-", "-", "-"]

    task = str(summary.get("task", "-"))
    sample_count = str(summary.get("sample_count", "-"))
    overall = summary.get("overall") or {}
    keys = KEY_METRICS_BY_TASK.get(task, ())
    metrics = ", ".join(f"{key}={_format(overall.get(key))}" for key in keys) or "-"
    return [outcome.name, outcome.pass_mode, "OK", task, sample_count, metrics]


def render_summary(outcomes: list[RunOutcome]) -> str:
    headers = ["Run", "Mode", "Status", "Task", "Samples", "Metrics / Error"]
    rows = [_row_for(outcome) for outcome in outcomes]

    lines = ["# Run Summary", "", "| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_summary(reports_dir: Path, outcomes: list[RunOutcome]) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "summary.md"
    summary_path.write_text(render_summary(outcomes), encoding="utf-8")
    return summary_path
