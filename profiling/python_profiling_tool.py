from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from profiling.profiling_core import ProfilingError, build_profile_report, load_prediction_set
from profiling.report import print_report, write_html, write_markdown


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Host PC model profiling report tool")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-name", help="Read reports/<run_name>/evaluation/embedded_prediction_set.json")
    source.add_argument("--input", help="Override path to embedded_prediction_set.json")
    parser.add_argument("--visualize", action="store_true", help="Write standalone profiling_visualization.html")
    parser.add_argument("--warmup-samples", type=int, default=0, help="Exclude the first N samples from aggregates")
    return parser.parse_args()


def resolve_input(args: argparse.Namespace) -> tuple[Path, list[str]]:
    warnings: list[str] = []
    if args.run_name is not None:
        run_name = str(args.run_name)
        if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
            raise ProfilingError("--run-name must be one reports/ directory name")
        report_dir = REPO_ROOT / "reports" / run_name / "evaluation"
        summary_path = report_dir / "evaluation_summary.md"
        if not summary_path.is_file():
            raise ProfilingError(f"Evaluation summary not found; run evaluation first: {summary_path}")
        return report_dir / "embedded_prediction_set.json", warnings

    prediction_path = Path(str(args.input)).expanduser()
    if not prediction_path.is_absolute():
        prediction_path = Path.cwd() / prediction_path
    prediction_path = prediction_path.resolve()
    summary_path = prediction_path.parent / "evaluation_summary.md"
    if not summary_path.is_file():
        warnings.append(f"Evaluation report evaluation_summary.md was not found beside the input report: {summary_path}")
    return prediction_path, warnings


def main() -> int:
    args = parse_args()
    try:
        prediction_path, warnings = resolve_input(args)
        prediction_set = load_prediction_set(prediction_path)
        report = build_profile_report(
            prediction_set,
            prediction_path=prediction_path,
            warmup_samples=int(args.warmup_samples),
            warnings=warnings,
        )
        markdown_path = write_markdown(prediction_path.parent / "profiling_report.md", report)
        html_path = write_html(prediction_path.parent / "profiling_visualization.html", report) if args.visualize else None
    except ProfilingError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(f"[ERROR] Unexpected failure: {exc}", file=sys.stderr)
        return 3

    print_report(report)
    print("\nReport files")
    print(f"- {markdown_path}")
    if html_path is not None:
        print(f"- {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
