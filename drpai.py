#!/usr/bin/env python3
"""Single-command DRP-AI deployment tool. Argument parsing only; all logic lives in cli/."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli.config import ConfigError, apply_evaluation_overrides, apply_run_overrides, load_config, select_runs
from cli.pipeline import EXIT_CONFIG_ERROR, PipelineError, run_pipeline

EVALUATION_OVERRIDE_FIELDS = (
    "conf_thres", "iou_thres", "pck_thres", "strict", "export_json", "export_csv", "warmup_samples", "profiling",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DRP-AI model detection and/or evaluation on a target board.")

    config_group = parser.add_argument_group("Config")
    config_group.add_argument(
        "--config", default=str(REPO_ROOT / "settings.json"),
        help="Run settings JSON (default: settings.json beside this script)",
    )

    selection = parser.add_argument_group("Selection")
    selection.add_argument("--run", nargs="+", metavar="NAME", help="Run only these entries (default: all, in config order)")
    selection.add_argument("--mode", choices=["detection", "evaluation", "all"], default="all", help="Which usage to execute")
    selection.add_argument("--list", action="store_true", help="List runs defined in the config and exit")

    output = parser.add_argument_group("Output")
    output.add_argument("--reports-dir", help="Report root (default: <script-dir>/reports)")
    output.add_argument("--visualize", dest="visualize", action="store_true", help="Prediction overlays + profiling HTML")
    output.add_argument("--no-visualize", dest="visualize", action="store_false")

    run_overrides = parser.add_argument_group("Run overrides (require --run to select exactly one entry)")
    run_overrides.add_argument("--model-path", help="Compiled RUHMI 3.0 model folder, host-side path")
    run_overrides.add_argument("--image", nargs="+", metavar="PATH", help="Detection-mode input images")
    run_overrides.add_argument("--dataset", help="Evaluation-mode ground-truth dataset folder")

    eval_overrides = parser.add_argument_group("Evaluation overrides (apply to all selected runs; require a mode including evaluation)")
    eval_overrides.add_argument("--conf-thres", type=float, help="Prediction score floor (detection/OBB only)")
    eval_overrides.add_argument("--iou-thres", type=float, help="TP matching + mean IoU (does not affect mAP)")
    eval_overrides.add_argument("--pck-thres", type=float, help="PCK radius as fraction of GT bbox diagonal (keypoints only)")
    eval_overrides.add_argument("--strict", dest="strict", action="store_true")
    eval_overrides.add_argument("--no-strict", dest="strict", action="store_false")
    eval_overrides.add_argument("--export-json", dest="export_json", action="store_true")
    eval_overrides.add_argument("--no-export-json", dest="export_json", action="store_false")
    eval_overrides.add_argument("--export-csv", dest="export_csv", action="store_true")
    eval_overrides.add_argument("--no-export-csv", dest="export_csv", action="store_false")
    eval_overrides.add_argument("--warmup-samples", type=int, help="Exclude first N samples from profiling aggregates")
    eval_overrides.add_argument("--profiling", dest="profiling", action="store_true")
    eval_overrides.add_argument("--no-profiling", dest="profiling", action="store_false")
    parser.set_defaults(visualize=None, strict=None, export_json=None, export_csv=None, profiling=None)

    board_group = parser.add_argument_group("Board")
    board_group.add_argument("--board-host", help="Override board.host")
    board_group.add_argument("--board-user", help="Override board.user")

    execution = parser.add_argument_group("Execution")
    execution.add_argument("--keep-going", action="store_true", help="Continue to the next run after a failure")
    execution.add_argument("--dry-run", action="store_true", help="Validate config, print ssh/rsync commands, run nothing")
    execution.add_argument("--verbose", "-v", action="store_true", help="Echo remote commands and rsync output")
    execution.add_argument("--debug", action="store_true", help="Enable DRP-AI tensor debug (DEBUG=1) on host and board")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        config = load_config(Path(args.config))
    except ConfigError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    if args.list:
        for run in config.runs:
            print(run.name)
        return 0

    if args.board_host or args.board_user:
        config = replace(config, board=replace(
            config.board, host=args.board_host or config.board.host, user=args.board_user or config.board.user,
        ))

    try:
        runs = list(select_runs(config, args.run))
    except ConfigError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    has_run_overrides = bool(args.model_path or args.image or args.dataset)
    if has_run_overrides and len(runs) != 1:
        print("[ERROR] --model-path/--image/--dataset require --run to select exactly one entry", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    if has_run_overrides:
        runs = [apply_run_overrides(
            runs[0], model_path=args.model_path, images=args.image, dataset=args.dataset, base_dir=Path.cwd(),
        )]

    eval_overrides = {field: getattr(args, field) for field in EVALUATION_OVERRIDE_FIELDS}
    if any(value is not None for value in eval_overrides.values()) and args.mode == "detection":
        print("[ERROR] evaluation overrides require a mode that includes evaluation", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    runs = [
        apply_run_overrides(run, visualize=args.visualize, debug=True if args.debug else None)
        for run in runs
    ]
    runs = [apply_evaluation_overrides(run, **eval_overrides) for run in runs]

    reports_dir = Path(args.reports_dir) if args.reports_dir else REPO_ROOT / "reports"

    try:
        exit_code, _outcomes = run_pipeline(
            config, runs, mode=args.mode, repo_root=REPO_ROOT, reports_dir=reports_dir,
            keep_going=args.keep_going, dry_run=args.dry_run, verbose=args.verbose,
        )
    except PipelineError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return exc.exit_code

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
