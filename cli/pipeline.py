"""Mode dispatch, the per-run loop, report assembly, run_meta.json."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError:
    pd = None

from cli import job as job_builder
from cli import remote
from cli.config import Config, RunSpec
from cli.preflight import PreflightError, preflight_runs
from evaluation.evaluation_core.io import load_dataset_meta, load_ground_truth, load_prediction_from_file
from evaluation.python_evaluation_tool import evaluate_prediction_set
from profiling.profiling_core import build_profile_report, load_prediction_set
from profiling.report import write_html, write_markdown

EXIT_OK = 0
EXIT_CONFIG_ERROR = 1
EXIT_SYNC_ERROR = 2
EXIT_BOARD_ERROR = 3
EXIT_REPORT_ERROR = 4
EXIT_PARTIAL_FAILURE = 5


class PipelineError(Exception):
    def __init__(self, message: str, *, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass
class RunOutcome:
    name: str
    pass_mode: str
    exit_code: int
    report_dir: Path
    error: str | None = None
    evaluation_summary: dict[str, Any] | None = None
    profiling_report: dict[str, Any] | None = None


def resolve_passes(run: RunSpec, mode: str) -> list[str]:
    passes = []
    if mode in ("detection", "all") and run.detection_images:
        passes.append("detection")
    if mode in ("evaluation", "all") and run.evaluation_dataset is not None:
        passes.append("evaluation")
    return passes


def _report_dir_for(reports_dir: Path, run: RunSpec, pass_mode: str) -> Path:
    return reports_dir / run.name / pass_mode


def _model_checksum(model_path: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(model_path.rglob("*")):
        if path.is_file():
            stat = path.stat()
            digest.update(f"{path.relative_to(model_path)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _git_sha(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _rel(path: Path) -> str:
    return os.path.relpath(path, Path.cwd())


def _print_table(label: str, title: str, df: pd.DataFrame) -> None:
    print(f"[{label}] {title}:")
    print(df.to_string(index=False))


def _flatten_scores(scores: Any) -> list[float]:
    if not isinstance(scores, list):
        return []
    flat: list[float] = []
    for value in scores:
        flat.extend(_flatten_scores(value)) if isinstance(value, list) else flat.append(value)
    return flat


def _detection_results_table(prediction_set: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for entry in prediction_set.get("predictions", []):
        result = entry.get("result") or {}
        scores = _flatten_scores(result.get("scores"))
        if "boxes_xyxy" in result:
            count = len(result["boxes_xyxy"])
        elif "centers_xy" in result:
            count = len(result["centers_xy"])
        elif "keypoints_xy" in result:
            count = len(result["keypoints_xy"])
        else:
            count = 0
        latency = entry.get("latency_ms") or {}
        rows.append(
            {
                "prediction_id": entry.get("prediction_id"),
                "detections": count,
                "mean_score": round(sum(scores) / len(scores), 3) if scores else None,
                "latency_ms": round(float(latency.get("total", 0.0)), 2),
            }
        )
    return pd.DataFrame(rows)


def _print_dry_run_plan(board, run: RunSpec, pass_mode: str, job: dict[str, Any], *, remote_model_path: str) -> None:
    job_id = job["job_id"]
    remote_run_dir = f"{board.workspace}/{remote.RUNS_DIR}/{job_id}"
    print(f"\n[dry-run] {run.name} ({pass_mode})")
    print(f"  rsync repo   -> {board.user}@{board.host}:{board.workspace}/drp-ai-deployment/")
    print(f"  rsync model  -> {board.user}@{board.host}:{remote_model_path}/")
    print(f"  rsync job    -> {board.user}@{board.host}:{remote_run_dir}/")
    print(f"  ssh execute  -> {remote.build_run_job_command(board, job_path=f'{remote_run_dir}/job.json', out_path=f'{remote_run_dir}/out', debug=run.debug)}")
    print(f"  job.json     -> {json.dumps(job, indent=2)}")


def run_one_pass(
    board: remote.BoardConfig,
    run: RunSpec,
    pass_mode: str,
    *,
    repo_root: Path,
    reports_dir: Path,
    staging_root: Path,
    dry_run: bool,
    verbose: bool,
) -> RunOutcome:
    report_dir = _report_dir_for(reports_dir, run, pass_mode)
    job_id = run.name if pass_mode == "evaluation" else f"{run.name}_detection"
    label = f"{run.name} ({pass_mode})"

    try:
        print(f"[{label}] preparing environment to target board...")
        remote_repo_root = remote.sync_repository(board, repo_root, verbose=verbose) if not dry_run else (
            f"{board.workspace}/drp-ai-deployment"
        )
        if not dry_run:
            print(f"[{label}] building native runtime on board...")
            remote.build_native_runtime(board, remote_repo_root, verbose=verbose)
        remote_model_path = run.remote_model_path
        if remote_model_path is None:
            remote_model_path = (
                remote.sync_model(board, run.model_path, verbose=verbose)
                if not dry_run
                else f"{board.workspace}/{run.model_path.name}"
            )
        remote_models_config = f"{remote_repo_root}/{run.models_config.relative_to(repo_root)}"

        job = job_builder.build_job(
            run, mode="detection" if pass_mode == "detection" else "evaluation",
            remote_model_path=remote_model_path, remote_models_config=remote_models_config,
        )
        job["job_id"] = job_id

        if dry_run:
            _print_dry_run_plan(board, run, pass_mode, job, remote_model_path=remote_model_path)
            return RunOutcome(name=run.name, pass_mode=pass_mode, exit_code=EXIT_OK, report_dir=report_dir)

        job_dir = job_builder.stage_job(job, run, staging_root)
        remote.stage_job(board, job_id, job_dir, verbose=verbose)
    except (job_builder.JobError, remote.RemoteError) as exc:
        exit_code = exc.exit_code if isinstance(exc, remote.RemoteError) else EXIT_SYNC_ERROR
        return RunOutcome(name=run.name, pass_mode=pass_mode, exit_code=exit_code, report_dir=report_dir, error=str(exc))

    remote_out_path = f"{board.workspace}/{remote.RUNS_DIR}/{job_id}/out"
    try:
        print(f"[{label}] executing job {job_id!r} on board...")
        proc = remote.execute_job(
            board, job_path=f"{board.workspace}/{remote.RUNS_DIR}/{job_id}/job.json",
            out_path=remote_out_path, debug=run.debug, verbose=verbose,
        )
    except remote.RemoteError as exc:
        return RunOutcome(name=run.name, pass_mode=pass_mode, exit_code=exc.exit_code, report_dir=report_dir, error=str(exc))

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "board_stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        return RunOutcome(
            name=run.name, pass_mode=pass_mode, exit_code=EXIT_BOARD_ERROR, report_dir=report_dir,
            error=f"board job exited {proc.returncode}; see board_stderr.log",
        )

    try:
        remote.fetch_results(board, job_id, report_dir, verbose=verbose)
    except remote.RemoteError as exc:
        return RunOutcome(name=run.name, pass_mode=pass_mode, exit_code=exc.exit_code, report_dir=report_dir, error=str(exc))

    (report_dir / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    prediction_path = report_dir / "embedded_prediction_set.json"
    prediction_set = json.loads(prediction_path.read_text(encoding="utf-8"))
    if pass_mode == "detection":
        if pd is not None:
            _print_table(label, "detection results", _detection_results_table(prediction_set))
    if run.visualize:
        visualizations_dir = report_dir / "visualizations"
        if visualizations_dir.is_dir():
            print(f"[{label}] saving visualization output at {_rel(visualizations_dir)}")

    evaluation_summary: dict[str, Any] | None = None
    profiling_report: dict[str, Any] | None = None
    if pass_mode == "evaluation":
        try:
            evaluation_summary, profiling_report = _evaluate_and_profile(run, report_dir, label=label)
        except Exception as exc:
            return RunOutcome(
                name=run.name, pass_mode=pass_mode, exit_code=EXIT_REPORT_ERROR, report_dir=report_dir, error=str(exc)
            )

    _write_run_meta(run, report_dir, repo_root=repo_root, board=board, job=job)
    print(f"[{label}] get a full report at this path: {_rel(report_dir)}")

    return RunOutcome(
        name=run.name, pass_mode=pass_mode, exit_code=EXIT_OK, report_dir=report_dir,
        evaluation_summary=evaluation_summary, profiling_report=profiling_report,
    )


def _evaluate_and_profile(run: RunSpec, report_dir: Path, *, label: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    prediction_path = report_dir / "embedded_prediction_set.json"
    dataset_meta = load_dataset_meta(run.evaluation_dataset)
    ground_truth = load_ground_truth(run.evaluation_dataset)
    prediction = load_prediction_from_file(prediction_path)

    summary, per_sample_rows, output_paths = evaluate_prediction_set(
        dataset_meta=dataset_meta, ground_truth=ground_truth, prediction=prediction,
        prediction_path=prediction_path, out_dir=report_dir, args=run.evaluation,
    )
    if pd is not None:
        _print_table(label, "evaluation results", pd.DataFrame(per_sample_rows))

    profiling_report = None
    if run.evaluation.profiling:
        prediction_set = load_prediction_set(prediction_path)
        profiling_report = build_profile_report(
            prediction_set, prediction_path=prediction_path, warmup_samples=run.evaluation.warmup_samples,
        )
        if pd is not None:
            _print_table(label, "profiling results", pd.DataFrame(profiling_report["samples"]))
        write_markdown(report_dir / "profiling_report.md", profiling_report)
        if run.visualize:
            write_html(report_dir / "profiling_visualization.html", profiling_report)
            print(f"[{label}] saving profiling visualization at {_rel(report_dir / 'profiling_visualization.html')}")

    return summary, profiling_report


def _write_run_meta(run: RunSpec, report_dir: Path, *, repo_root: Path, board: remote.BoardConfig, job: dict[str, Any]) -> None:
    run_meta = {
        "git_sha": _git_sha(repo_root),
        "board": {"host": board.host, "user": board.user, "workspace": board.workspace},
        "model_checksum": _model_checksum(run.model_path),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job": job,
        "settings": {
            "model": run.model,
            "model_key": run.model_key,
            "visualize": run.visualize,
            "debug": run.debug,
            "evaluation": vars(run.evaluation),
        },
    }
    (report_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")


def run_pipeline(
    config: Config,
    runs: list[RunSpec],
    *,
    mode: str,
    repo_root: Path,
    reports_dir: Path,
    keep_going: bool,
    dry_run: bool,
    verbose: bool,
) -> tuple[int, list[RunOutcome]]:
    plan = [(run, pass_mode) for run in runs for pass_mode in resolve_passes(run, mode)]
    if not plan:
        raise PipelineError("no run matches the selected --mode", exit_code=EXIT_CONFIG_ERROR)

    print(f"[pipeline] target board: {config.board.user}@{config.board.host} (workspace={config.board.workspace})")
    print(f"[pipeline] plan ({len(plan)} run/pass(es)):")
    for i, (run, pass_mode) in enumerate(plan, start=1):
        print(f"  [{i}] {run.name} ({pass_mode})")

    if not dry_run:
        try:
            preflight_runs(config.board, repo_root, [run for run, _ in plan], verbose=verbose)
        except PreflightError as exc:
            raise PipelineError(str(exc), exit_code=EXIT_CONFIG_ERROR) from exc
        except remote.RemoteError as exc:
            raise PipelineError(str(exc), exit_code=exc.exit_code) from exc

    staging_root = reports_dir / ".staging"
    outcomes: list[RunOutcome] = []
    for i, (run, pass_mode) in enumerate(plan, start=1):
        print(f"\n[pipeline] [{i}/{len(plan)}] {run.name} ({pass_mode})")
        outcome = run_one_pass(
            config.board, run, pass_mode, repo_root=repo_root, reports_dir=reports_dir,
            staging_root=staging_root, dry_run=dry_run, verbose=verbose,
        )
        outcomes.append(outcome)
        if outcome.error:
            print(f"[ERROR] {outcome.name} ({outcome.pass_mode}): {outcome.error}")
            if not keep_going:
                break

    if not dry_run:
        from cli.summary import write_summary

        summary_path = write_summary(reports_dir, outcomes)
        print(f"[pipeline] generated summary: {_rel(summary_path)}")

    failures = [o for o in outcomes if o.error]
    if not failures:
        return EXIT_OK, outcomes
    if keep_going and len(outcomes) == len(plan):
        return EXIT_PARTIAL_FAILURE, outcomes
    return failures[-1].exit_code, outcomes
