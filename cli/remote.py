"""ssh/rsync transport to the RZ/V2H-RDK board."""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

SSH_CONNECTION_FAILURE_CODE = 255

# Never removed from the workspace mirror, even though the board writes to it.
RUNS_DIR = ".drpai_runs"

REPO_SYNC_EXCLUDES = (
    ".git/",
    "__pycache__/",
    "reports/",
    "datasets_ground_truth/",
    "examples/",
    f"{RUNS_DIR}/",
)


@dataclass(frozen=True)
class BoardConfig:
    host: str
    user: str
    workspace: str
    venv: str | None = None
    ssh_key: str | None = None
    password_env: str | None = None


class RemoteError(Exception):
    def __init__(self, message: str, *, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def _rsh_argv(board: BoardConfig) -> list[str]:
    argv = []
    if board.password_env:
        argv += ["sshpass", "-e"]
    argv += ["ssh"]
    if board.ssh_key:
        argv += ["-i", board.ssh_key]
    return argv


def _subprocess_env(board: BoardConfig) -> dict[str, str] | None:
    if not board.password_env:
        return None
    password = os.environ.get(board.password_env)
    if password is None:
        raise RemoteError(
            f"environment variable {board.password_env!r} (board.password_env) is not set",
            exit_code=2,
        )
    env = os.environ.copy()
    env["SSHPASS"] = password
    return env


def _log(command: list[str], *, verbose: bool) -> None:
    if verbose:
        print("+", " ".join(shlex.quote(part) for part in command))


def run_ssh_command(
    board: BoardConfig, remote_command: str, *, verbose: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run one non-interactive ssh command. Returns the completed process; does not
    raise on the remote command's own exit code, only on ssh/transport failure."""
    argv = _rsh_argv(board) + [f"{board.user}@{board.host}", remote_command]
    _log(argv, verbose=verbose)
    proc = subprocess.run(
        argv, env=_subprocess_env(board), capture_output=True, text=True
    )
    if proc.returncode == SSH_CONNECTION_FAILURE_CODE:
        raise RemoteError(
            f"ssh connection to {board.user}@{board.host} failed: {proc.stderr.strip()}",
            exit_code=2,
        )
    return proc


def _rsync(args: list[str], board: BoardConfig, *, verbose: bool = False) -> None:
    rsh = " ".join(shlex.quote(part) for part in _rsh_argv(board))
    argv = ["rsync", "-az", "-e", rsh] + (["-v"] if verbose else []) + args
    _log(argv, verbose=verbose)
    proc = subprocess.run(argv, env=_subprocess_env(board), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RemoteError(f"rsync failed: {proc.stderr.strip()}", exit_code=2)


def check_board_reachable(board: BoardConfig, *, verbose: bool = False) -> None:
    """Raise RemoteError if the board is unreachable or its workspace isn't writable."""
    workspace = shlex.quote(board.workspace)
    # `test` prints nothing on failure, so the remote command writes its own reason to stderr.
    check = (
        f"if [ ! -d {workspace} ]; then echo 'workspace does not exist' >&2; exit 1; fi; "
        f"if [ ! -w {workspace} ]; then echo 'workspace is not writable' >&2; exit 1; fi"
    )
    proc = run_ssh_command(board, check, verbose=verbose)
    if proc.returncode != 0:
        reason = proc.stderr.strip() or f"remote check exited {proc.returncode}"
        raise RemoteError(
            f"board workspace check failed on {board.user}@{board.host} "
            f"(workspace={board.workspace!r}): {reason}. "
            "Create the workspace on the board, or correct board.workspace in the settings file.",
            exit_code=2,
        )


def sync_repository(
    board: BoardConfig, repo_root: Path, *, verbose: bool = False
) -> str:
    """Mirror the repository to <workspace>/drp-ai-deployment/, with --delete.
    Ground truth, reports, and bundled example models stay host-only and are excluded."""
    remote_path = f"{board.workspace}/drp-ai-deployment/"
    args = (
        ["--delete"]
        + [f"--exclude={pattern}" for pattern in REPO_SYNC_EXCLUDES]
        + [f"{repo_root}/", f"{board.user}@{board.host}:{remote_path}"]
    )
    _rsync(args, board, verbose=verbose)
    return f"{board.workspace}/drp-ai-deployment"


def sync_model(board: BoardConfig, model_path: Path, *, verbose: bool = False) -> str:
    """Mirror one RUHMI 3.0 model folder to <workspace>/<basename>/, with
    --delete. Returns the board-side path."""
    basename = Path(model_path).name
    remote_path = f"{board.workspace}/{basename}/"
    args = ["--delete", f"{model_path}/", f"{board.user}@{board.host}:{remote_path}"]
    _rsync(args, board, verbose=verbose)
    return f"{board.workspace}/{basename}"


def stage_job(
    board: BoardConfig, run_name: str, job_dir: Path, *, verbose: bool = False
) -> str:
    """Push a local staging directory (job.json + inputs/) to
    <workspace>/.drpai_runs/<run_name>/. Never --delete: board-side outputs (out/)
    must survive being written into the same directory afterward."""
    remote_run_dir = f"{board.workspace}/{RUNS_DIR}/{run_name}/"
    run_ssh_command(
        board, f"mkdir -p {shlex.quote(remote_run_dir)}", verbose=verbose
    )
    args = [f"{job_dir}/", f"{board.user}@{board.host}:{remote_run_dir}"]
    _rsync(args, board, verbose=verbose)
    return f"{board.workspace}/{RUNS_DIR}/{run_name}"


def build_run_job_command(
    board: BoardConfig, *, job_path: str, out_path: str, debug: bool = False
) -> str:
    """Build the remote shell command that runs the board job."""
    parts = _repo_command_prefix(board, f"{board.workspace}/drp-ai-deployment")
    prefix = "DEBUG=1 " if debug else ""
    parts.append(
        f"{prefix}python3 -m apps.board_runner.run_job "
        f"--job {shlex.quote(job_path)} --out {shlex.quote(out_path)}"
    )
    return " && ".join(parts)


def _repo_command_prefix(board: BoardConfig, remote_repo_root: str) -> list[str]:
    """Shell steps that enter the board repository and activate the venv. The venv is
    activated explicitly, because non-interactive ssh sessions do not source ~/.bashrc."""
    parts = [f"cd {shlex.quote(remote_repo_root)}"]
    if board.venv:
        parts.append(f". {shlex.quote(f'{board.venv}/bin/activate')}")
    return parts


def build_native_runtime(board: BoardConfig, remote_repo_root: str, *, verbose: bool = False) -> None:
    """Build the DRP-AI shim library on the board, or reuse its cache entry.

    Raises RemoteError with exit code 3 (board error) and the remote output when
    the build fails, so the run stops before any model loads."""
    command = " && ".join(
        _repo_command_prefix(board, remote_repo_root) + ["python3 -m drpai.native.loader --build"]
    )
    proc = run_ssh_command(board, command, verbose=verbose)
    if proc.returncode != 0:
        raise RemoteError(
            f"native runtime build failed on {board.user}@{board.host} (exit {proc.returncode}):\n"
            f"{proc.stdout}{proc.stderr}".rstrip(),
            exit_code=3,
        )


def execute_job(
    board: BoardConfig,
    *,
    job_path: str,
    out_path: str,
    debug: bool = False,
    verbose: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run apps.board_runner.run_job over ssh. The returned process's exit code is
    the board job's own exit code, propagated rather than raised, so the caller can
    capture stderr before deciding how to report a failure."""
    remote_command = build_run_job_command(
        board, job_path=job_path, out_path=out_path, debug=debug
    )
    return run_ssh_command(board, remote_command, verbose=verbose)


def fetch_results(
    board: BoardConfig, run_name: str, local_out_dir: Path, *, verbose: bool = False
) -> None:
    """Pull <workspace>/.drpai_runs/<run_name>/out/ back to the host."""
    remote_path = f"{board.workspace}/{RUNS_DIR}/{run_name}/out/"
    args = [f"{board.user}@{board.host}:{remote_path}", f"{local_out_dir}/"]
    _rsync(args, board, verbose=verbose)
