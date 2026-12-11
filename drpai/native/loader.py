"""Build, cache, and load the DRP-AI shim library on the board.

The library is compiled on the board because it links against the kernel
header `linux/drpai.h` of the installed DRP-AI driver. The cache lives outside
the repository, because the host mirrors the repository with `rsync --delete`.

Command line: `python3 -m drpai.native.loader --build [--cache-dir PATH]`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent
SOURCES = ("DrpAiRuntimeWrapper.cpp", "drpai_shim.cpp")
HEADERS = ("DrpAiRuntimeWrapper.h",)
# -w silences the vendored wrapper, which is kept byte-identical to upstream.
CXXFLAGS = ("-O3", "-std=c++17", "-shared", "-fPIC", "-DV2H", "-mtune=cortex-a55", "-w")
DEVICE_PATH = Path("/dev/drpai0")
# Driver headers that the shim compiles against. A board image upgrade can change them
# while the cache outside the repository survives, so they are part of the cache key.
SYSTEM_HEADERS = (Path("/usr/include/linux/drpai.h"),)


class NativeBuildError(RuntimeError):
    pass


def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "drp-ai-deployment"


def _compiler() -> str:
    return os.environ.get("CXX") or "g++"


def library_hash(cxx: str) -> str:
    """Hash of the compiler name, the flags, the sources, and the driver headers, so that a
    change to any of them gives a new cache entry."""
    digest = hashlib.sha256()
    for part in (cxx,) + CXXFLAGS:
        digest.update(part.encode() + b"\0")
    for name in SOURCES + HEADERS:
        digest.update(name.encode() + b"\0")
        digest.update((NATIVE_DIR / name).read_bytes())
    for header in SYSTEM_HEADERS:
        digest.update(str(header).encode() + b"\0")
        digest.update(header.read_bytes() if header.is_file() else b"<missing>")
    return digest.hexdigest()[:16]


def library_path(cache_dir: Path, cxx: str) -> Path:
    return Path(cache_dir) / f"libdrpai_shim-{library_hash(cxx)}.so"


def build_library(cache_dir: Path | None = None, *, cxx: str | None = None) -> Path:
    """Return the cached library, compiling it first when the cache has no entry.

    Raises:
        NativeBuildError: If the compiler is missing or fails.
    """
    cxx = cxx or _compiler()
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    target = library_path(cache_dir, cxx)
    if target.is_file():
        return target

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Compile to a temporary name and rename, so a concurrent build never exposes a partial file.
    fd, tmp_name = tempfile.mkstemp(dir=cache_dir, suffix=".so.tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    argv = [cxx, *CXXFLAGS, "-I", str(NATIVE_DIR), *(str(NATIVE_DIR / s) for s in SOURCES), "-o", str(tmp)]
    try:
        try:
            proc = subprocess.run(argv, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise NativeBuildError(f"C++ compiler '{cxx}' not found. Install g++ on the board or set CXX.") from exc
        if proc.returncode != 0:
            raise NativeBuildError(f"building {target.name} failed:\n{proc.stdout}{proc.stderr}")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def load_library(cache_dir: Path | None = None) -> ctypes.CDLL:
    """Build the library when needed and return it with argument types configured."""
    from drpai.native import binding

    return binding.configure(ctypes.CDLL(str(build_library(cache_dir))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the DRP-AI shim library.")
    parser.add_argument("--build", action="store_true", help="Build the library when the cache has no entry")
    parser.add_argument("--cache-dir", type=Path, help="Cache folder (default: ~/.cache/drp-ai-deployment)")
    args = parser.parse_args(argv)
    if not args.build:
        parser.print_help()
        return 0
    if not DEVICE_PATH.exists():
        print(f"DRP-AI device {DEVICE_PATH} not found. Check the DRP-AI driver on the board.", file=sys.stderr)
        return 1
    try:
        path = build_library(args.cache_dir)
    except NativeBuildError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
