#!/usr/bin/env python3
"""Shared cache for CMake FetchContent dependency archives (SDL3, volk,
Vulkan-Headers, libchdr).

Reads the pinned URLs and SHA-256 digests directly from engine/gpu/CMakeLists.txt
and engine/cmake/libchdr.cmake so there is a single source of truth. Each archive
is downloaded, SHA-256 verified, and extracted once into:

    $PS2_DEPS_CACHE/<name>-<sha12>/        (default: ~/.cache/ps2port/deps)

Build scripts (linux.py, win_cross.py) pass -DFETCHCONTENT_SOURCE_DIR_<UPPER>=...
so AVX2/SSE4 and Linux/Windows builds share the extracted source trees instead of
re-downloading four archives per build directory. Set PS2_DEPS_CACHE=off to
disable the shared cache and let CMake FetchContent download directly.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile

ENGINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

_FETCHCONTENT_RE = re.compile(
    r"FetchContent_Declare\(\s*([A-Za-z0-9_]+)\s+"
    r"URL\s+(\S+)\s+"
    r"URL_HASH\s+SHA256=([0-9a-fA-F]{64})\s*\)",
    re.MULTILINE,
)

# Default dependencies cached for port builds (glslang is omitted when a host
# glslang binary is supplied via PS2_HOST_GLSLANG).
DEFAULT_DEPS = ("vulkan_headers", "volk", "sdl3", "libchdr", "steamaudio")


def default_cache_dir() -> str | None:
    """Return the shared deps cache directory, or None when disabled (PS2_DEPS_CACHE=off)."""
    env = os.environ.get("PS2_DEPS_CACHE", "").strip()
    if env.lower() in ("off", "0", "false", "no", "none"):
        return None
    if env:
        return os.path.abspath(os.path.expanduser(env))
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "ps2port", "deps")


def discover_specs(engine_dir: str = ENGINE) -> dict[str, tuple[str, str]]:
    """Parse pinned FetchContent_Declare(name URL ... URL_HASH SHA256=...) entries."""
    specs: dict[str, tuple[str, str]] = {}
    cmake_files = (
        os.path.join(engine_dir, "gpu", "CMakeLists.txt"),
        os.path.join(engine_dir, "cmake", "libchdr.cmake"),
        os.path.join(engine_dir, "cmake", "steam_audio.cmake"),
    )
    for path in cmake_files:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        for match in _FETCHCONTENT_RE.finditer(text):
            name, url, sha = match.group(1), match.group(2), match.group(3).lower()
            specs[name] = (url, sha)
    return specs


def _extract_tarball(archive: str, dest: str) -> None:
    with tarfile.open(archive, "r:*") as tar:
        try:
            tar.extractall(dest, filter="tar")
        except TypeError:
            # Python < 3.12 without PEP 706 filter parameter
            dest_real = os.path.realpath(dest)
            for member in tar.getmembers():
                target = os.path.realpath(os.path.join(dest_real, member.name))
                if target != dest_real and not target.startswith(dest_real + os.sep):
                    raise RuntimeError(f"deps_cache: unsafe archive path {member.name!r}")
            tar.extractall(dest)


def _extract_zip(archive: str, dest: str) -> None:
    dest_real = os.path.realpath(dest)
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            target = os.path.realpath(os.path.join(dest_real, member.filename))
            if target != dest_real and not target.startswith(dest_real + os.sep):
                raise RuntimeError(f"deps_cache: unsafe archive path {member.filename!r}")
        zf.extractall(dest)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dep(name: str, url: str, sha256: str, cache_dir: str) -> str:
    """Download, verify, and extract a single dependency into `cache_dir` if absent."""
    key = f"{name}-{sha256[:12]}"
    target = os.path.join(cache_dir, key)
    if os.path.isdir(target) and os.listdir(target):
        return target

    os.makedirs(cache_dir, exist_ok=True)
    tmp_root = tempfile.mkdtemp(prefix=f".{key}-", dir=cache_dir)
    try:
        is_zip = url.lower().endswith(".zip")
        archive = os.path.join(tmp_root, f"{name}.zip" if is_zip else f"{name}.tar.gz")
        print(f"deps_cache: downloading {name}...", flush=True)
        urllib.request.urlretrieve(url, archive)
        actual = _sha256_file(archive)
        if actual != sha256.lower():
            raise RuntimeError(
                f"deps_cache: SHA-256 mismatch for {name} (got {actual}, expected {sha256.lower()})"
            )
        extract_dir = os.path.join(tmp_root, "extract")
        os.makedirs(extract_dir)
        if is_zip:
            _extract_zip(archive, extract_dir)
        else:
            _extract_tarball(archive, extract_dir)
        entries = [os.path.join(extract_dir, e) for e in os.listdir(extract_dir)]
        if len(entries) == 1 and os.path.isdir(entries[0]):
            staged = entries[0]
        else:
            staged = extract_dir
        try:
            os.replace(staged, target)
        except OSError:
            if not (os.path.isdir(target) and os.listdir(target)):
                shutil.move(staged, target)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return target


def ensure_deps(
    cache_dir: str | None = None,
    names: tuple[str, ...] = DEFAULT_DEPS,
    engine_dir: str = ENGINE,
) -> dict[str, str]:
    """Ensure all requested dependencies are cached and return {name: dir_path}."""
    if cache_dir is None:
        cache_dir = default_cache_dir()
    if cache_dir is None:
        return {}
    specs = discover_specs(engine_dir)
    result: dict[str, str] = {}
    for name in names:
        if name not in specs:
            continue
        url, sha = specs[name]
        result[name] = ensure_dep(name, url, sha, cache_dir)
    return result


def cmake_args(dep_dirs: dict[str, str], root_override: str | None = None) -> list[str]:
    """Return -DFETCHCONTENT_SOURCE_DIR_<UPPER>=<path> flags for CMake.

    When `root_override` is given (e.g. `/deps` inside a Docker container where
    the cache directory is mounted), each directory's basename is joined under
    `root_override` using POSIX separators.
    """
    args: list[str] = []
    for name, path in sorted(dep_dirs.items()):
        if root_override is not None:
            mapped = root_override.rstrip("/") + "/" + os.path.basename(path)
        else:
            mapped = os.path.abspath(path).replace("\\", "/")
        args.append(f"-DFETCHCONTENT_SOURCE_DIR_{name.upper()}={mapped}")
    return args
