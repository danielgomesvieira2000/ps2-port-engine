#!/usr/bin/env python3
"""Windows x64 cross-builds from Linux: clang-cl + lld-link + llvm-rc + xwin.

Builds Vulkan-only Windows executables (ac2.exe and ac2-sse4.exe) natively on
Linux without booting Windows or Wine:

    python engine/tools/win_cross.py setup                        # download CRT & Windows SDK via xwin
    python engine/tools/win_cross.py --game games/<name> build    # <game>/build/windows/<target>.exe
    python engine/tools/win_cross.py --game games/<name> build --sse4
    python engine/tools/win_cross.py --game games/<name> package  # <game>/build/release/...-windows-x64.zip

Requires on Linux:
  - clang-cl, lld-link, llvm-rc, llvm-lib (LLVM / Clang)
  - cmake, ninja
  - glslang (or glslangValidator) on PATH, PS2_HOST_GLSLANG, or a Linux port build's glslang
  - xwin (auto-downloaded on `setup` if not installed) for the MSVC CRT & Windows SDK sysroot

Tradeoffs vs building on Windows:
  - Direct3D 11 fallback shaders require Windows' fxc.exe, so cross-builds are Vulkan-only.
  - Windows PGO is skipped; ThinLTO (game.json's "lto": true) and static hot-path hints run instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from ps2decomp import game as game_config  # noqa: E402
import port  # noqa: E402

XWIN_VERSION = "0.10.0"
XWIN_ASSETS = {
    "x86_64": (
        f"https://github.com/Jake-Shadle/xwin/releases/download/{XWIN_VERSION}/"
        f"xwin-{XWIN_VERSION}-x86_64-unknown-linux-musl.tar.gz",
        "d870eb4b2f390878af6da1ccd3cf321d22fcb72720984853b4be732ae597fc88",
    ),
    "aarch64": (
        f"https://github.com/Jake-Shadle/xwin/releases/download/{XWIN_VERSION}/"
        f"xwin-{XWIN_VERSION}-aarch64-unknown-linux-musl.tar.gz",
        "6d56d28537a86f37aa3d041318898f25ee3100c6b6ec332ad873c28faf37be23",
    ),
}


def fail(why: str) -> None:
    raise SystemExit("win_cross: " + why)


def default_sysroot() -> str:
    env = os.environ.get("PS2_XWIN_DIR")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "ps2port", "xwin")


def sysroot_ready(path: str) -> bool:
    return (os.path.isdir(os.path.join(path, "VC", "Tools", "MSVC"))
            and os.path.isdir(os.path.join(path, "Windows Kits", "10")))


def find_xwin() -> str | None:
    for candidate in (
        os.environ.get("PS2_XWIN_BIN"),
        shutil.which("xwin"),
        os.path.expanduser("~/.local/bin/xwin"),
        os.path.expanduser("~/.cargo/bin/xwin"),
    ):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def ensure_xwin_binary() -> str:
    found = find_xwin()
    if found:
        return found
    arch = platform.machine().lower()
    if arch in ("amd64", "x86_64"):
        arch = "x86_64"
    elif arch in ("arm64", "aarch64"):
        arch = "aarch64"
    if arch not in XWIN_ASSETS:
        fail(f"xwin not found and no prebuilt release known for {arch}; install with `cargo install xwin`")
    url, expected_sha = XWIN_ASSETS[arch]
    dest_dir = os.path.expanduser("~/.local/bin")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, "xwin")
    print(f"win_cross: downloading xwin {XWIN_VERSION} ({arch})...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, "xwin.tar.gz")
        urllib.request.urlretrieve(url, archive)
        if expected_sha:
            actual = hashlib.sha256(open(archive, "rb").read()).hexdigest()
            if actual != expected_sha:
                fail(f"xwin checksum mismatch (got {actual}, expected {expected_sha})")
        with tarfile.open(archive, "r:gz") as tar:
            member = next((m for m in tar.getmembers() if os.path.basename(m.name) == "xwin" and m.isfile()), None)
            if member is None:
                fail("xwin binary not found inside release archive")
            with tar.extractfile(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
    os.chmod(dest, 0o755)
    print(f"win_cross: installed xwin to {dest}", flush=True)
    return dest


def setup_sysroot(sysroot: str, force: bool = False) -> str:
    if sysroot_ready(sysroot) and not force:
        print(f"win_cross: sysroot already ready at {sysroot}")
        return sysroot
    xwin = ensure_xwin_binary()
    os.makedirs(os.path.dirname(sysroot), exist_ok=True)
    dl_cache = sysroot + "-dl"
    cmd = [
        xwin, "--accept-license", "--arch", "x86_64", "--cache-dir", dl_cache,
        "splat", "--use-winsysroot-style", "--preserve-ms-arch-notation",
        "--output", sysroot,
    ]
    print("+ " + " ".join(cmd), flush=True)
    result = subprocess.run(cmd)
    shutil.rmtree(dl_cache, ignore_errors=True)
    if result.returncode != 0 or not sysroot_ready(sysroot):
        fail(f"xwin splat failed (exit {result.returncode})")
    print(f"win_cross: sysroot ready at {sysroot}")
    return sysroot


def find_host_glslang(game) -> str:
    candidates = [
        os.environ.get("PS2_HOST_GLSLANG"),
        shutil.which("glslang"),
        shutil.which("glslangValidator"),
        game.path(os.path.join(game.build, "port", "cmake", "_deps", "glslang-build", "StandAlone", "glslang")),
        game.path(os.path.join(game.build, "linux", "cmake", "_deps", "glslang-build", "StandAlone", "glslang")),
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return os.path.abspath(path)
    fail("no host glslang found: install glslang (or glslangValidator), set PS2_HOST_GLSLANG, "
         "or run a Linux build first (`port.py build`)")


def require_tools() -> dict:
    tools = {}
    for name in ("clang-cl", "lld-link", "llvm-rc", "llvm-lib", "cmake", "ninja"):
        found = shutil.which(name)
        if not found:
            fail(f"missing required tool `{name}` on PATH")
        tools[name] = found
    return tools


def write_toolchain(path: str, sysroot: str, tools: dict) -> None:
    """CMake toolchain file targeting Windows x64 via clang-cl + lld-link + xwin."""
    # Quote sysroot safely for CMake string literals (sysroot may have spaces).
    sr = sysroot.replace("\\", "/")
    text = f"""# Generated by engine/tools/win_cross.py
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
set(CMAKE_CROSSCOMPILING TRUE)

set(CMAKE_C_COMPILER "{tools['clang-cl']}")
set(CMAKE_CXX_COMPILER "{tools['clang-cl']}")
set(CMAKE_LINKER "{tools['lld-link']}")
set(CMAKE_AR "{tools['llvm-lib']}")
set(CMAKE_RC_COMPILER "{tools['llvm-rc']}")
set(CMAKE_MT "")

set(CMAKE_C_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_CXX_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")

set(_ps2_winsysroot "{sr}")
set(CMAKE_C_FLAGS_INIT "--target=x86_64-pc-windows-msvc /winsysroot \\"${{_ps2_winsysroot}}\\"")
set(CMAKE_CXX_FLAGS_INIT "--target=x86_64-pc-windows-msvc /winsysroot \\"${{_ps2_winsysroot}}\\"")
set(CMAKE_EXE_LINKER_FLAGS_INIT "/winsysroot:\\"${{_ps2_winsysroot}}\\" /machine:x64")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "/winsysroot:\\"${{_ps2_winsysroot}}\\" /machine:x64")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "/winsysroot:\\"${{_ps2_winsysroot}}\\" /machine:x64")
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
    if old != text:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)


def game_json(game) -> dict:
    with open(game.path("game.json"), encoding="utf-8") as handle:
        return json.load(handle)


def build(game, sysroot: str, sse4: bool = False) -> str:
    if sys.platform == "win32":
        fail("you are already on Windows — use engine/tools/port.py directly")
    tools = require_tools()
    if not sysroot_ready(sysroot):
        fail(f"no xwin sysroot at {sysroot}: run `python engine/tools/win_cross.py setup` first")
    glslang = find_host_glslang(game)
    generated = port.generate(game)
    source = game.path("port")
    folder = "cmake-sse4" if sse4 else "cmake"
    binary = game.path(os.path.join(game.build, "win-cross", folder))
    toolchain = game.path(os.path.join(game.build, "win-cross", "toolchain-win64.cmake"))
    write_toolchain(toolchain, sysroot, tools)

    wanted = os.environ.get("PS2_LTO", "").lower()
    lto = "ON" if (wanted == "on" or (wanted != "off" and game_json(game).get("lto"))) else "OFF"
    jobs = port._build_jobs()
    target = os.path.basename(os.path.normpath(game.directory))

    configure = [
        tools["cmake"], "-S", source, "-B", binary, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_TOOLCHAIN_FILE={os.path.abspath(toolchain)}",
        f"-DCMAKE_MAKE_PROGRAM={tools['ninja']}",
        f"-DPS2_GENERATED_DIR={os.path.abspath(generated)}",
        f"-DPS2_HOST_GLSLANG={glslang}",
        "-DPS2HOST_AVX2=" + ("OFF" if sse4 else "ON"),
        f"-DPS2HOST_LTO={lto}",
        f"-DPS2HOST_LTO_JOBS={jobs}",
    ]
    compile_cmd = [tools["cmake"], "--build", binary, "--target", target, "-j", str(jobs)]

    for cmd in (configure, compile_cmd):
        print("+ " + " ".join(cmd[:8]) + (" ..." if len(cmd) > 8 else ""), flush=True)
        result = subprocess.run(cmd)
        if result.returncode != 0:
            fail(f"build failed (exit {result.returncode})")

    built = os.path.join(binary, target + ".exe")
    if not os.path.isfile(built):
        fail(f"expected executable not found at {built}")
    out_dir = game.path(os.path.join(game.build, "windows"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, target + ("-sse4.exe" if sse4 else ".exe"))
    shutil.copy2(built, out)
    print("win_cross: built %s (clang-cl, %s%s, Vulkan-only)"
          % (out, "SSE4.1" if sse4 else "AVX2", ", ThinLTO" if lto == "ON" else ""))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("setup", "build", "package"))
    parser.add_argument("--game", help="the game's directory (required for build/package)")
    parser.add_argument("--sse4", action="store_true", help="build the SSE4.1 fallback (<target>-sse4.exe)")
    parser.add_argument("--sysroot", default=default_sysroot(),
                        help="path to xwin Windows sysroot (default: $PS2_XWIN_DIR or ~/.cache/ps2port/xwin)")
    parser.add_argument("--force", action="store_true", help="setup: re-download/re-splat even if sysroot exists")
    args = parser.parse_args(argv)

    if args.action == "setup":
        setup_sysroot(args.sysroot, force=args.force)
        return 0
    if not args.game:
        parser.error("--game is required for " + args.action)
    game = game_config.load(args.game)
    if args.action == "build":
        build(game, args.sysroot, sse4=args.sse4)
        return 0
    if args.action == "package":
        import package as pkg
        old_argv = sys.argv
        try:
            sys.argv = ["package.py", "--game", args.game, "--platform", "windows"]
            pkg.main()
        finally:
            sys.argv = old_argv
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
