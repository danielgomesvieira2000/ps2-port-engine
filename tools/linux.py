#!/usr/bin/env python3
"""Linux: a port built and tested for Linux (x86-64) in a container, from
Windows or Linux alike - Docker with the image in tools/linux/Dockerfile
(clang 19, CMake, Ninja, SDL's system headers, Mesa's Vulkan: lavapipe draws on
the processor, so the GPU renderer runs its tests without a GPU).

    python engine/tools/linux.py --game games/<name> build          # <game>/build/linux/<target>
    python engine/tools/linux.py --game games/<name> build --sse4   # <target>-sse4: without AVX2
    python engine/tools/linux.py --game games/<name> test [--runs car_select,race] [--gpu]
    python engine/tools/linux.py --game games/<name> shell          # a shell in the container

The repository (the folder holding engine/ and games/) is mounted at /src;
the build is kept in a Docker volume (ps2port_linux_<target>: building on the
mounted Windows folder is slow) and the program copied out. The dispatch
table is generated first, here (port.py's), as for every build. `test` runs
the host's tests, the renderer's (on lavapipe), then regress.py's runs with
the software GS (--gpu: with lavapipe's Vulkan - its pictures are its own,
as an Intel GPU's are, so a count, not a pass, against NVIDIA's recordings).
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from ps2decomp import game as game_config  # noqa: E402
import port  # noqa: E402

IMAGE = "ps2port-linux"


def run(cmd, **kw):
    print("+ " + " ".join(cmd[:6]) + (" ..." if len(cmd) > 6 else ""), flush=True)
    result = subprocess.run(cmd, **kw)
    if result.returncode != 0:
        raise SystemExit("linux: %s failed (%d)" % (cmd[0], result.returncode))
    return result


def root_of(game) -> str:
    """The repository: the nearest folder above the game holding engine/."""
    here = os.path.abspath(game.directory)
    while True:
        if os.path.isdir(os.path.join(here, "engine", "host")):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            raise SystemExit("linux: no engine/ above %s" % game.directory)
        here = parent


def inside(root: str, path: str) -> str:
    """`path` as the container sees it (under /src)."""
    rel = os.path.relpath(os.path.abspath(path), root)
    if rel.startswith(".."):
        raise SystemExit("linux: %s is not inside %s" % (path, root))
    return "/src/" + rel.replace(os.sep, "/")


def _answers() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def docker_up(wait_s: int = 30):
    """Docker's engine answering. Docker Desktop's engine stops answering now
    and then (idle, its resource saver; or the machine short of memory) and
    does not come back by itself: after `wait_s`, `docker desktop restart`
    once (Docker Desktop's own command), then told how to start it."""
    for attempt in range(max(1, wait_s // 5)):
        if _answers():
            return
        if attempt == 0:
            print("linux: waiting for Docker's engine...", flush=True)
        time.sleep(5)
    print("linux: restarting Docker Desktop (docker desktop restart)", flush=True)
    subprocess.run(["docker", "desktop", "restart"], capture_output=True, timeout=300)
    for _ in range(24):
        if _answers():
            return
        time.sleep(5)
    raise SystemExit("linux: Docker's engine does not answer: start Docker Desktop (or `docker desktop restart`)")


def image():
    """The image, made (or brought up to date: Docker's cache) from tools/linux."""
    docker_up()
    run(["docker", "build", "-q", "-t", IMAGE, os.path.join(HERE, "linux")], stdout=subprocess.DEVNULL)


def container(game, script: str, interactive: bool = False):
    root = root_of(game)
    target = port_target(game)
    cmd = ["docker", "run", "--rm", "-v", root + ":/src", "-v", "ps2port_linux_%s:/build" % target, "-w", "/src"]
    if interactive:
        cmd += ["-it", IMAGE, "bash"]
    else:
        cmd += [IMAGE, "bash", "-c", script]
    env = dict(os.environ)
    env["MSYS_NO_PATHCONV"] = "1"       # (Git Bash's path rewriting off: these are the container's)
    return run(cmd, env=env)


def port_target(game) -> str:
    return os.path.basename(os.path.normpath(game.directory))


LICENCE_EXPORT_FILES = (
    "_deps/sdl3-src/LICENSE.txt",
    "_deps/volk-src/LICENSE.md",
    "_deps/glslang-src/LICENSE.txt",
    "_deps/vulkan_headers-src/LICENSE.md",
    "_deps/vulkan_headers-src/LICENSE.txt",
    "_deps/libchdr-src/LICENSE.txt",
    "_deps/libchdr-src/deps/lzma-25.01/LICENSE",
    "_deps/libchdr-src/src/libchdr_chd.c",
    "_deps/libchdr-src/deps/miniz-3.1.1/miniz.c",
    "_deps/libchdr-src/include/dr_libs/dr_flac.h",
    "ps2host/third_party/xxhash.h",
    "ps2host/third_party/bcdec.h",
    "ps2host/third_party/stb_image.h",
    "ps2host/third_party/minimp3.h",
)


def _find_clang() -> tuple[str, str]:
    for c, cxx in (("clang-19", "clang++-19"), ("clang", "clang++")):
        if shutil.which(c) and shutil.which(cxx):
            return c, cxx
    raise SystemExit("linux: clang / clang++ not found on PATH")


def _export_licences_script(build_dir: str, dest_dir: str) -> str:
    files = " ".join(shlex.quote(f) for f in LICENCE_EXPORT_FILES)
    return (
        f"mkdir -p {shlex.quote(dest_dir)} && "
        f"(cd {shlex.quote(build_dir)} && for f in {files}; do "
        f"[ -f \"$f\" ] && cp --parents \"$f\" {shlex.quote(dest_dir)}/; done; true)"
    )


def build(game, jobs: int, sse4: bool = False, native: bool = False):
    """`sse4`: the build for processors without AVX2 (PS2HOST_AVX2=OFF),
    <target>-sse4 beside the main one - which starts it on such a processor
    (host/src/cpu_check.cpp). `native`: build directly on the Linux host
    instead of inside the Ubuntu 22.04 Docker container."""
    generated = port.generate(game)
    root = root_of(game)
    target = port_target(game)
    folder = target + ("-sse4" if sse4 else "")
    out = game.path(os.path.join(game.build, "linux"))
    os.makedirs(out, exist_ok=True)
    # ThinLTO where the game asks for it (game.json's "lto", as port.py's;
    # PS2_LTO=on/off overrides): its link compiles the files again, a VU
    # file's 2 GB and more - fewer at once than the compiler's jobs.
    wanted = os.environ.get("PS2_LTO", "").lower()
    lto = wanted == "on" or (wanted != "off" and bool(port._game_json(game).get("lto")))
    if native:
        if not sys.platform.startswith("linux"):
            raise SystemExit("linux: --native requires a Linux host")
        c_comp, cxx_comp = _find_clang()
        cmake_dir = os.path.join(out, "cmake-sse4" if sse4 else "cmake")
        configure = [
            "cmake", "-S", game.path("port"), "-B", cmake_dir, "-G", "Ninja",
            f"-DCMAKE_C_COMPILER={c_comp}",
            f"-DCMAKE_CXX_COMPILER={cxx_comp}",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPS2_GENERATED_DIR={os.path.abspath(generated)}",
            f"-DPS2HOST_LTO={'ON' if lto else 'OFF'}",
            f"-DPS2HOST_LTO_JOBS={max(1, jobs // 2)}",
            f"-DPS2HOST_AVX2={'OFF' if sse4 else 'ON'}",
            "-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc",
        ]
        if os.environ.get("PS2_HOST_GLSLANG"):
            configure.append(f"-DPS2_HOST_GLSLANG={os.environ['PS2_HOST_GLSLANG']}")
        run(configure)
        run(["cmake", "--build", cmake_dir, "-j", str(jobs)])
        shutil.copy2(os.path.join(cmake_dir, target), os.path.join(out, folder))
        print("built %s%s (native)" % (os.path.join(out, folder), " (ThinLTO)" if lto else ""))
        return
    cmake_export = inside(root, os.path.join(out, "cmake"))
    script = " && ".join([
        "cmake -S %s -B /build/%s -G Ninja -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19 "
        "-DCMAKE_BUILD_TYPE=Release -DPS2_GENERATED_DIR=%s -DPS2HOST_LTO=%s -DPS2HOST_LTO_JOBS=%d "
        "-DPS2HOST_AVX2=%s '-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc' > /build/configure.log"
        % (inside(root, game.path("port")), folder, inside(root, generated), "ON" if lto else "OFF",
           max(1, jobs // 2), "OFF" if sse4 else "ON"),
        "cmake --build /build/%s -j %d" % (folder, jobs),
        "cp /build/%s/%s %s/%s" % (folder, target, inside(root, out), folder),
        _export_licences_script("/build/%s" % folder, cmake_export),
    ])
    container(game, script)
    print("built %s%s" % (os.path.join(out, folder), " (ThinLTO)" if lto else ""))


def test(game, runs: str, gpu: bool, renderer: str = "", native: bool = False):
    root = root_of(game)
    target = port_target(game)
    if native:
        if not sys.platform.startswith("linux"):
            raise SystemExit("linux: --native requires a Linux host")
        cmake_dir = game.path(os.path.join(game.build, "linux", "cmake"))
        run([os.path.join(cmake_dir, "ps2host", "ps2host_tests")])
        gpu_tests = os.path.join(cmake_dir, "ps2gpu", "ps2gpu_tests")
        if shutil.which("xvfb-run"):
            run(["xvfb-run", "-a", gpu_tests])
        else:
            run([gpu_tests])
        env = dict(os.environ)
        if renderer:
            env["PS2HOST_RENDERER"] = renderer
        for r in [r for r in runs.split(",") if r]:
            cmd = [sys.executable, os.path.join(HERE, "regress.py"), "--game", game.directory, r,
                   "--exe", os.path.join(cmake_dir, target)]
            if gpu:
                cmd.append("--gpu")
            if shutil.which("xvfb-run"):
                cmd = ["xvfb-run", "-a"] + cmd
            run(cmd, env=env)
        return
    steps = ["/build/%s/ps2host/ps2host_tests | tail -1" % target,
             "/build/%s/ps2gpu/ps2gpu_tests | tail -1" % target]
    # A run with --window gets an X server of its own (Xvfb); PS2HOST_RENDERER
    # picks its display (sdl: SDL's 2D renderer, as on a PC without Vulkan).
    chosen = "PS2HOST_RENDERER=%s " % shlex.quote(renderer) if renderer else ""
    for r in [r for r in runs.split(",") if r]:
        steps.append("%sxvfb-run -a python3 engine/tools/regress.py --game %s %s --exe /build/%s/%s%s | grep -E '^  [^ ]|recorded'"
                     % (chosen, shlex.quote(inside(root, game.directory)), r, target, target,
                        " --gpu" if gpu else ""))
    container(game, "set -o pipefail; " + " && ".join(steps))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("action", nargs="?", default="build", choices=("build", "test", "shell"))
    parser.add_argument("--runs", default="", help="test: regress.py runs, by commas")
    parser.add_argument("--gpu", action="store_true", help="test: the runs with the GPU renderer (lavapipe)")
    parser.add_argument("--renderer", default="", help="test: PS2HOST_RENDERER for the runs (sdl, vulkan)")
    parser.add_argument("--jobs", type=int, default=0, help="build: compile jobs (default: 6 in Docker, auto for --native)")
    parser.add_argument("--sse4", action="store_true",
                        help="build: the build for processors without AVX2 (<target>-sse4 beside the main one)")
    parser.add_argument("--native", action="store_true",
                        help="build/test directly on the Linux host instead of in Docker")
    args = parser.parse_args(argv)
    game = game_config.from_args(args)
    if args.native and args.action == "shell":
        raise SystemExit("linux: shell is only for Docker mode")
    if not args.native:
        image()
    jobs = args.jobs or (port._build_jobs() if args.native else 6)
    if args.action == "build":
        build(game, jobs, args.sse4, native=args.native)
    elif args.action == "test":
        test(game, args.runs, args.gpu, args.renderer, native=args.native)
    else:
        container(game, "", interactive=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
