"""A game's release: the built port, its player README and the licences of
what it is built with, in one archive - checked to carry nothing of the
game's but its translated program, and nothing of the machine it was built on.

    python engine/tools/package.py --game games/<name>                    # Windows: a zip
    python engine/tools/package.py --game games/<name> --platform linux   # Linux: a .tar.gz

Linux: build first with engine/tools/linux.py (<game>/build/linux/<name>);
the archive is <release name>-<version>-linux-x64.tar.gz, the program
executable in it. Refused when it needs the C++ runtime installed
(libstdc++, libgcc_s: linux.py links them in) or names a folder of the
machine; the notices are the Windows build's (the same libraries'
sources), so build that too.

Build first (engine/tools/port.py --game games/<name> pgo for the
profile-guided build - or build - then --sse4 build). Written to
<game>/build/release/<release name>-<version>-windows-x64.zip (build/ is never
committed). Refuses:
  - a build carrying an icon made from the disc (build/port/icon.ico: the
    publisher's artwork, for a player's own build only) - delete it and
    build again;
  - an executable that needs the Visual C++ runtime installed (it must be
    linked in), or that names a folder of the machine it was built on.

What is the game's own comes from its game.json:
  "title"      the game's name (the notices' heading);
  "version"    the release's version ({version} in the README is replaced);
  "release"    optional: {"name": the zip's and its folder's name (default:
               the title's letters and digits, then "-PC"),
               "extras": {path in the zip: file in the game's directory}
               - more text files for the player (a texture pack folder's
               README, say), written with Windows line ends,
               "programs": [the Windows build's other programs that go
               with the game, "Tool.exe"], checked as the game is,
               "notices": {what: file in the game's directory} - the
               licences of what these are built with, beside the port's own,
               "github": "owner/repository" - where the game's update
               check (engine/host/src/updater.cpp) finds its releases,
               and its crash reports' GitHub issues}.
The player README is the game's port/release/README.txt.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import zipfile

ENGINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ENGINE)

# The libraries built into the port, and where their licence is in their source.
LICENCES = [
    ("SDL 3", "sdl3-src", ["LICENSE.txt"]),
    ("volk", "volk-src", ["LICENSE.md"]),
    ("glslang", "glslang-src", ["LICENSE.txt"]),
    ("Vulkan-Headers", "vulkan_headers-src", ["LICENSE.md", "LICENSE.txt"]),
]
# Single headers built in for texture packs and custom songs
# (engine/host/CMakeLists.txt): the licence in each, from where it starts to
# where its comment ends.
HEADER_LICENCES = [
    ("xxHash", "xxhash.h", "xxHash - Extremely Fast Hash algorithm"),
    ("bcdec", "bcdec.h", "This software is available under 2 licenses"),
    ("stb_image", "stb_image.h", "This software is available under 2 licenses"),
    ("minimp3", "minimp3.h", "To the extent possible under law"),
]
# Files of the engine's own third-party code: (name, path in the engine).
FILE_LICENCES = [
    ("SMAA", os.path.join("gpu", "third_party", "smaa", "LICENSE.txt")),
]


def fail(why):
    raise SystemExit("package: " + why)


def header_licence(headers, name, start):
    path = os.path.join(headers, name)
    if not os.path.exists(path):
        fail("no %s in %s: build first" % (name, headers))
    text = open(path, encoding="utf-8", errors="replace").read()
    at = text.find(start)
    end = text.find("*/", at)
    if at < 0 or end < 0:
        fail("no licence found in %s" % path)
    lines = [line.rstrip() for line in text[at:end].splitlines()]
    return "\n".join(line[3:] if line.startswith(" * ") else line.lstrip(" *") for line in lines).strip()


def imports(build, exe):
    """The DLLs the executable imports (dumpbin, with the compiler's environment)."""
    from ps2decomp import cppcheck
    script = os.path.join(build, "release_dumpbin.bat")
    with open(script, "w") as f:
        f.write('@echo off\ncall "%s" >nul\ndumpbin /nologo /dependents "%s"\n' % (cppcheck.find_vcvars(), exe))
    out = subprocess.run(["cmd", "/c", script], capture_output=True, text=True).stdout
    return sorted(set(m.lower() for m in re.findall(r"^\s+(\S+\.dll)\s*$", out, re.M)))


def check_executable(build, exe, roots):
    dlls = imports(build, exe)
    runtime = [d for d in dlls if d.startswith(("msvcp", "vcruntime", "ucrtbase", "api-ms-win-crt"))]
    if runtime:
        fail("%s needs the Visual C++ runtime installed (%s): it must be linked in"
             % (os.path.basename(exe), ", ".join(runtime)))
    data = open(exe, "rb").read()
    for folder in roots:
        for form in (folder, folder.replace("\\", "/")):
            if form.encode() in data or form.lower().encode() in data:
                fail("%s names a folder of this machine: %s" % (os.path.basename(exe), form))
    if re.search(rb"[A-Za-z]:\\Users\\[^\\\x00]{1,64}\\", data):
        fail("%s names a user's folder" % os.path.basename(exe))
    return dlls


def elf_needed(path):
    """A Linux program's DT_NEEDED libraries (an ELF64 little-endian's dynamic section)."""
    import struct
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        fail("%s is not a 64-bit little-endian ELF" % path)
    phoff, = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    loads, dynamic = [], None
    for i in range(phnum):
        p_type, _, p_offset, p_vaddr, _, p_filesz = struct.unpack_from("<IIQQQQ", data, phoff + i * phentsize)
        if p_type == 1:
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == 2:
            dynamic = (p_offset, p_filesz)
    if not dynamic:
        return []

    def file_offset(vaddr):
        for v, o, n in loads:
            if v <= vaddr < v + n:
                return o + vaddr - v
        fail("%s: an address outside its segments" % path)

    entries, strtab = [], None
    for at in range(dynamic[0], dynamic[0] + dynamic[1], 16):
        tag, value = struct.unpack_from("<qQ", data, at)
        if tag == 0:
            break
        if tag == 1:
            entries.append(value)
        elif tag == 5:
            strtab = file_offset(value)
    names = []
    for offset in entries:
        end = data.index(b"\0", strtab + offset)
        names.append(data[strtab + offset:end].decode())
    return names


def check_linux(exe, roots):
    needed = elf_needed(exe)
    runtime = [n for n in needed if n.startswith(("libstdc++", "libgcc_s"))]
    if runtime:
        fail("%s needs the C++ runtime installed (%s): build it with engine/tools/linux.py" %
             (os.path.basename(exe), ", ".join(runtime)))
    data = open(exe, "rb").read()
    for folder in roots:
        for form in (folder, folder.replace("\\", "/")):
            if form.encode() in data:
                fail("%s names a folder of this machine: %s" % (os.path.basename(exe), form))
    # (linux.py's container: the repository at /src, the build at /build)
    found = re.search(rb"/(?:src|build)/[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+", data)
    if found:
        fail("%s names a folder of the container it was built in: %s" % (os.path.basename(exe), found.group().decode()))
    if re.search(rb"/(?:home|Users)/[^/\x00]{1,64}/", data):
        fail("%s names a user's folder" % os.path.basename(exe))
    return needed


def notices(title, deps, headers, more=()):
    heading = "Third-party software in the %s PC port" % title
    lines = [heading, "=" * len(heading), ""]
    for name, folder, files in LICENCES:
        path = next((os.path.join(deps, folder, f) for f in files if os.path.exists(os.path.join(deps, folder, f))),
                    None)
        if not path:
            fail("no licence for %s in %s" % (name, os.path.join(deps, folder)))
        with open(path, encoding="utf-8", errors="replace") as f:
            lines += ["-" * 72, name, "-" * 72, f.read().strip(), ""]
    for name, header, start in HEADER_LICENCES:
        lines += ["-" * 72, name, "-" * 72, header_licence(headers, header, start), ""]
    for name, relative in FILE_LICENCES:
        path = os.path.join(ENGINE, relative)
        if not os.path.exists(path):
            fail("no licence for %s at %s" % (name, path))
        with open(path, encoding="utf-8", errors="replace") as f:
            lines += ["-" * 72, name, "-" * 72, f.read().strip(), ""]
    for name, path in more:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines += ["-" * 72, name, "-" * 72, f.read().strip(), ""]
    return "\r\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", required=True, help="the game's directory (with game.json)")
    parser.add_argument("--platform", default="windows", choices=("windows", "linux"))
    parser.add_argument("--native-only", action="store_true",
                        help="the builds of port.py (or linux.py) build --native-only")
    args = parser.parse_args()
    game = os.path.abspath(args.game)
    root = os.path.normpath(os.path.join(ENGINE, ".."))
    target = os.path.basename(os.path.normpath(game))
    with open(os.path.join(game, "game.json"), encoding="utf-8") as f:
        spec = json.load(f)
    title = spec.get("title") or spec.get("name") or target
    version = spec.get("version", "0.0.0")
    release = spec.get("release") or {}
    build = os.path.join(game, "build")
    cmake = os.path.join(build, "port", "cmake-native" if args.native_only else "cmake")
    if args.platform == "linux":
        return package_linux(game, target, title, version, release, build, cmake, root)
    exe = os.path.join(cmake, target + ".exe")
    # The build for processors without AVX2 (port.py build --sse4), which the
    # main one starts on one (engine/host/src/cpu_check.cpp).
    exe_sse4 = os.path.join(cmake, target + "-sse4.exe")
    if not os.path.exists(exe):
        fail("no build at %s: build first" % exe)
    if not os.path.exists(exe_sse4):
        fail("no build at %s: build it (python engine/tools/port.py --game %s build --sse4)" % (exe_sse4, args.game))
    if os.path.getmtime(exe_sse4) < os.path.getmtime(exe) - 3600:
        fail("%s is older than %s.exe: build it again (port.py build --sse4)" % (exe_sse4, target))
    if os.path.exists(os.path.join(build, "port", "icon.ico")):
        fail("build/port/icon.ico is the disc-made logo (the publisher's artwork): delete it, build again")
    roots = {os.path.expanduser("~"), root}
    programs = [os.path.join(cmake, name) for name in release.get("programs") or []]
    for path in programs:
        if not os.path.exists(path):
            fail("no %s in %s: build first" % (os.path.basename(path), cmake))
        check_executable(build, path, roots)
    dlls = []
    for path in (exe, exe_sse4):
        dlls = check_executable(build, path, roots)
    more = [(what, os.path.join(game, path)) for what, path in (release.get("notices") or {}).items()]
    text = notices(title, os.path.join(cmake, "_deps"), os.path.join(cmake, "ps2host", "third_party"), more)
    with open(os.path.join(game, "port", "release", "README.txt"), encoding="utf-8") as f:
        readme = f.read().replace("{version}", version)
    name = "%s-%s" % (release.get("name") or re.sub(r"[^A-Za-z0-9]", "", title) + "-PC", version)
    out_dir = os.path.join(build, "release")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "%s-windows-x64.zip" % name)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(exe, "%s/%s.exe" % (name, target))
        z.write(exe_sse4, "%s/%s-sse4.exe" % (name, target))
        for path in programs:
            z.write(path, "%s/%s" % (name, os.path.basename(path)))
        z.writestr("%s/README.txt" % name, readme.replace("\n", "\r\n"))
        z.writestr("%s/THIRD-PARTY-NOTICES.txt" % name, text)
        for inside, source in (release.get("extras") or {}).items():
            with open(os.path.join(game, source), encoding="utf-8") as f:
                z.writestr("%s/%s" % (name, inside), f.read().replace("\n", "\r\n"))
    print("package: %s (%.1f MB; imports %s)" % (out, os.path.getsize(out) / 1e6, ", ".join(dlls)))


def package_linux(game, target, title, version, release, build, cmake, root):
    import tarfile
    import io
    import time
    exe = os.path.join(build, "linux", target)
    if not os.path.exists(exe):
        fail("no build at %s: build it (python engine/tools/linux.py --game %s build)" % (exe, game))
    if os.path.exists(os.path.join(build, "port", "icon.ico")):
        fail("build/port/icon.ico is the disc-made logo (the publisher's artwork): delete it, build again")
    # The build for processors without AVX2 (linux.py build --sse4), which the
    # main one starts on such a processor - as the Windows package has it.
    exe_sse4 = exe + "-sse4"
    if not os.path.exists(exe_sse4):
        fail("no build at %s: build it (python engine/tools/linux.py --game %s build --sse4)" % (exe_sse4, game))
    if os.path.getmtime(exe_sse4) < os.path.getmtime(exe) - 3600:
        fail("%s is older than %s: build it again (linux.py build --sse4)" % (exe_sse4, target))
    needed = check_linux(exe, {os.path.expanduser("~"), root})
    for library in check_linux(exe_sse4, {os.path.expanduser("~"), root}):
        if library not in needed:
            needed.append(library)
    programs = [os.path.join(build, "linux", os.path.splitext(name)[0]) for name in release.get("programs") or []]
    for path in programs:
        if not os.path.exists(path):
            fail("no %s in %s: build it (linux.py build)" % (os.path.basename(path), os.path.dirname(path)))
        needed += [n for n in check_linux(path, {os.path.expanduser("~"), root}) if n not in needed]
    more = [(what, os.path.join(game, path)) for what, path in (release.get("notices") or {}).items()]
    text = notices(title, os.path.join(cmake, "_deps"), os.path.join(cmake, "ps2host", "third_party"), more)
    with open(os.path.join(game, "port", "release", "README.txt"), encoding="utf-8") as f:
        readme = f.read().replace("{version}", version)
    # Where Linux differs, a page of its own in front (port/release/README_LINUX.txt).
    first = os.path.join(game, "port", "release", "README_LINUX.txt")
    if os.path.exists(first):
        with open(first, encoding="utf-8") as f:
            readme = f.read().replace("{version}", version).rstrip() + "\n\n\n" + readme
    name = "%s-%s" % (release.get("name") or re.sub(r"[^A-Za-z0-9]", "", title) + "-PC", version)
    out_dir = os.path.join(build, "release")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "%s-linux-x64.tar.gz" % name)
    now = time.time()

    def add_bytes(tar, path, data, mode=0o644):
        info = tarfile.TarInfo(path)
        info.size = len(data)
        info.mode = mode
        info.mtime = now
        tar.addfile(info, io.BytesIO(data))

    with tarfile.open(out, "w:gz", compresslevel=9) as tar:
        for path, inside in ((exe, target), (exe_sse4, target + "-sse4")):
            with open(path, "rb") as f:
                add_bytes(tar, "%s/%s" % (name, inside), f.read(), 0o755)
        for path in programs:
            with open(path, "rb") as f:
                add_bytes(tar, "%s/%s" % (name, os.path.basename(path)), f.read(), 0o755)
        add_bytes(tar, "%s/README.txt" % name, readme.encode("utf-8"))
        add_bytes(tar, "%s/THIRD-PARTY-NOTICES.txt" % name, text.replace("\r\n", "\n").encode("utf-8"))
        for inside, source in (release.get("extras") or {}).items():
            with open(os.path.join(game, source), encoding="utf-8") as f:
                add_bytes(tar, "%s/%s" % (name, inside), f.read().encode("utf-8"))
    print("package: %s (%.1f MB; needs %s)" % (out, os.path.getsize(out) / 1e6, ", ".join(needed)))


if __name__ == "__main__":
    main()
