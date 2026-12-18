"""A game's release: the built port, its player README and the licences of
what it is built with, in one archive - checked to carry nothing of the
game's but its translated program, and nothing of the machine it was built on.

    python engine/tools/package.py --game games/<name>                                     # Windows: a zip
    python engine/tools/package.py --game games/<name> --platform linux                    # Linux: a .tar.gz
    python engine/tools/package.py --game games/<name> --platform linux --format appimage  # Linux: an .AppImage
    python engine/tools/package.py --game games/<name> --platform linux --format all       # Linux: .tar.gz + .AppImage

Linux: build first with engine/tools/linux.py (<game>/build/linux/<name>);
the release is <release name>-<version>-linux-x64.tar.gz and/or
<release name>-<version>-linux-x64.AppImage, with both AVX2 and SSE4.1
executables inside. Refused when a binary needs the C++ runtime installed
(libstdc++, libgcc_s: linux.py links them in) or names a folder of the
machine.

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
               "app_name": optional name the AppImage's menu entry shows
               (default: the title),
               "icon": optional relative path to a clean-room PNG icon for
               Linux AppImage builds (defaults to port/icon.png or
               assets/icon.png),
               "github": "owner/repository" - where the game's update
               check (engine/host/src/updater.cpp) finds its releases,
               and its crash reports' GitHub issues}.
The player README is the game's port/release/README.txt.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ENGINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ENGINE)

APPIMAGETOOL_VERSION = "1.9.1"
APPIMAGETOOL_ASSETS = {
    "x86_64": (
        f"https://github.com/AppImage/appimagetool/releases/download/{APPIMAGETOOL_VERSION}/"
        "appimagetool-x86_64.AppImage",
        "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0",
    ),
    "aarch64": (
        f"https://github.com/AppImage/appimagetool/releases/download/{APPIMAGETOOL_VERSION}/"
        "appimagetool-aarch64.AppImage",
        "f0837e7448a0c1e4e650a93bb3e85802546e60654ef287576f46c71c126a9158",
    ),
}

# The libraries built into the port, and where their licence is in their source.
# Optional entries (4th field True) are included when present (glslang is a
# build-time shader compiler skipped in cross-builds that pass PS2_HOST_GLSLANG).
LICENCES = [
    ("SDL 3", "sdl3-src", ["LICENSE.txt"], False),
    ("volk", "volk-src", ["LICENSE.md"], False),
    ("glslang", "glslang-src", ["LICENSE.txt"], True),
    ("Vulkan-Headers", "vulkan_headers-src", ["LICENSE.md", "LICENSE.txt"], False),
    ("libchdr", "libchdr-src", ["LICENSE.txt"], False),
    ("LZMA SDK (in libchdr)", os.path.join("libchdr-src", "deps", "lzma-25.01"), ["LICENSE"], False),
]
# Sources built into libchdr whose licence is in the source itself: (name,
# path in the build's _deps, where the licence starts).
DEP_HEADER_LICENCES = [
    ("libchdr's MAME code (chd, cdrom, huffman, bitstream, flac)",
     os.path.join("libchdr-src", "src", "libchdr_chd.c"), "Copyright Aaron Giles"),
    ("miniz (in libchdr)", os.path.join("libchdr-src", "deps", "miniz-3.1.1", "miniz.c"),
     "Copyright 2013-2014 RAD Game Tools"),
    ("dr_flac (in libchdr)", os.path.join("libchdr-src", "include", "dr_libs", "dr_flac.h"),
     "This software is available as a choice of the following licenses"),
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
    ("Zstandard (in libchdr)", os.path.join("host", "licences", "zstd-LICENSE.txt")),
    ("Steam Audio", os.path.join("host", "licences", "steamaudio-LICENSE.txt")),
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


def pe_imports(path):
    """A Windows PE/PE32+ program's imported DLLs (standard and delay-load), read directly."""
    import struct
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) < 0x40 or data[:2] != b"MZ":
        fail("%s is not a Windows PE executable" % path)
    pe_off, = struct.unpack_from("<I", data, 0x3C)
    if pe_off + 24 > len(data) or data[pe_off:pe_off + 4] != b"PE\0\0":
        fail("%s has no PE header" % path)
    _machine, num_sections = struct.unpack_from("<HH", data, pe_off + 4)
    opt_size, = struct.unpack_from("<H", data, pe_off + 20)
    opt_off = pe_off + 24
    magic, = struct.unpack_from("<H", data, opt_off)
    if magic == 0x20B:          # PE32+
        dd_count_off, dd_off = opt_off + 108, opt_off + 112
    elif magic == 0x10B:        # PE32
        dd_count_off, dd_off = opt_off + 92, opt_off + 96
    else:
        fail("%s has an unknown PE optional header magic (0x%x)" % (path, magic))
    num_dd, = struct.unpack_from("<I", data, dd_count_off)
    sec_off = opt_off + opt_size
    sections = []
    for i in range(num_sections):
        off = sec_off + i * 40
        vsize, va, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((va, max(vsize, rsize), rptr))

    def rva_to_off(rva):
        for va, span, rptr in sections:
            if va <= rva < va + span:
                return rptr + (rva - va)
        fail("%s: RVA 0x%x outside PE sections" % (path, rva))

    def read_cstr(rva):
        off = rva_to_off(rva)
        end = data.index(b"\0", off)
        return data[off:end].decode("ascii", errors="replace").lower()

    dlls = set()
    # DataDirectory[1]: Import Table (20-byte IMAGE_IMPORT_DESCRIPTORs)
    if num_dd > 1:
        imp_rva, imp_size = struct.unpack_from("<II", data, dd_off + 8)
        if imp_rva and imp_size:
            pos = rva_to_off(imp_rva)
            while pos + 20 <= len(data):
                orig_thunk, _ts, _fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, pos)
                if orig_thunk == 0 and name_rva == 0 and first_thunk == 0:
                    break
                if name_rva:
                    dlls.add(read_cstr(name_rva))
                pos += 20
    # DataDirectory[13]: Delay Import Descriptor (32-byte IMAGE_DELAYLOAD_DESCRIPTORs)
    if num_dd > 13:
        delay_rva, delay_size = struct.unpack_from("<II", data, dd_off + 13 * 8)
        if delay_rva and delay_size:
            pos = rva_to_off(delay_rva)
            while pos + 32 <= len(data):
                _attrs, name_rva = struct.unpack_from("<II", data, pos)
                if name_rva == 0:
                    break
                dlls.add(read_cstr(name_rva))
                pos += 32
    return sorted(dlls)


def imports(build, exe):
    """The DLLs the executable imports (PE import table, works on Windows and Linux)."""
    return pe_imports(exe)


def check_executable(build, exe, roots):
    dlls = imports(build, exe)
    runtime = [d for d in dlls if d.startswith(("msvcp", "vcruntime", "ucrtbase", "api-ms-win-crt"))]
    if runtime:
        fail("%s needs the Visual C++ runtime installed (%s): it must be linked in"
             % (os.path.basename(exe), ", ".join(runtime)))
    with open(exe, "rb") as handle:
        data = handle.read()
    for folder in roots:
        for form in (folder, folder.replace("\\", "/")):
            if form.encode() in data or form.lower().encode() in data:
                fail("%s names a folder of this machine: %s" % (os.path.basename(exe), form))
    if re.search(rb"[A-Za-z]:\\Users\\[^\\\x00]{1,64}\\", data):
        fail("%s names a user's folder" % os.path.basename(exe))
    if re.search(rb"/(?:home|Users)/[^/\x00]{1,64}/", data):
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


def _fetchcontent_source_dirs(cmake_dir):
    """Read FETCHCONTENT_SOURCE_DIR_<UPPER> overrides from CMakeCache.txt, if present."""
    if not cmake_dir:
        return {}
    cache_path = os.path.join(cmake_dir, "CMakeCache.txt")
    if not os.path.isfile(cache_path):
        return {}
    mapping = {}
    with open(cache_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            m = re.match(r"^FETCHCONTENT_SOURCE_DIR_([A-Za-z0-9_]+):[A-Za-z]+=(.+)$", line.strip())
            if m and m.group(2).strip():
                mapping[m.group(1).lower()] = m.group(2).strip()
    return mapping


def _resolve_dep_path(deps, rel_path, source_dirs):
    """Resolve a path under `_deps/` (falling back to FETCHCONTENT_SOURCE_DIR_*)."""
    direct = os.path.join(deps, rel_path)
    if os.path.exists(direct):
        return direct
    norm = rel_path.replace("\\", "/")
    head, _, tail = norm.partition("/")
    if head.endswith("-src"):
        dep_name = head[:-4].lower()
        base = source_dirs.get(dep_name)
        if base:
            candidate = os.path.join(base, *tail.split("/")) if tail else base
            if os.path.exists(candidate):
                return candidate
    return direct


def notices(title, deps, headers):
    cmake_dir = os.path.dirname(deps) if os.path.basename(deps) == "_deps" else None
    source_dirs = _fetchcontent_source_dirs(cmake_dir)
    heading = "Third-party software in the %s PC port" % title
    lines = [heading, "=" * len(heading), ""]
    for name, folder, files, optional in LICENCES:
        folder_path = _resolve_dep_path(deps, folder, source_dirs)
        path = next((os.path.join(folder_path, f) for f in files if os.path.exists(os.path.join(folder_path, f))),
                    None)
        if not path:
            if optional:
                continue
            fail("no licence for %s in %s" % (name, folder_path))
        with open(path, encoding="utf-8", errors="replace") as f:
            lines += ["-" * 72, name, "-" * 72, f.read().strip(), ""]
    for name, header, start in HEADER_LICENCES:
        lines += ["-" * 72, name, "-" * 72, header_licence(headers, header, start), ""]
    for name, source, start in DEP_HEADER_LICENCES:
        resolved = _resolve_dep_path(deps, source, source_dirs)
        lines += ["-" * 72, name, "-" * 72,
                  header_licence(os.path.dirname(resolved), os.path.basename(resolved), start), ""]
    for name, relative in FILE_LICENCES:
        path = os.path.join(ENGINE, relative)
        if not os.path.exists(path):
            fail("no licence for %s at %s" % (name, path))
        with open(path, encoding="utf-8", errors="replace") as f:
            lines += ["-" * 72, name, "-" * 72, f.read().strip(), ""]
    return "\r\n".join(lines)


def find_linux_cmake(build):
    """Locate a CMake build directory carrying _deps (or CMakeCache.txt) and ps2host/third_party for notices."""
    candidates = (
        os.path.join(build, "linux", "cmake"),
        os.path.join(build, "port", "cmake"),
        os.path.join(build, "win-cross", "cmake"),
    )
    def has_deps(path):
        return os.path.isdir(os.path.join(path, "_deps")) or os.path.isfile(os.path.join(path, "CMakeCache.txt"))
    for path in candidates:
        if has_deps(path) and os.path.isdir(os.path.join(path, "ps2host", "third_party")):
            return path
    for path in candidates:
        if has_deps(path):
            return path
    return os.path.join(build, "port", "cmake")


def find_appimagetool(explicit=None):
    for candidate in (
        explicit,
        os.environ.get("PS2_APPIMAGETOOL"),
        shutil.which("appimagetool"),
        shutil.which("appimagetool-x86_64.AppImage"),
        os.path.expanduser("~/.local/bin/appimagetool"),
    ):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return os.path.abspath(candidate)
    return None


def ensure_appimagetool(explicit=None):
    found = find_appimagetool(explicit)
    if found:
        return found
    if explicit:
        fail("appimagetool not found or not executable at %s" % explicit)
    if not sys.platform.startswith("linux"):
        fail("AppImage packaging requires Linux (or pass --appimagetool)")
    arch = platform.machine().lower()
    if arch in ("amd64", "x86_64"):
        arch = "x86_64"
    elif arch in ("arm64", "aarch64"):
        arch = "aarch64"
    if arch not in APPIMAGETOOL_ASSETS:
        fail("appimagetool not found and no prebuilt release known for %s" % arch)
    url, expected_sha = APPIMAGETOOL_ASSETS[arch]
    dest_dir = os.path.expanduser("~/.local/bin")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, "appimagetool")
    print("package: downloading appimagetool %s (%s)..." % (APPIMAGETOOL_VERSION, arch), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        downloaded = os.path.join(tmp, "appimagetool")
        urllib.request.urlretrieve(url, downloaded)
        actual = hashlib.sha256(open(downloaded, "rb").read()).hexdigest()
        if actual != expected_sha:
            fail("appimagetool checksum mismatch (got %s, expected %s)" % (actual, expected_sha))
        shutil.copyfile(downloaded, dest + ".new")
        os.chmod(dest + ".new", 0o755)
        os.replace(dest + ".new", dest)
    print("package: installed appimagetool to %s" % dest, flush=True)
    return dest


def write_linux_icon(game, root, release, dest_png):
    """Write a clean-room PNG icon for the AppImage to `dest_png`."""
    candidates = []
    if release.get("icon"):
        candidates.append(os.path.join(game, release["icon"]))
    candidates.extend([
        os.path.join(game, "port", "icon.png"),
        os.path.join(root, "assets", "icon.png"),
        os.path.join(game, "port", "icon.ico"),
    ])
    for source in candidates:
        if not os.path.isfile(source):
            continue
        if source.lower().endswith(".png"):
            shutil.copyfile(source, dest_png)
            return source
        if source.lower().endswith(".ico"):
            try:
                from PIL import Image
            except ImportError:
                continue
            with Image.open(source) as img:
                img.convert("RGBA").save(dest_png, format="PNG")
            return source
    fail("no clean-room PNG icon found (expected port/icon.png or assets/icon.png)")


def load_recomplauncher_manifest(game, root, release):
    """Read and validate recomplauncher.json if present (game dir, repo root, or release.recomplauncher)."""
    explicit = release.get("recomplauncher")
    if explicit:
        for base in (game, root):
            candidate = os.path.join(base, explicit)
            if os.path.isfile(candidate):
                text = open(candidate, encoding="utf-8").read().replace("\r\n", "\n")
                try:
                    json.loads(text)
                except ValueError as exc:
                    fail("invalid JSON in %s: %s" % (candidate, exc))
                return text
        fail("release.recomplauncher not found: %s" % explicit)
    for candidate in (os.path.join(game, "recomplauncher.json"), os.path.join(root, "recomplauncher.json")):
        if os.path.isfile(candidate):
            text = open(candidate, encoding="utf-8").read().replace("\r\n", "\n")
            try:
                json.loads(text)
            except ValueError as exc:
                fail("invalid JSON in %s: %s" % (candidate, exc))
            return text
    return None


def stage_appdir(appdir, target, title, exe, exe_sse4, readme, notices_text, icon_png,
                 extras=None, recomplauncher_json=None, app_name=None, runtime_libs=None):
    """Populate a standard AppDir ready for appimagetool."""
    bin_dir = os.path.join(appdir, "usr", "bin")
    doc_dir = os.path.join(appdir, "usr", "share", "doc", target)
    apps_dir = os.path.join(appdir, "usr", "share", "applications")
    icons_dir = os.path.join(appdir, "usr", "share", "icons", "hicolor", "256x256", "apps")
    for folder in (bin_dir, doc_dir, apps_dir, icons_dir):
        os.makedirs(folder, exist_ok=True)

    for src, name in ((exe, target), (exe_sse4, target + "-sse4")):
        dst = os.path.join(bin_dir, name)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755)
    for src, name in (runtime_libs or ()):
        dst = os.path.join(bin_dir, name)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755)

    with open(os.path.join(doc_dir, "README.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(readme)
    with open(os.path.join(doc_dir, "THIRD-PARTY-NOTICES.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(notices_text.replace("\r\n", "\n"))
    for inside, text in (extras or {}).items():
        extra_path = os.path.join(doc_dir, inside)
        os.makedirs(os.path.dirname(extra_path), exist_ok=True)
        with open(extra_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    desktop = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={app_name or title}\n"
        f"Comment={title} native PC port\n"
        f"Exec={target}\n"
        f"Icon={target}\n"
        "Categories=Game;\n"
        "Terminal=false\n"
    )
    for path in (os.path.join(appdir, f"{target}.desktop"), os.path.join(apps_dir, f"{target}.desktop")):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(desktop)

    root_icon = os.path.join(appdir, f"{target}.png")
    shutil.copyfile(icon_png, root_icon)
    shutil.copyfile(icon_png, os.path.join(icons_dir, f"{target}.png"))
    dir_icon = os.path.join(appdir, ".DirIcon")
    if os.path.lexists(dir_icon):
        os.unlink(dir_icon)
    os.symlink(f"{target}.png", dir_icon)

    apprun = os.path.join(appdir, "AppRun")
    with open(apprun, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "#!/bin/sh\n"
            'HERE="$(dirname "$(readlink -f "$0")")"\n'
            f'exec "$HERE/usr/bin/{target}" "$@"\n'
        )
    os.chmod(apprun, 0o755)

    if recomplauncher_json is not None:
        with open(os.path.join(appdir, "recomplauncher.json"), "w", encoding="utf-8", newline="\n") as f:
            f.write(recomplauncher_json)


def build_appimage(out, game, root, release, target, title, exe, exe_sse4, readme, notices_text,
                   extras=None, appimagetool=None, recomplauncher_json=None, runtime_libs=None):
    tool = ensure_appimagetool(appimagetool)
    with tempfile.TemporaryDirectory(prefix=f"{target}-appdir-") as tmp:
        icon_png = os.path.join(tmp, f"{target}.png")
        write_linux_icon(game, root, release, icon_png)
        appdir = os.path.join(tmp, f"{target}.AppDir")
        stage_appdir(appdir, target, title, exe, exe_sse4, readme, notices_text, icon_png,
                     extras=extras, recomplauncher_json=recomplauncher_json,
                     app_name=release.get("app_name"), runtime_libs=runtime_libs)
        env = dict(os.environ)
        env.setdefault("ARCH", "x86_64")
        env.setdefault("APPIMAGE_EXTRACT_AND_RUN", "1")
        cmd = [tool, "--no-appstream", appdir, out]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            detail = (result.stdout + "\n" + result.stderr).strip()
            fail("appimagetool failed (%d):\n%s" % (result.returncode, detail[-2000:]))
    os.chmod(out, 0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", required=True, help="the game's directory (with game.json)")
    parser.add_argument("--platform", default="windows", choices=("windows", "linux"))
    parser.add_argument("--format", default="auto", choices=("auto", "zip", "tar.gz", "appimage", "all"),
                        help="output format (default: zip on windows, tar.gz on linux; linux supports tar.gz, appimage, all)")
    parser.add_argument("--appimagetool", default=None,
                        help="path to appimagetool executable (default: PS2_APPIMAGETOOL, PATH, or auto-downloaded)")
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
    cmake = os.path.join(build, "port", "cmake")
    if args.platform == "linux":
        fmt = "tar.gz" if args.format == "auto" else args.format
        if fmt not in ("tar.gz", "appimage", "all"):
            fail("--format %s is not supported for --platform linux (use tar.gz, appimage, or all)" % fmt)
        cmake = find_linux_cmake(build)
        package_linux(game, target, title, version, release, build, cmake, root,
                      fmt=fmt, appimagetool=args.appimagetool)
        return
    if args.format not in ("auto", "zip", "all"):
        fail("--format %s is not supported for --platform windows (use zip)" % args.format)
    # Windows binaries: native Windows build (build/port/cmake) or Linux cross-build (build/windows).
    native_exe = os.path.join(cmake, target + ".exe")
    cross_exe = os.path.join(build, "windows", target + ".exe")
    if os.path.exists(cross_exe) and (not os.path.exists(native_exe) or os.path.getmtime(cross_exe) >= os.path.getmtime(native_exe)):
        exe = cross_exe
        exe_sse4 = os.path.join(build, "windows", target + "-sse4.exe")
        if (os.path.isdir(os.path.join(build, "win-cross", "cmake", "_deps"))
                or os.path.isfile(os.path.join(build, "win-cross", "cmake", "CMakeCache.txt"))):
            cmake = os.path.join(build, "win-cross", "cmake")
        hint_cmd = "python engine/tools/win_cross.py --game %s build --sse4" % args.game
    else:
        exe = native_exe
        # The build for processors without AVX2 (port.py build --sse4), which the
        # main one starts on one (engine/host/src/cpu_check.cpp).
        exe_sse4 = os.path.join(cmake, target + "-sse4.exe")
        hint_cmd = "python engine/tools/port.py --game %s build --sse4" % args.game
    if not os.path.exists(exe):
        fail("no build at %s (or %s): build first" % (native_exe, cross_exe))
    if not os.path.exists(exe_sse4):
        fail("no build at %s: build it (%s)" % (exe_sse4, hint_cmd))
    if os.path.getmtime(exe_sse4) < os.path.getmtime(exe) - 3600:
        fail("%s is older than %s.exe: build it again (%s)" % (exe_sse4, target, hint_cmd))
    if os.path.exists(os.path.join(build, "port", "icon.ico")):
        fail("build/port/icon.ico is the disc-made logo (the publisher's artwork): delete it, build again")
    roots = {os.path.expanduser("~"), root}
    dlls = []
    for path in (exe, exe_sse4):
        dlls = check_executable(build, path, roots)
    text = notices(title, os.path.join(cmake, "_deps"), os.path.join(cmake, "ps2host", "third_party"))
    with open(os.path.join(game, "port", "release", "README.txt"), encoding="utf-8") as f:
        readme = f.read().replace("{version}", version)
    manifest = load_recomplauncher_manifest(game, root, release)
    name = "%s-%s" % (release.get("name") or re.sub(r"[^A-Za-z0-9]", "", title) + "-PC", version)
    out_dir = os.path.join(build, "release")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "%s-windows-x64.zip" % name)
    phonon_dll = os.path.join(os.path.dirname(exe), "phonon.dll")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(exe, "%s/%s.exe" % (name, target))
        z.write(exe_sse4, "%s/%s-sse4.exe" % (name, target))
        if os.path.isfile(phonon_dll):
            z.write(phonon_dll, "%s/phonon.dll" % name)
        z.writestr("%s/README.txt" % name, readme.replace("\n", "\r\n"))
        z.writestr("%s/THIRD-PARTY-NOTICES.txt" % name, text)
        if manifest is not None:
            z.writestr("%s/recomplauncher.json" % name, manifest.encode("utf-8"))
        for inside, source in (release.get("extras") or {}).items():
            with open(os.path.join(game, source), encoding="utf-8") as f:
                z.writestr("%s/%s" % (name, inside), f.read().replace("\n", "\r\n"))
    print("package: %s (%.1f MB; imports %s)" % (out, os.path.getsize(out) / 1e6, ", ".join(dlls)))


def package_linux(game, target, title, version, release, build, cmake, root, fmt="tar.gz", appimagetool=None):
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
    text = notices(title, os.path.join(cmake, "_deps"), os.path.join(cmake, "ps2host", "third_party"))
    with open(os.path.join(game, "port", "release", "README.txt"), encoding="utf-8") as f:
        readme = f.read().replace("{version}", version)
    extras_text = {}
    for inside, source in (release.get("extras") or {}).items():
        with open(os.path.join(game, source), encoding="utf-8") as f:
            extras_text[inside] = f.read()
    manifest = load_recomplauncher_manifest(game, root, release)
    name = "%s-%s" % (release.get("name") or re.sub(r"[^A-Za-z0-9]", "", title) + "-PC", version)
    out_dir = os.path.join(build, "release")
    os.makedirs(out_dir, exist_ok=True)
    outputs = []

    runtime_libs = []
    phonon_so = os.path.join(os.path.dirname(exe), "libphonon.so")
    if os.path.isfile(phonon_so):
        runtime_libs.append((phonon_so, "libphonon.so"))

    if fmt in ("tar.gz", "all"):
        out = os.path.join(out_dir, "%s-linux-x64.tar.gz" % name)
        now = time.time()

        def add_bytes(tar, path, data, mode=0o644):
            info = tarfile.TarInfo(path)
            info.size = len(data)
            info.mode = mode
            info.mtime = now
            tar.addfile(info, io.BytesIO(data))

        with tarfile.open(out, "w:gz", compresslevel=9) as tar:
            for path, inside in ((exe, target), (exe_sse4, target + "-sse4"), *runtime_libs):
                with open(path, "rb") as f:
                    add_bytes(tar, "%s/%s" % (name, inside), f.read(), 0o755)
            add_bytes(tar, "%s/README.txt" % name, readme.encode("utf-8"))
            add_bytes(tar, "%s/THIRD-PARTY-NOTICES.txt" % name, text.replace("\r\n", "\n").encode("utf-8"))
            if manifest is not None:
                add_bytes(tar, "%s/recomplauncher.json" % name, manifest.encode("utf-8"))
            for inside, content in extras_text.items():
                add_bytes(tar, "%s/%s" % (name, inside), content.encode("utf-8"))
        print("package: %s (%.1f MB; needs %s)" % (out, os.path.getsize(out) / 1e6, ", ".join(needed)))
        outputs.append(out)

    if fmt in ("appimage", "all"):
        out = os.path.join(out_dir, "%s-linux-x64.AppImage" % name)
        build_appimage(out, game, root, release, target, title, exe, exe_sse4, readme, text,
                       extras=extras_text, appimagetool=appimagetool, recomplauncher_json=manifest,
                       runtime_libs=runtime_libs)
        print("package: %s (%.1f MB; needs %s)" % (out, os.path.getsize(out) / 1e6, ", ".join(needed)))
        outputs.append(out)

    return outputs


if __name__ == "__main__":
    main()
