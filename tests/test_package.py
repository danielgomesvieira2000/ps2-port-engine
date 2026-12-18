"""Tests for engine/tools/package.py's PE/ELF checks and Linux tarball/AppImage packaging."""

import os
import stat
import struct
import sys
import tarfile
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import package as pkg  # noqa: E402


def make_pe64(dll_names, extra_bytes=b""):
    """Minimal synthetic PE32+ image with an Import Table listing `dll_names`."""
    pe_off = 0x80
    opt_size = 240
    sec_off = pe_off + 24 + opt_size
    raw_ptr = 0x400
    va = 0x2000

    # Lay out IMAGE_IMPORT_DESCRIPTORs followed by NUL-terminated DLL names in .rdata.
    desc_bytes = (len(dll_names) + 1) * 20
    name_rvas = []
    names_blob = bytearray()
    for name in dll_names:
        name_rvas.append(va + desc_bytes + len(names_blob))
        names_blob.extend(name.encode("ascii") + b"\0")
    rdata = bytearray()
    for rva in name_rvas:
        rdata.extend(struct.pack("<IIIII", 0, 0, 0, rva, va))
    rdata.extend(b"\0" * 20)
    rdata.extend(names_blob)
    rdata.extend(extra_bytes)

    image = bytearray(raw_ptr + len(rdata))
    image[0:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, pe_off)
    image[pe_off:pe_off + 4] = b"PE\0\0"
    struct.pack_into("<HH", image, pe_off + 4, 0x8664, 1)       # AMD64, 1 section
    struct.pack_into("<H", image, pe_off + 20, opt_size)
    opt = pe_off + 24
    struct.pack_into("<H", image, opt, 0x20B)                    # PE32+
    struct.pack_into("<I", image, opt + 108, 16)                 # NumberOfRvaAndSizes
    struct.pack_into("<II", image, opt + 112 + 8, va, desc_bytes)  # Import Table
    image[sec_off:sec_off + 8] = b".rdata\0\0"
    struct.pack_into("<IIII", image, sec_off + 8, len(rdata), va, len(rdata), raw_ptr)
    image[raw_ptr:raw_ptr + len(rdata)] = rdata
    return bytes(image)


def make_elf64(needed_libs, extra_bytes=b""):
    """Minimal synthetic ELF64 little-endian binary with PT_LOAD + PT_DYNAMIC."""
    ehdr_size = 64
    phdr_size = 56
    phnum = 2
    strtab_off = 0x200
    strtab_va = 0x400200

    strtab = bytearray(b"\0")
    offsets = []
    for lib in needed_libs:
        offsets.append(len(strtab))
        strtab.extend(lib.encode("ascii") + b"\0")

    dyn_off = strtab_off + ((len(strtab) + 15) & ~15)
    dyn_entries = [(5, strtab_va)] + [(1, off) for off in offsets] + [(0, 0)]
    dyn_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)

    total_size = dyn_off + len(dyn_bytes) + len(extra_bytes)
    image = bytearray(total_size)
    image[0:4] = b"\x7fELF"
    image[4] = 2  # ELFCLASS64
    image[5] = 1  # ELFDATA2LSB
    image[6] = 1  # EV_CURRENT
    struct.pack_into("<Q", image, 0x20, ehdr_size)               # e_phoff
    struct.pack_into("<HH", image, 0x36, phdr_size, phnum)       # e_phentsize, e_phnum

    # PT_LOAD covering the whole file at vaddr 0x400000
    struct.pack_into("<IIQQQQ", image, ehdr_size, 1, 5, 0, 0x400000, 0x400000, total_size)
    # PT_DYNAMIC pointing at dyn_off
    struct.pack_into("<IIQQQQ", image, ehdr_size + phdr_size, 2, 6, dyn_off, 0x400000 + dyn_off,
                     0x400000 + dyn_off, len(dyn_bytes))

    image[strtab_off:strtab_off + len(strtab)] = strtab
    image[dyn_off:dyn_off + len(dyn_bytes)] = dyn_bytes
    image[dyn_off + len(dyn_bytes):] = extra_bytes
    return bytes(image)


def _write_fake_licences(cmake_dir):
    files = {
        "_deps/sdl3-src/LICENSE.txt": "SDL3 License\n",
        "_deps/volk-src/LICENSE.md": "volk License\n",
        "_deps/vulkan_headers-src/LICENSE.md": "Vulkan Headers License\n",
        "_deps/libchdr-src/LICENSE.txt": "libchdr License\n",
        "_deps/libchdr-src/deps/lzma-25.01/LICENSE": "LZMA License\n",
        "_deps/libchdr-src/src/libchdr_chd.c": "/* Copyright Aaron Giles\n * BSD */\n",
        "_deps/libchdr-src/deps/miniz-3.1.1/miniz.c": "/* Copyright 2013-2014 RAD Game Tools\n * MIT */\n",
        "_deps/libchdr-src/include/dr_libs/dr_flac.h": "/* This software is available as a choice of the following licenses\n * MIT */\n",
        "ps2host/third_party/xxhash.h": "/* xxHash - Extremely Fast Hash algorithm\n * BSD */\n",
        "ps2host/third_party/bcdec.h": "/* This software is available under 2 licenses\n * MIT */\n",
        "ps2host/third_party/stb_image.h": "/* This software is available under 2 licenses\n * MIT */\n",
        "ps2host/third_party/minimp3.h": "/* To the extent possible under law\n * CC0 */\n",
    }
    for rel, content in files.items():
        path = os.path.join(cmake_dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)


class TestPackagePe(unittest.TestCase):
    def test_pe_imports_reads_dll_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "game.exe")
            with open(exe, "wb") as handle:
                handle.write(make_pe64(["KERNEL32.dll", "USER32.dll", "WS2_32.dll"]))
            self.assertEqual(pkg.pe_imports(exe), ["kernel32.dll", "user32.dll", "ws2_32.dll"])

    def test_check_executable_rejects_vc_runtime_and_host_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_crt = os.path.join(tmp, "crt.exe")
            with open(bad_crt, "wb") as handle:
                handle.write(make_pe64(["KERNEL32.dll", "VCRUNTIME140.dll"]))
            with self.assertRaises(SystemExit) as caught:
                pkg.check_executable(tmp, bad_crt, set())
            self.assertIn("Visual C++ runtime", str(caught.exception))

            bad_path = os.path.join(tmp, "leak.exe")
            with open(bad_path, "wb") as handle:
                handle.write(make_pe64(["KERNEL32.dll"], b"/home/alice/secret/file.cpp\0"))
            with self.assertRaises(SystemExit) as caught:
                pkg.check_executable(tmp, bad_path, set())
            self.assertIn("user's folder", str(caught.exception))

            clean = os.path.join(tmp, "clean.exe")
            with open(clean, "wb") as handle:
                handle.write(make_pe64(["KERNEL32.dll", "WINMM.dll"]))
            self.assertEqual(pkg.check_executable(tmp, clean, {"/opt/repo"}), ["kernel32.dll", "winmm.dll"])


class TestPackageLinux(unittest.TestCase):
    def test_elf_needed_and_check_linux(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = os.path.join(tmp, "ac2")
            with open(clean, "wb") as handle:
                handle.write(make_elf64(["libc.so.6", "libm.so.6", "libdl.so.2"]))
            self.assertEqual(pkg.check_linux(clean, {"/opt/repo"}), ["libc.so.6", "libm.so.6", "libdl.so.2"])

            bad_cxx = os.path.join(tmp, "ac2-cxx")
            with open(bad_cxx, "wb") as handle:
                handle.write(make_elf64(["libc.so.6", "libstdc++.so.6"]))
            with self.assertRaises(SystemExit) as caught:
                pkg.check_linux(bad_cxx, set())
            self.assertIn("C++ runtime", str(caught.exception))

            bad_container = os.path.join(tmp, "ac2-src")
            with open(bad_container, "wb") as handle:
                handle.write(make_elf64(["libc.so.6"], b"/src/games/ac2/port/main.cpp\0"))
            with self.assertRaises(SystemExit) as caught:
                pkg.check_linux(bad_container, set())
            self.assertIn("container", str(caught.exception))

    def test_find_linux_cmake_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sub in ("win-cross", "port", "linux"):
                os.makedirs(os.path.join(tmp, sub, "cmake", "_deps"))
                os.makedirs(os.path.join(tmp, sub, "cmake", "ps2host", "third_party"))
            self.assertEqual(pkg.find_linux_cmake(tmp), os.path.join(tmp, "linux", "cmake"))

    def test_stage_appdir_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "ac2")
            exe_sse4 = os.path.join(tmp, "ac2-sse4")
            icon = os.path.join(tmp, "icon.png")
            for p, data in ((exe, b"elf-avx2"), (exe_sse4, b"elf-sse4"), (icon, b"\x89PNG\r\n\x1a\n")):
                with open(p, "wb") as handle:
                    handle.write(data)
            appdir = os.path.join(tmp, "ac2.AppDir")
            pkg.stage_appdir(
                appdir, "ac2", "Armored Core 2", exe, exe_sse4,
                "Hello README\n", "Notice line\r\n", icon,
                extras={"texture pack/README.txt": "Drop packs here\n"},
            )
            apprun = os.path.join(appdir, "AppRun")
            self.assertTrue(os.path.isfile(apprun))
            self.assertTrue(os.stat(apprun).st_mode & stat.S_IXUSR)
            self.assertIn('exec "$HERE/usr/bin/ac2" "$@"', open(apprun, encoding="utf-8").read())

            for binary in ("ac2", "ac2-sse4"):
                p = os.path.join(appdir, "usr", "bin", binary)
                self.assertTrue(os.path.isfile(p))
                self.assertTrue(os.stat(p).st_mode & stat.S_IXUSR)

            desktop = open(os.path.join(appdir, "ac2.desktop"), encoding="utf-8").read()
            self.assertIn("Name=Armored Core 2\n", desktop)
            self.assertIn("Exec=ac2\n", desktop)
            self.assertIn("Icon=ac2\n", desktop)
            self.assertTrue(os.path.isfile(os.path.join(appdir, "usr", "share", "applications", "ac2.desktop")))
            self.assertTrue(os.path.isfile(os.path.join(appdir, "ac2.png")))
            self.assertTrue(os.path.islink(os.path.join(appdir, ".DirIcon")))
            self.assertEqual(os.readlink(os.path.join(appdir, ".DirIcon")), "ac2.png")
            self.assertTrue(os.path.isfile(os.path.join(appdir, "usr", "share", "icons", "hicolor", "256x256", "apps", "ac2.png")))
            self.assertEqual(open(os.path.join(appdir, "usr", "share", "doc", "ac2", "README.txt"), encoding="utf-8").read(),
                             "Hello README\n")
            self.assertNotIn("\r", open(os.path.join(appdir, "usr", "share", "doc", "ac2", "THIRD-PARTY-NOTICES.txt"),
                                        encoding="utf-8").read())
            self.assertTrue(os.path.isfile(os.path.join(appdir, "usr", "share", "doc", "ac2", "texture pack", "README.txt")))

    def test_stage_appdir_app_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "ac2")
            icon = os.path.join(tmp, "icon.png")
            for p in (exe, icon):
                with open(p, "wb") as handle:
                    handle.write(b"x")
            appdir = os.path.join(tmp, "ac2.AppDir")
            pkg.stage_appdir(appdir, "ac2", "Armored Core 2", exe, exe, "", "", icon, app_name="Phobos")
            desktop = open(os.path.join(appdir, "ac2.desktop"), encoding="utf-8").read()
            self.assertIn("Name=Phobos\n", desktop)
            self.assertIn("Comment=Armored Core 2 native PC port\n", desktop)

    @unittest.skipIf(sys.platform == "win32", "POSIX executable stub test")
    def test_package_linux_tarball_and_appimage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "repo")
            game = os.path.join(root, "games", "ac2")
            build = os.path.join(game, "build")
            os.makedirs(os.path.join(game, "port", "release"))
            os.makedirs(os.path.join(build, "linux"))
            os.makedirs(os.path.join(root, "assets"))

            with open(os.path.join(game, "port", "release", "README.txt"), "w", encoding="utf-8") as handle:
                handle.write("AC2 version {version}\n")
            with open(os.path.join(root, "assets", "icon.png"), "wb") as handle:
                handle.write(b"\x89PNG\r\n\x1a\n")

            elf = make_elf64(["libc.so.6", "libm.so.6"])
            for name in ("ac2", "ac2-sse4"):
                with open(os.path.join(build, "linux", name), "wb") as handle:
                    handle.write(elf)

            cmake_dir = os.path.join(build, "linux", "cmake")
            _write_fake_licences(cmake_dir)

            fake_tool = os.path.join(tmp, "fake-appimagetool")
            with open(fake_tool, "w", encoding="utf-8") as handle:
                handle.write(
                    "#!/bin/sh\n"
                    "set -e\n"
                    '[ "$1" = "--no-appstream" ]\n'
                    '[ "$ARCH" = "x86_64" ]\n'
                    '[ "$APPIMAGE_EXTRACT_AND_RUN" = "1" ]\n'
                    '[ -x "$2/AppRun" ]\n'
                    '[ -x "$2/usr/bin/ac2" ]\n'
                    '[ -x "$2/usr/bin/ac2-sse4" ]\n'
                    '[ -f "$2/ac2.desktop" ]\n'
                    '[ -f "$2/ac2.png" ]\n'
                    'printf "FAKEAPPIMAGE" > "$3"\n'
                )
            os.chmod(fake_tool, 0o755)

            outputs = pkg.package_linux(
                game, "ac2", "Armored Core 2", "0.2.0-alpha",
                {"name": "AC2-PC"}, build, cmake_dir, root,
                fmt="all", appimagetool=fake_tool,
            )
            self.assertEqual(len(outputs), 2)
            tarball, appimage = outputs
            self.assertTrue(tarball.endswith("AC2-PC-0.2.0-alpha-linux-x64.tar.gz"))
            self.assertTrue(appimage.endswith("AC2-PC-0.2.0-alpha-linux-x64.AppImage"))
            self.assertTrue(os.stat(appimage).st_mode & stat.S_IXUSR)
            self.assertEqual(open(appimage, "rb").read(), b"FAKEAPPIMAGE")
            with tarfile.open(tarball, "r:gz") as tar:
                names = set(tar.getnames())
            self.assertEqual(names, {
                "AC2-PC-0.2.0-alpha/ac2",
                "AC2-PC-0.2.0-alpha/ac2-sse4",
                "AC2-PC-0.2.0-alpha/README.txt",
                "AC2-PC-0.2.0-alpha/THIRD-PARTY-NOTICES.txt",
            })

    @unittest.skipIf(sys.platform == "win32", "POSIX executable stub test")
    def test_package_bundles_recomplauncher_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "repo")
            game = os.path.join(root, "games", "ac2")
            build = os.path.join(game, "build")
            os.makedirs(os.path.join(game, "port", "release"))
            os.makedirs(os.path.join(build, "linux"))
            os.makedirs(os.path.join(root, "assets"))

            with open(os.path.join(game, "port", "release", "README.txt"), "w", encoding="utf-8") as handle:
                handle.write("AC2 version {version}\n")
            with open(os.path.join(root, "assets", "icon.png"), "wb") as handle:
                handle.write(b"\x89PNG\r\n\x1a\n")
            with open(os.path.join(root, "recomplauncher.json"), "w", encoding="utf-8") as handle:
                handle.write('{"format": 1, "repo": "Zexyen/Phobos"}\n')

            elf = make_elf64(["libc.so.6", "libm.so.6"])
            for name in ("ac2", "ac2-sse4"):
                with open(os.path.join(build, "linux", name), "wb") as handle:
                    handle.write(elf)

            cmake_dir = os.path.join(build, "linux", "cmake")
            _write_fake_licences(cmake_dir)

            fake_tool = os.path.join(tmp, "fake-appimagetool")
            with open(fake_tool, "w", encoding="utf-8") as handle:
                handle.write(
                    "#!/bin/sh\n"
                    "set -e\n"
                    '[ -f "$2/recomplauncher.json" ]\n'
                    'printf "FAKEAPPIMAGE" > "$3"\n'
                )
            os.chmod(fake_tool, 0o755)

            outputs = pkg.package_linux(
                game, "ac2", "Armored Core 2", "0.2.0",
                {"name": "AC2-PC"}, build, cmake_dir, root,
                fmt="all", appimagetool=fake_tool,
            )
            tarball, _appimage = outputs
            with tarfile.open(tarball, "r:gz") as tar:
                names = set(tar.getnames())
                self.assertIn("AC2-PC-0.2.0/recomplauncher.json", names)
                content = tar.extractfile("AC2-PC-0.2.0/recomplauncher.json").read().decode("utf-8")
                self.assertIn('"Zexyen/Phobos"', content)

    def test_load_recomplauncher_manifest_rejects_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "repo")
            game = os.path.join(root, "games", "ac2")
            os.makedirs(game)
            with open(os.path.join(root, "recomplauncher.json"), "w", encoding="utf-8") as handle:
                handle.write("{bad json")
            with self.assertRaises(SystemExit) as caught:
                pkg.load_recomplauncher_manifest(game, root, {})
            self.assertIn("invalid JSON", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
