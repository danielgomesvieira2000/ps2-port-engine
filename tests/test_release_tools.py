"""Tests for release build speedups: deps_cache, linux.py, win_cross.py, and package.py."""

import hashlib
import io
import os
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import deps_cache  # noqa: E402
import linux as linux_tool  # noqa: E402
import package as pkg  # noqa: E402
import win_cross  # noqa: E402


class TestDepsCache(unittest.TestCase):
    def test_discover_specs_reads_all_default_deps(self):
        specs = deps_cache.discover_specs()
        for name in deps_cache.DEFAULT_DEPS:
            self.assertIn(name, specs, f"missing FetchContent spec for {name}")
            url, sha = specs[name]
            self.assertTrue(url.startswith("https://"))
            self.assertEqual(len(sha), 64)

    def test_ensure_dep_extracts_and_caches_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Build a tiny tar.gz archive with a single top-level directory
            tar_path = os.path.join(tmp, "sample.tar.gz")
            with tarfile.open(tar_path, "w:gz") as tar:
                payload = b"Sample License\n"
                info = tarfile.TarInfo("sample-1.0/LICENSE.txt")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            with open(tar_path, "rb") as handle:
                sha = hashlib.sha256(handle.read()).hexdigest()

            cache_dir = os.path.join(tmp, "cache")
            url = "file://" + tar_path
            extracted = deps_cache.ensure_dep("sample", url, sha, cache_dir)
            self.assertTrue(os.path.isfile(os.path.join(extracted, "LICENSE.txt")))
            self.assertEqual(os.path.basename(extracted), f"sample-{sha[:12]}")

            # Second call should be a cache hit without touching urlretrieve
            with mock.patch("urllib.request.urlretrieve", side_effect=AssertionError("should not redownload")):
                again = deps_cache.ensure_dep("sample", url, sha, cache_dir)
            self.assertEqual(again, extracted)

    def test_cmake_args_with_and_without_root_override(self):
        dirs = {"sdl3": "/tmp/cache/sdl3-123456789abc", "volk": "/tmp/cache/volk-abcdef012345"}
        self.assertEqual(
            deps_cache.cmake_args(dirs, root_override="/deps"),
            [
                "-DFETCHCONTENT_SOURCE_DIR_SDL3=/deps/sdl3-123456789abc",
                "-DFETCHCONTENT_SOURCE_DIR_VOLK=/deps/volk-abcdef012345",
            ],
        )

    def test_default_cache_dir_can_be_disabled(self):
        with mock.patch.dict(os.environ, {"PS2_DEPS_CACHE": "off"}):
            self.assertIsNone(deps_cache.default_cache_dir())


class TestPackageFetchContentNotices(unittest.TestCase):
    def test_notices_resolves_fetchcontent_source_dirs_from_cmake_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmake_dir = os.path.join(tmp, "cmake")
            deps_root = os.path.join(tmp, "shared-deps")
            headers = os.path.join(cmake_dir, "ps2host", "third_party")
            os.makedirs(headers)

            shared_files = {
                "sdl3-aaa/LICENSE.txt": "SDL3 License\n",
                "volk-bbb/LICENSE.md": "volk License\n",
                "vulkan_headers-ccc/LICENSE.md": "Vulkan Headers License\n",
                "libchdr-ddd/LICENSE.txt": "libchdr License\n",
                "libchdr-ddd/deps/lzma-25.01/LICENSE": "LZMA License\n",
                "libchdr-ddd/src/libchdr_chd.c": "/* Copyright Aaron Giles\n * BSD */\n",
                "libchdr-ddd/deps/miniz-3.1.1/miniz.c": "/* Copyright 2013-2014 RAD Game Tools\n * MIT */\n",
                "libchdr-ddd/include/dr_libs/dr_flac.h": "/* This software is available as a choice of the following licenses\n * MIT */\n",
            }
            for rel, content in shared_files.items():
                path = os.path.join(deps_root, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(content)

            for name, content in {
                "xxhash.h": "/* xxHash - Extremely Fast Hash algorithm\n * BSD */\n",
                "bcdec.h": "/* This software is available under 2 licenses\n * MIT */\n",
                "stb_image.h": "/* This software is available under 2 licenses\n * MIT */\n",
                "minimp3.h": "/* To the extent possible under law\n * CC0 */\n",
            }.items():
                with open(os.path.join(headers, name), "w", encoding="utf-8") as handle:
                    handle.write(content)

            with open(os.path.join(cmake_dir, "CMakeCache.txt"), "w", encoding="utf-8") as handle:
                handle.write(
                    f"FETCHCONTENT_SOURCE_DIR_SDL3:PATH={os.path.join(deps_root, 'sdl3-aaa')}\n"
                    f"FETCHCONTENT_SOURCE_DIR_VOLK:PATH={os.path.join(deps_root, 'volk-bbb')}\n"
                    f"FETCHCONTENT_SOURCE_DIR_VULKAN_HEADERS:PATH={os.path.join(deps_root, 'vulkan_headers-ccc')}\n"
                    f"FETCHCONTENT_SOURCE_DIR_LIBCHDR:PATH={os.path.join(deps_root, 'libchdr-ddd')}\n"
                )

            text = pkg.notices("Test Game", os.path.join(cmake_dir, "_deps"), headers)
            self.assertIn("SDL3 License", text)
            self.assertIn("volk License", text)
            self.assertIn("Vulkan Headers License", text)
            self.assertIn("libchdr License", text)
            self.assertIn("Copyright Aaron Giles", text)


class TestWinCrossAndLinuxHelpers(unittest.TestCase):
    def test_win_cross_toolchain_includes_prefix_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            tc = os.path.join(tmp, "toolchain.cmake")
            tools = {
                "clang-cl": "/usr/bin/clang-cl",
                "lld-link": "/usr/bin/lld-link",
                "llvm-lib": "/usr/bin/llvm-lib",
                "llvm-rc": "/usr/bin/llvm-rc",
            }
            win_cross.write_toolchain(tc, "/home/alice/.cache/ps2port/xwin", tools,
                                      deps_cache_dir="/home/alice/.cache/ps2port/deps")
            with open(tc, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("/clang:-ffile-prefix-map=", text)
            self.assertIn("_ps2_deps_cache", text)
            self.assertIn("winsysroot/", text)
            self.assertIn("_deps/", text)

    def test_linux_export_licences_includes_cached_deps(self):
        script = linux_tool._export_licences_script(
            "/build/ac2", "/src/games/ac2/build/linux/cmake",
            dep_dirs={"sdl3": "/home/alice/.cache/ps2port/deps/sdl3-123456789abc"},
        )
        self.assertIn("/deps/sdl3-123456789abc", script)
        self.assertIn("/src/games/ac2/build/linux/cmake/_deps/sdl3-src", script)

    def test_dockerfile_contains_prebuilt_glslang_and_ccache(self):
        with open(os.path.join(ROOT, "tools", "linux", "Dockerfile"), encoding="utf-8") as handle:
            dockerfile = handle.read()
        self.assertIn("ccache", dockerfile)
        self.assertIn("/opt/glslang", dockerfile)
        self.assertIn("2c34071f56ecf39d16233294d3739cf43f981fd39080f2fd9dccb782101191ce", dockerfile)


if __name__ == "__main__":
    unittest.main()
