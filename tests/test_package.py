"""Tests for engine/tools/package.py's PE import parser and path-leak checks."""

import os
import struct
import sys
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


if __name__ == "__main__":
    unittest.main()
