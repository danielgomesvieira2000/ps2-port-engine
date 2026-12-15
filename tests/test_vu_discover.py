"""Tests for static ELF VU microcode discovery (vudiscover.py) and vurecomp.py."""

import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import vudiscover  # noqa: E402
import vurecomp  # noqa: E402
from ps2decomp.vu import FLAG_E, FLAG_M, LOWER_NOP, UPPER_NOP_BASE  # noqa: E402


def _make_elf(sections: list[tuple[str, int, int, bytes]]) -> bytes:
    """Build a minimal valid 32-bit little-endian MIPS ELF with given (name, flags, addr, data) sections."""
    shstrtab = bytearray(b"\x00")
    name_offsets = {}
    for name, _, _, _ in sections + [(".shstrtab", 0, 0, b"")]:
        name_offsets[name] = len(shstrtab)
        shstrtab.extend(name.encode("ascii") + b"\x00")

    all_secs = list(sections) + [(".shstrtab", 0, 0, bytes(shstrtab))]
    ehdr_size = 52
    shdr_size = 40
    # Layout: ehdr, section payloads, shdrs
    payload = bytearray()
    offsets = []
    for _, _, _, data in all_secs:
        while len(payload) % 16:
            payload.append(0)
        offsets.append(ehdr_size + len(payload))
        payload.extend(data)
    while len(payload) % 16:
        payload.append(0)
    shoff = ehdr_size + len(payload)

    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        b"\x7fELF\x01\x01\x01" + b"\x00" * 9,
        2,              # ET_EXEC
        8,              # EM_MIPS
        1,              # EV_CURRENT
        0x00100000,     # e_entry
        0,              # e_phoff
        shoff,          # e_shoff
        0,              # e_flags
        ehdr_size,
        0, 0,           # phentsize, phnum
        shdr_size,
        len(all_secs) + 1,
        len(all_secs),  # e_shstrndx
    )

    shdrs = bytearray(b"\x00" * shdr_size)  # SHT_NULL
    for (name, flags, addr, data), off in zip(all_secs, offsets):
        sh_type = 3 if name == ".shstrtab" else 1  # SHT_STRTAB / SHT_PROGBITS
        shdrs.extend(struct.pack(
            "<IIIIIIIIII",
            name_offsets[name], sh_type, flags, addr, off, len(data), 0, 0, 16, 0,
        ))
    return ehdr + bytes(payload) + bytes(shdrs)


class TestVuDiscover(unittest.TestCase):
    def test_discovers_vif_mpg_and_mscal_entry(self):
        # Program: lq vf1, 0(vi0); add vf2, vf1, vf1; sq vf2, 1(vi0) [E]; nop
        # Followed by second subprogram at pair 4: iaddiu vi1, vi0, 2; xgkick vi1 [E]; nop
        prog_words = [
            0x01E10000, UPPER_NOP_BASE,
            LOWER_NOP, 0x01E108A8,
            0x03E01001, UPPER_NOP_BASE | FLAG_E,
            LOWER_NOP, UPPER_NOP_BASE,
            0x10010002, UPPER_NOP_BASE,
            0x80000EFC, UPPER_NOP_BASE | FLAG_E,   # xgkick vi1 [E] -> VU1-only
            LOWER_NOP, UPPER_NOP_BASE,
        ]
        # VIF packet: MPG 7 pairs at addr 0, payload, MSCAL 0
        vif_words = [0x4A070000] + prog_words + [0x14000000]
        rodata = struct.pack("<%dI" % len(vif_words), *vif_words)
        elf_bytes = _make_elf([(".text", 0x6, 0x00100000, b"\x00" * 16), (".rodata", 0x2, 0x00200000, rodata)])

        with tempfile.TemporaryDirectory() as tmp:
            elf_path = os.path.join(tmp, "TEST.ELF")
            with open(elf_path, "wb") as f:
                f.write(elf_bytes)
            lines = vudiscover.discover_elf(elf_path)

        # Must classify as VU1 only (has xgkick) and discover both entry 0 and post-E entry 0x20.
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line.startswith("vu1 ") for line in lines))
        entries = {int(line.split()[1], 16) for line in lines}
        self.assertEqual(entries, {0x0, 0x20})

    def test_stitches_multi_chunk_mpg_over_256_pairs(self):
        # 260 pairs split across MPG(256 at 0) + NOP + MPG(4 at 256)
        chunk1 = [(LOWER_NOP, UPPER_NOP_BASE)] * 256
        chunk2 = [
            (0x01E10000, UPPER_NOP_BASE),
            (0x03E01001, UPPER_NOP_BASE | FLAG_E),
            (LOWER_NOP, UPPER_NOP_BASE),
            (LOWER_NOP, UPPER_NOP_BASE),
        ]
        words = [0x4A000000]  # MPG num=0 -> 256 pairs at 0
        for lo, hi in chunk1:
            words.extend((lo, hi))
        words.append(0x00000000)  # VIF NOP between chunks
        words.append(0x4A040100)  # MPG 4 pairs at quad/pair 0x100 (byte 0x800)
        for lo, hi in chunk2:
            words.extend((lo, hi))
        rodata = struct.pack("<%dI" % len(words), *words)
        elf_bytes = _make_elf([(".rodata", 0x2, 0x00200000, rodata)])

        with tempfile.TemporaryDirectory() as tmp:
            elf_path = os.path.join(tmp, "BIG.ELF")
            with open(elf_path, "wb") as f:
                f.write(elf_bytes)
            lines = vudiscover.discover_elf(elf_path)

        self.assertTrue(any(line.startswith("vu1 0 ") for line in lines))
        # Entry 0 should reach past 0x800 into the second chunk up to the E-bit delay slot.
        vu1_0 = next(line for line in lines if line.startswith("vu1 0 "))
        parsed = vurecomp.read_manifest([])
        self.assertEqual(parsed, [])
        with tempfile.TemporaryDirectory() as tmp:
            mpath = os.path.join(tmp, "m.txt")
            with open(mpath, "w", encoding="utf-8") as f:
                f.write(vu1_0 + "\n")
            progs = vurecomp.read_manifest(mpath)
        self.assertEqual(len(progs), 1)
        self.assertIn(0x808, progs[0][2])

    def test_classifies_m_bit_program_as_vu0_and_rejects_zeros(self):
        # VU0 microprogram with M-bit interlock
        vu0_words = [
            0x01E10000, UPPER_NOP_BASE | FLAG_M,
            LOWER_NOP, 0x01E108A8 | FLAG_E,
            LOWER_NOP, UPPER_NOP_BASE,
        ]
        # Bogus MPG header pointing at zeroed data (must be rejected)
        junk = [0x4A080000] + [0] * 16
        vif = [0x4A030000] + vu0_words + junk
        elf_bytes = _make_elf([(".data", 0x3, 0x00300000, struct.pack("<%dI" % len(vif), *vif))])

        with tempfile.TemporaryDirectory() as tmp:
            elf_path = os.path.join(tmp, "VU0.ELF")
            with open(elf_path, "wb") as f:
                f.write(elf_bytes)
            lines = vudiscover.discover_elf(elf_path)

        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("vu0 0 "))

    def test_vurecomp_merges_multiple_manifests_and_emits_safe_blocks(self):
        # Program with a branch target (not at pc+16 return slot) whose predecessor
        # leaves vf1 clean, then target uses vf1 in an FMAC -> entry_clean omits clamp
        # -> safe_blocks emitted.
        # 0x00: add.xyzw vf1, vf0, vf0     (vf1 clean)
        # 0x08: ibeq vi0, vi0, 0x18        (conditional static branch to 0x18)
        # 0x10: nop                        (delay slot)
        # 0x18: add.xyzw vf2, vf1, vf0 [E] (reads vf1: entry_clean knows vf1 clean!)
        # 0x20: nop
        pairs = [
            (LOWER_NOP, 0x01E00068),          # 0x00: add.xyzw vf1, vf0, vf0
            (0x50000001, UPPER_NOP_BASE),     # 0x08: ibeq vi0, vi0, +1 -> 0x18
            (LOWER_NOP, UPPER_NOP_BASE),      # 0x10: nop
            (LOWER_NOP, 0x01E008A8 | FLAG_E), # 0x18: add.xyzw vf2, vf1, vf0 [E]
            (LOWER_NOP, UPPER_NOP_BASE),      # 0x20: nop
        ]
        body = "0:" + ",".join("%X,%X" % p for p in pairs)
        with tempfile.TemporaryDirectory() as tmp:
            m1 = os.path.join(tmp, "recorded.txt")
            m2 = os.path.join(tmp, "discovered.txt")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            with open(m1, "w", encoding="utf-8") as f:
                f.write("vu1 0 %s\n" % body)
            with open(m2, "w", encoding="utf-8") as f:
                f.write("vu1 18 %s\n" % body)
            rc = vurecomp.main(["--manifest", m1, "--manifest", m2, "--out-dir", out_dir])
            self.assertEqual(rc, 0)
            prog_cpp = open(os.path.join(out_dir, "vu_programs.cpp"), encoding="utf-8").read()
            # Merged into one program with two entry registrations (0x0 and 0x18).
            self.assertIn("{1, 0x0u, kVu1Program0Code", prog_cpp)
            self.assertIn("{1, 0x18u, kVu1Program0Code", prog_cpp)

            # Now test entry 0 alone so 0x18 is only reached statically -> kVu1Program0SafeBlocks emitted!
            out_dir2 = os.path.join(tmp, "out2")
            os.makedirs(out_dir2)
            rc2 = vurecomp.main(["--manifest", m1, "--out-dir", out_dir2])
            self.assertEqual(rc2, 0)
            prog_cpp2 = open(os.path.join(out_dir2, "vu_programs.cpp"), encoding="utf-8").read()
            self.assertIn("kVu1Program0Knows", prog_cpp2)
            self.assertIn("kVu1Program0SafeBlocks", prog_cpp2)


if __name__ == "__main__":
    unittest.main()
