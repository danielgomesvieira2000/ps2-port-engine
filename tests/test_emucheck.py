"""The interpreter's native run loop (ee_core) against emu.py, on synthetic code.

Skipped when ee_core is not built (tools/build_native.py). tools/emucheck.py
runs the same checks, larger, on a game's own code.
"""

import os
import struct
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

from ps2decomp import emucheck, layout
from ps2decomp.emu import Machine

BASE = 0x00100000
AT = BASE + 0x100
JR_RA = 0x03E00008


def machine(rust, words=()):
    image = bytearray(0x2000)
    image[:4 * len(words)] = struct.pack("<%dI" % len(words), *words)
    m = Machine(BASE, bytes(image), 0x02000000 - BASE)
    m.use_rust = rust
    return m


def itype(op, rs, rt, imm):
    return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


def rtype(funct, rs, rt, rd, sa=0):
    return (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct


@unittest.skipUnless(emucheck.available(), "ee_core is not built")
class TestNativeLoop(unittest.TestCase):
    def test_random_instructions(self):
        distinct = emucheck.check_instructions(machine(False), machine(True), AT,
                                               layout.CURRENT.scratch, 6000, seed=3,
                                               samples=300_000)
        self.assertGreater(distinct, 300)

    def test_float_edge_values(self):
        values = [0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00000,
                  0x00000001, 0x4F000000]
        count = emucheck.check_float_edges(machine(False), machine(True), AT, values,
                                           (0, 0x80000000), samples=300_000)
        self.assertGreater(count, 1000)

    def test_calls(self):
        """Whole calls: a store loop, a budget overrun, a fault, a stubbed pointer call."""
        # 0x00: fill a0[0..a1) with a2, return the end pointer
        fill = [itype(0x09, 5, 8, 0),            # addiu $t0, $a1, 0
                itype(0x2B, 4, 6, 0),            # sw $a2, 0($a0)
                itype(0x09, 8, 8, -1),           # addiu $t0, $t0, -1
                itype(0x09, 4, 4, 4),            # addiu $a0, $a0, 4
                itype(0x05, 8, 0, -4),           # bne $t0, $zero, -4 (to the sw)
                0,
                JR_RA,
                rtype(0x21, 4, 0, 2)]            # addu $v0, $a0, $zero
        spin = [itype(0x04, 0, 0, -1), 0]        # b . ; nop
        fault = [itype(0x23, 0, 2, 0x10), JR_RA, 0]          # lw $v0, 0x10($zero)
        pointer = [rtype(0x21, 31, 0, 9),                     # addu $t1, $ra, $zero
                   rtype(0x09, 4, 0, 31), 0,                  # jalr $a0 (links $ra)
                   rtype(0x08, 9, 0, 0), 0]                   # jr $t1
        words = fill + spin + fault + pointer
        py, rs = machine(False, words), machine(True, words)
        scratch = layout.CURRENT.scratch
        cases = [("fill", BASE, (scratch, 9, 0x12345678), None),
                 ("spin", BASE + 4 * len(fill), (), None),
                 ("fault", BASE + 4 * (len(fill) + len(spin)), (), None),
                 ("pointer", BASE + 4 * (len(fill) + len(spin) + len(fault)), (0x0BAD0000,), None)]

        def scratch_write(m, _contents):
            m.memory.write(scratch, bytes(64))

        outcomes = emucheck.check_calls(py, rs, cases, scratch_write, 10_000)
        self.assertEqual(outcomes, {"ok": 2, "ExecutionLimit": 1, "MemoryFault": 1})


if __name__ == "__main__":
    unittest.main()
