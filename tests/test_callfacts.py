"""What a call leaves behind (ps2decomp/callfacts.py): the three ways File #2's
inventory lost its icons and its percentage past a check that took the calling
convention at its word."""

import os
import struct
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import decomp
from ps2decomp import callfacts, calls

BASE = 0x00100000
V0, V1, A0, A1, A2, A3, SP, RA = 2, 3, 4, 5, 6, 7, 29, 31
JR_RA, NOP = RA << 21 | 8, 0


def i_type(op, rs, rt, imm): return op << 26 | rs << 21 | rt << 16 | imm & 0xFFFF
def r_type(rs, rt, rd, funct, sa=0): return rs << 21 | rt << 16 | rd << 11 | sa << 6 | funct
def sw(rt, offset, rs): return i_type(0x2B, rs, rt, offset)
def lw(rt, offset, rs): return i_type(0x23, rs, rt, offset)
def ld(rt, offset, rs): return i_type(0x37, rs, rt, offset)
def sd(rt, offset, rs): return i_type(0x3F, rs, rt, offset)
def addiu(rt, rs, imm): return i_type(0x09, rs, rt, imm)
def move(rd, rs): return r_type(rs, 0, rd, 0x2D)
def jal(target): return 3 << 26 | target >> 2 & 0x03FFFFFF


def program(*functions):
    """(database, image, addresses) of functions given as lists of words, or as
    functions of the addresses so far."""
    words, listed, addresses = [], [], []
    for function in functions:
        at = BASE + 4 * len(words)
        body = function(addresses) if callable(function) else function
        listed.append({"addr": at, "end": at + 4 * len(body), "size": 4 * len(body), "calls": []})
        addresses.append(at)
        words += body
    return {"functions": listed, "regions": []}, struct.pack("<%dI" % len(words), *words), addresses


# setter(x): *x = 0, touching nothing but $a0
SETTER = [sw(0, 0, A0), JR_RA, NOP]


def passes_through(at):
    """f(a, x): setter(a), then setter2 with $a3 - never named before the call."""
    return [addiu(SP, SP, -16), sd(RA, 0, SP), addiu(V1, 0, 1), jal(at[0]), NOP,
            sw(V1, 0, A3), ld(RA, 0, SP), JR_RA, addiu(SP, SP, 16)]


class CallFacts(unittest.TestCase):
    def test_an_argument_read_after_a_call_that_leaves_it_is_an_argument(self):
        database, image, at = program(SETTER, passes_through)
        self.assertNotIn(3, calls.live_parameters(database, image, BASE)[at[1]])
        sure, unknown = decomp.exact_parameters(database, image, BASE)
        self.assertIn(3, sure[at[1]])
        self.assertNotIn(at[1], unknown)

    def test_registers_kept_and_relied_on(self):
        database, image, at = program(SETTER, passes_through)
        kept = callfacts.kept_registers(database, image, BASE)
        self.assertTrue(kept[at[0]] >> V1 & 1 and kept[at[0]] >> A3 & 1)
        self.assertTrue(kept[at[0]] >> V0 & 1)
        self.assertFalse(kept[at[1]] >> V1 & 1)
        sure, _unknown = decomp.exact_parameters(database, image, BASE)
        relied = callfacts.relied_registers(database, image, BASE, kept, sure)
        self.assertEqual(relied[at[0]], 1 << V1 | 1 << A3)

    def test_a_result_of_64_bits(self):
        wide = [JR_RA, ld(V0, 0, A0)]
        word = [JR_RA, lw(V0, 0, A0)]
        passes_on = lambda at: [addiu(SP, SP, -16), sd(RA, 0, SP), jal(at[0]), NOP,
                                ld(RA, 0, SP), JR_RA, addiu(SP, SP, 16)]
        copies = [JR_RA, move(V0, A0)]
        database, image, at = program(wide, word, passes_on, copies)
        self.assertEqual(callfacts.wide_results(database, image, BASE), {at[0], at[2]})


if __name__ == "__main__":
    unittest.main()
