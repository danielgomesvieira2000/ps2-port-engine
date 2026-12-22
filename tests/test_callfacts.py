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


def lui(rt, imm): return i_type(0x0F, 0, rt, imm)
def sltiu(rt, rs, imm): return i_type(0x0B, rs, rt, imm)
def addu(rd, rs, rt): return r_type(rs, rt, rd, 0x21)
def sll(rd, rt, sa): return r_type(0, rt, rd, 0, sa)
def beq(rs, rt, words): return i_type(0x04, rs, rt, words)


def jr(rs): return rs << 21 | 8


class Pieces(unittest.TestCase):
    """A function's cold blocks and the cases of its jump tables lie outside its
    bounds: what they read, write, call and return is the function's as well."""
    LEAF, SWITCH, CASE, TABLE = BASE, BASE + 0x40, BASE + 0x100, BASE + 0x200
    AT, T0 = 1, 8

    def program(self, case, leaf=(JR_RA, NOP), listed=True, bound=2):
        """f(n): switch (n) { case 0: `case`; case 1: return 1; }, with a leaf it may call."""
        body = [sltiu(self.AT, A0, bound), beq(self.AT, 0, 9), NOP, lui(self.AT, self.TABLE >> 16),
                addiu(self.AT, self.AT, self.TABLE), sll(V1, A0, 2), addu(V1, self.AT, V1), lw(V1, 0, V1),
                jr(V1), NOP, NOP, JR_RA, addiu(V0, 0, 1)]
        if not bound:
            body[0] = addiu(self.AT, 0, 1)
        words = {self.LEAF: leaf, self.SWITCH: body, self.CASE: case,
                 self.TABLE: [self.CASE, self.SWITCH + 44]}
        image = bytearray(0x208)
        for at, listing in words.items():
            struct.pack_into("<%dI" % len(listing), image, at - BASE, *listing)
        functions = [{"addr": a, "end": a + 4 * len(words[a]), "size": 4 * len(words[a]), "calls": []}
                     for a in (self.LEAF, self.SWITCH)]
        if listed:
            functions[1]["chunks"] = [[self.CASE, self.CASE + 4 * len(case)]]
        return {"functions": functions, "regions": []}, bytes(image), BASE

    ENTER = [addiu(SP, SP, -16), sd(RA, 0, SP)]
    LEAVE = [ld(RA, 0, SP), JR_RA, addiu(SP, SP, 16)]

    def test_an_argument_a_case_reads(self):
        for listed in (True, False):                 # an overlay's callee outside it is without them
            sure, unknown = decomp.exact_parameters(*self.program([sw(A2, 0, 0), JR_RA, NOP], listed=listed))
            self.assertEqual(sure[self.SWITCH], (0, 2))
            self.assertNotIn(self.SWITCH, unknown)

    def test_a_jump_whose_table_is_not_found_reads_what_cannot_be_known(self):
        sure, unknown = decomp.exact_parameters(*self.program([sw(A2, 0, 0), JR_RA, NOP], bound=0))
        self.assertEqual(len(sure[self.SWITCH]), 16)
        self.assertIn(self.SWITCH, unknown)

    def test_a_register_a_case_writes_is_not_kept(self):
        kept = callfacts.kept_registers(*self.program([addiu(A3, 0, 0), JR_RA, NOP]))[self.SWITCH]
        self.assertFalse(kept >> A3 & 1)
        self.assertTrue(kept >> self.T0 & 1)
        self.assertEqual(callfacts.kept_registers(*self.program([JR_RA, NOP], bound=0)).get(self.SWITCH, 0), 0)

    def test_a_result_written_in_a_cold_block_is_not_kept(self):
        cold = [beq(A0, 0, 39), NOP, JR_RA, NOP]     # to 0x1000A0
        words = cold + [NOP] * 36 + [JR_RA, addiu(V0, 0, 1)]
        database = {"functions": [{"addr": BASE, "end": BASE + 16, "size": 16, "calls": []}], "regions": []}
        kept = callfacts.kept_registers(database, struct.pack("<%dI" % len(words), *words), BASE)
        self.assertFalse(kept[BASE] >> V0 & 1)
        self.assertTrue(kept[BASE] >> A3 & 1)

    def test_a_register_a_case_reads_after_its_call_is_relied_on(self):
        case = self.ENTER + [addiu(V1, 0, 1), jal(self.LEAF), NOP, sw(V1, 0, 0)] + self.LEAVE
        given = self.program(case)
        kept = callfacts.kept_registers(*given)
        sure, _unknown = decomp.exact_parameters(*given)
        self.assertEqual(callfacts.relied_registers(*given, kept, sure), {self.LEAF: 1 << V1})

    def test_a_case_returns_64_bits(self):
        self.assertEqual(callfacts.wide_results(*self.program([JR_RA, ld(V0, 0, A0)])), {self.SWITCH})
        self.assertEqual(callfacts.wide_results(*self.program([JR_RA, lw(V0, 0, A0)])), frozenset())

    def test_running_into_the_next_function_is_a_tail_call(self):
        database, image, at = program([addiu(A0, 0, 1)], [sw(A1, 0, A0), JR_RA, NOP])
        self.assertEqual(decomp.exact_parameters(database, image, BASE)[0], {at[0]: (1,), at[1]: (0, 1)})


class Outcomes(unittest.TestCase):
    """A stored outcome holds while what its function was told of others does."""

    def key(self, arity=None, kept=None, wide=(), relied=None):
        facts = decomp.Arity(arity or {})
        facts.kept, facts.wide, facts.relied = kept or {}, set(wide), relied or {}
        image = struct.pack("<4I", jal(BASE + 0x40), NOP, JR_RA, NOP)
        return decomp.facts_key({"addr": BASE, "end": BASE + 16, "size": 16, "calls": []}, facts, image, BASE)

    def test_what_changes_it(self):
        callee, other = BASE + 0x40, BASE + 0x80
        nothing = self.key()
        self.assertEqual(nothing, self.key({callee: 0xFFFFFFFF, other: 3}, {other: 4}, (other,), {other: 1}))
        changed = [self.key({callee: 1}), self.key({callee: 3}), self.key(kept={callee: 4}),
                   self.key(wide=(callee,)), self.key(relied={BASE: 4})]
        self.assertEqual(len(set(changed + [nothing])), 6)

    def test_a_function_two_overlays_have_there(self):
        overlay = lambda image, start, end, beside, starts: (start, end, image, beside, starts)
        overlays = {os.path.normpath("/g/a"): overlay("a", 0x100, 0x200, {"b"}, {0x100}),
                    os.path.normpath("/g/b"): overlay("b", 0x200, 0x300, set(), {0x200, 0x240, 0x280}),
                    os.path.normpath("/g/c"): overlay("c", 0x200, 0x260, set(), {0x200, 0x250, 0x280})}

        class Game:
            base, directory = object(), "/g/a"
        saved, decomp._overlays = decomp._overlays, lambda game: overlays
        try:
            self.assertEqual(decomp._ambiguous_starts(Game), {0x200})
        finally:
            decomp._overlays = saved


if __name__ == "__main__":
    unittest.main()
