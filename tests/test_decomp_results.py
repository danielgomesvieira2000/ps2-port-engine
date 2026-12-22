"""Results of void functions that a caller reads (tools/decomp_results.py): a
menu step declared void whose table's dispatcher returned what it left in $v0."""

import os
import struct
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import decomp_results
from decomp_results import F0, V0, Program

BASE, OVERLAY = 0x00100000, 0x00100400
AT, V1, A0, S0, SP, RA = 1, 3, 4, 16, 29, 31
JR_RA, NOP = RA << 21 | 8, 0


def i_type(op, rs, rt, imm): return op << 26 | rs << 21 | rt << 16 | imm & 0xFFFF
def r_type(rs, rt, rd, funct, sa=0): return rs << 21 | rt << 16 | rd << 11 | sa << 6 | funct
def sw(rt, offset, rs): return i_type(0x2B, rs, rt, offset)
def lw(rt, offset, rs): return i_type(0x23, rs, rt, offset)
def ld(rt, offset, rs): return i_type(0x37, rs, rt, offset)
def sd(rt, offset, rs): return i_type(0x3F, rs, rt, offset)
def swc1(ft, offset, rs): return i_type(0x39, rs, ft, offset)
def lwc1(ft, offset, rs): return i_type(0x31, rs, ft, offset)
def addiu(rt, rs, imm): return i_type(0x09, rs, rt, imm)
def lui(rt, imm): return i_type(0x0F, 0, rt, imm)
def addu(rd, rs, rt): return r_type(rs, rt, rd, 0x21)
def sll(rd, rt, sa): return r_type(0, rt, rd, 0, sa)
def beq(rs, rt, words): return i_type(0x04, rs, rt, words)
def jal(target): return 3 << 26 | target >> 2 & 0x03FFFFFF
def j(target): return 2 << 26 | target >> 2 & 0x03FFFFFF
def jalr(rs): return r_type(rs, 0, RA, 9)


ENTER = [addiu(SP, SP, -16), sd(RA, 0, SP)]
LEAVE = [ld(RA, 0, SP), JR_RA, addiu(SP, SP, 16)]
V0_REGISTER = 2
ANSWER = [JR_RA, addiu(V0_REGISTER, 0, 1)]            # sets $v0
SETTER = [sw(0, 0, A0), JR_RA, NOP]                   # touches nothing


def calling(target, *after):
    return ENTER + [jal(target), NOP] + list(after) + LEAVE


READS = sw(V0_REGISTER, 4, 0)
DROPS = addiu(V0_REGISTER, 0, 0)


def program(functions, name="", base=BASE, data=(), **where):
    """A Program of functions given as {address: words}, and data {address: words}."""
    pieces = dict(functions)
    pieces.update(data)
    end = max(a + 4 * len(w) for a, w in pieces.items())
    image = bytearray(end - BASE)
    for address, words in pieces.items():
        struct.pack_into("<%dI" % len(words), image, address - BASE, *words)
    listed = [{"addr": a, "end": a + 4 * len(w), "size": 4 * len(w), "calls": []}
              for a, w in sorted(functions.items())]
    external = where.pop("external", ())
    return Program(name, {"functions": listed, "external_functions": list(external)},
                   bytes(image), BASE, **where)


def read(functions, data=()):
    results = decomp_results.wanted([program(functions, data=data)])["results"]
    return {a: v[0] for (_p, a), v in results.items() if v[0]}, \
           {a: v[1] for (_p, a), v in results.items() if v[1]}


class Direct(unittest.TestCase):
    def test_a_result_read_after_the_call(self):
        wanted, _kept = read({BASE: ANSWER, BASE + 0x100: calling(BASE, READS)})
        self.assertEqual(wanted, {BASE: V0})

    def test_written_before_it_is_read(self):
        wanted, _kept = read({BASE: ANSWER, BASE + 0x100: calling(BASE, DROPS, READS)})
        self.assertEqual(wanted, {})

    def test_read_past_a_branch(self):
        caller = calling(BASE, beq(A0, 0, 2), NOP, DROPS, READS)
        self.assertEqual(read({BASE: ANSWER, BASE + 0x100: caller})[0], {BASE: V0})

    def test_a_float(self):
        half = [JR_RA, lwc1(0, 0, A0)]
        wanted, _kept = read({BASE: half, BASE + 0x100: calling(BASE, swc1(0, 4, 0))})
        self.assertEqual(wanted, {BASE: F0})

    def test_a_function_that_leaves_the_register_alone_returns_nothing(self):
        caller = ENTER + [addiu(V0_REGISTER, 0, 7), jal(BASE), NOP, READS] + LEAVE
        wanted, kept = read({BASE: SETTER, BASE + 0x100: caller})
        self.assertEqual((wanted, kept), ({}, {BASE: V0}))


class PassedDown(unittest.TestCase):
    MIDDLE, TOP = BASE + 0x100, BASE + 0x200

    def test_a_caller_that_returns_it_wants_it_when_its_caller_does(self):
        for after, expected in ((READS, {BASE: V0, self.MIDDLE: V0}), (DROPS, {})):
            functions = {BASE: ANSWER, self.MIDDLE: calling(BASE), self.TOP: calling(self.MIDDLE, after)}
            self.assertEqual(read(functions)[0], expected)

    def test_a_tail_call(self):
        functions = {BASE: ANSWER, self.MIDDLE: [j(BASE), NOP], self.TOP: calling(self.MIDDLE, READS)}
        self.assertEqual(read(functions)[0], {BASE: V0, self.MIDDLE: V0})


class Tables(unittest.TestCase):
    TABLE = BASE + 0x300

    def dispatch(self, *after):
        """table[a]()"""
        return ENTER + [lui(AT, self.TABLE >> 16), addiu(AT, AT, self.TABLE), sll(V1, A0, 2),
                        addu(V1, AT, V1), lw(V1, 0, V1), jalr(V1), NOP] + list(after) + LEAVE

    def functions(self, *after):
        return {BASE: ANSWER, BASE + 0x40: ANSWER, BASE + 0x80: ANSWER, BASE + 0x100: self.dispatch(*after)}

    def test_every_function_of_the_table(self):
        table = {self.TABLE: [BASE, 0, BASE + 0x40, 0x12345678, BASE + 0x80]}
        self.assertEqual(read(self.functions(READS), table)[0], {BASE: V0, BASE + 0x40: V0})
        self.assertEqual(read(self.functions(DROPS), table)[0], {})

    def test_a_pointer_from_elsewhere_is_counted(self):
        functions = {BASE: ANSWER, BASE + 0x100: ENTER + [lw(V1, 0, A0), jalr(V1), NOP, READS] + LEAVE}
        found = decomp_results.wanted([program(functions)])
        self.assertEqual((found["results"], found["unresolved"]), ({}, {"": 1}))


class Overlays(unittest.TestCase):
    def setUp(self):
        self.executable = program({BASE: ANSWER, BASE + 0x100: calling(OVERLAY, READS)})
        functions = {OVERLAY: ANSWER, OVERLAY + 0x40: calling(BASE, READS)}
        external = self.executable.database["functions"]
        self.overlay = lambda name: program(functions, name, external=external, path=name,
                                            span=(OVERLAY, OVERLAY + 0x100), beside=(name,))

    def test_calls_between_the_executable_and_an_overlay(self):
        results = decomp_results.wanted([self.executable, self.overlay("one")])["results"]
        self.assertEqual({k: v[0] for k, v in results.items()}, {("", BASE): V0, ("one", OVERLAY): V0})

    def test_a_call_to_one_of_two_overlays_is_in_doubt(self):
        programs = [self.executable, self.overlay("one"), self.overlay("two")]
        found = decomp_results.wanted(programs)
        self.assertEqual(found["results"]["one", OVERLAY][0::3], [0, V0])
        declared = {("one", OVERLAY): ("Step", "void", "a.cpp"), ("", BASE): ("Ask", "void", "b.cpp")}
        self.assertEqual(decomp_results.lost(found, declared),
                         ([("", BASE)], [], [("one", OVERLAY)]))


class Declared(unittest.TestCase):
    def test_only_void_entries(self):
        found = {"results": {("", BASE): [V0, 0, [], 0]}}
        self.assertEqual(decomp_results.lost(found, {("", BASE): ("Ask", "int", "a.cpp")}), ([], [], []))


if __name__ == "__main__":
    unittest.main()
