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


def program(functions, name="", base=BASE, data=(), pieces_of=(), **where):
    """A Program of functions given as {address: words}, and data {address: words};
    pieces_of is {function: [its pieces out of line, in the data]}."""
    pieces = dict(functions)
    pieces.update(data)
    end = max(a + 4 * len(w) for a, w in pieces.items())
    image = bytearray(end - BASE)
    for address, words in pieces.items():
        struct.pack_into("<%dI" % len(words), image, address - BASE, *words)
    listed = [{"addr": a, "end": a + 4 * len(w), "size": 4 * len(w), "calls": []}
              for a, w in sorted(functions.items())]
    for f in listed:
        f["chunks"] = [[a, a + 4 * len(pieces[a])] for a in dict(pieces_of).get(f["addr"], ())]
    external = where.pop("external", ())
    return Program(name, {"functions": listed, "external_functions": list(external)},
                   bytes(image), BASE, **where)


def read(functions, data=(), pieces_of=()):
    results = decomp_results.wanted([program(functions, data=data, pieces_of=pieces_of)])["results"]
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


class Pieces(unittest.TestCase):
    """A function's cases lie after the jump that chooses them, outside its bounds."""
    SWITCH, CASE, OTHER, TABLE = BASE + 0x100, BASE + 0x140, BASE + 0x180, BASE + 0x300

    def case_of_a_jump_table(self, *after, table=True):
        """switch (a) { case 0: f(); after...; case 1: }"""
        where = [lui(AT, self.TABLE >> 16), addiu(AT, AT, self.TABLE), sll(V1, A0, 2),
                 addu(V1, AT, V1)] if table else [addu(V1, A0, 0)]
        switch = ENTER + where + [lw(V1, 0, V1), V1 << 21 | 8, NOP]
        case = [jal(BASE), NOP] + list(after)
        case += [beq(0, 0, (self.OTHER - self.CASE) // 4 - len(case) - 1), NOP]
        data = {self.CASE: case, self.OTHER: LEAVE, self.TABLE: [self.CASE, self.OTHER]}
        return {BASE: ANSWER, self.SWITCH: switch}, data, {self.SWITCH: [self.CASE, self.OTHER]}

    def test_a_result_read_in_a_case(self):
        self.assertEqual(read(*self.case_of_a_jump_table(READS))[0], {BASE: V0})
        self.assertEqual(read(*self.case_of_a_jump_table(DROPS, READS))[0], {})

    def test_whose_table_is_not_found(self):
        self.assertEqual(read(*self.case_of_a_jump_table(READS, table=False))[0], {BASE: V0})

    def test_passed_down_from_a_case(self):
        functions, data, pieces = self.case_of_a_jump_table()
        functions[BASE + 0x200] = calling(self.SWITCH, READS)
        self.assertEqual(read(functions, data, pieces)[0], {BASE: V0, self.SWITCH: V0})

    def test_a_read_past_the_jump_table(self):
        """v = f(); switch (a) { case 0: use v }"""
        functions, data, pieces = self.case_of_a_jump_table()
        functions[self.SWITCH] = ENTER + [jal(BASE), NOP] + functions[self.SWITCH][2:]
        data[self.CASE] = [READS] + LEAVE
        self.assertEqual(read(functions, data, pieces)[0], {BASE: V0})

    def test_a_result_set_in_a_cold_block(self):
        """The callee's body never writes $v0; its piece does."""
        far = BASE + 0x40
        body = [beq(A0, 0, (far - BASE) // 4 - 1), NOP, JR_RA, NOP]
        functions = {BASE: body, BASE + 0x100: calling(BASE, READS)}
        self.assertEqual(read(functions, {far: ANSWER}, {BASE: [far]}), ({BASE: V0}, {}))


    def test_a_table_read_past_its_end(self):
        """The words after a switch's table are another's: with cases of its own
        among them, no other counts."""
        functions, data, pieces = self.case_of_a_jump_table()
        other = BASE + 0x200
        functions[other] = ENTER + [jal(BASE + 0x40), NOP] + LEAVE
        functions[BASE + 0x40] = ANSWER
        functions[BASE + 0x280] = calling(self.SWITCH, READS)
        data[self.TABLE] = data[self.TABLE] + [other + 4 * len(ENTER)]
        self.assertNotIn(BASE + 0x40, read(functions, data, pieces)[0])

    def test_a_piece_that_ends_at_a_call(self):
        """The call's delay slot, and the reader, are in the next piece."""
        at = BASE + 0x100
        functions = {BASE: ANSWER, at: ENTER + [jal(BASE)]}
        after = at + 4 * len(functions[at])
        self.assertEqual(read(functions, {after: [NOP, READS] + LEAVE}, {at: [after]})[0],
                         {BASE: V0})

    def test_a_reader_in_no_piece(self):
        """A jump out of what is known of the function, to a reader there."""
        at, far = BASE + 0x100, BASE + 0x200
        body = ENTER + [jal(BASE), NOP]
        body += [beq(0, 0, (far - at) // 4 - len(body) - 1), NOP]
        self.assertEqual(read({BASE: ANSWER, at: body}, {far: [READS] + LEAVE})[0], {BASE: V0})

    def test_a_caller_that_is_no_function(self):
        """Code between two functions, which the analysis did not find."""
        functions = {BASE: ANSWER, BASE + 0x200: LEAVE}
        self.assertEqual(read(functions, {BASE + 0x100: calling(BASE, READS)})[0], {BASE: V0})

    def test_a_result_kept_through_another_call(self):
        """v = f(); g(); use v - g leaves the register alone."""
        keeper, at = BASE + 0x40, BASE + 0x100
        body = calling(BASE, jal(keeper), NOP, READS)
        self.assertEqual(read({BASE: ANSWER, keeper: [JR_RA, NOP], at: body}),
                         ({BASE: V0}, {keeper: V0}))
        self.assertEqual(read({BASE: ANSWER, keeper: ANSWER, at: body})[0], {keeper: V0})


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
