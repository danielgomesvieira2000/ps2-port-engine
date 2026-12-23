"""What the native check never reaches (tools/decomp_cover.py): a made-up lifted
function whose fault is behind a state, a screen and a button at once."""

import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import decomp
import decomp_cover
from ps2decomp import cppcheck

STEP, PICK, QUIET, HELPER = 0x00101000, 0x00102000, 0x00103000, 0x00109000

# if (state == 0x1234 && screen == 0x77 && (buttons & 0x40)) helper(address of a word)
LIFTED = {STEP: """void F_00101000(lifted::Context& c) {
    u64 ra = c.r[31];
    { bool t; t = generated::ReadU16((u32)c.r[4] + 0x10u) != 0x1234ull; if (t) goto L_00101040; }
    c.r[3] = generated::ReadU8((u32)c.r[4] + 0x20u);
    { bool t; t = c.r[3] != 0x77ull; if (t) goto L_00101040; }
    c.r[3] = generated::ReadS32((u32)c.r[4] + 0x24u);
    c.r[2] = c.r[3] & 0x40ull;
    { bool t; t = c.r[2] == 0ull; if (t) goto L_00101040; }
    c.r[4] = lifted::Sx32((u32)c.r[4] + 0x28u);
    c.r[31] = 0x00101030ull; lifted::Call(c, 0x00109000u);
    goto L_00101040;
L_00101038:
    { bool t; t = c.r[2] != 0ull; if (t) goto L_00101040; }
L_00101040:
    c.r[31] = ra; return;
}
""", PICK: """void F_00102000(lifted::Context& c) {
    u32 jump;
    { bool t; t = c.r[4] >= 0x3ull; if (t) goto L_00102030; }
    c.r[2] = generated::ReadS32(0x00200000u + ((u32)c.r[4] << 2));
    jump = (u32)c.r[2]; goto dispatch;
L_00102010:
    c.r[2] = 5ull; return;
L_00102020:
    c.r[2] = 6ull; return;
L_00102030:
    c.r[2] = 0ull; return;
dispatch:
    switch (jump) { case 0x00102010u: goto L_00102010; case 0x00102014u: goto L_00102030; case 0x00102020u: goto L_00102020; default: lifted::Trap(jump); }
}
""", QUIET: """void F_00103000(lifted::Context& c) {
    c.r[2] = 7ull; return;
}
"""}
TABLE = {0x00200000: 0x00102010, 0x00200004: 0x00102020, 0x00200008: 0x00102010}

SOURCE = """#include "ps2rt/decomp.h"
using namespace decomp;
void D_00101000(lifted::Context& c) {
    Entry e(c);
    const u32 me = e.uarg(0);
    if (Load<u16>(me + 0x10) == 0x1234 && Load<u8>(me + 0x20) == 0x77 && (Load<s32>(me + 0x24) & 0x40))
        Invoke(c, 0x00109000, %s);
}
DECOMP(0x00101000, D_00101000, "Step", void)
void D_00102000(lifted::Context& c) {
    Entry e(c);
    const u64 n = c.r[4];
    e.ret(n >= 3 ? 0 : n == 1 ? 6 : 5);
}
DECOMP(0x00102000, D_00102000, "Pick", int)
void D_00103000(lifted::Context& c) {
    c.r[2] = 0;
}
DECOMP(0x00103000, D_00103000, "Quiet", void)
"""
RETURNS = {STEP: 0, PICK: 1, QUIET: 0}


class Instrumented(unittest.TestCase):
    def test_points(self):
        text, points = decomp_cover.instrument(LIFTED[STEP], 10)
        self.assertEqual([p[0] for p in points], ["branch"] * 6 + ["call"])   # not the dead label's
        self.assertIn("cover::B(10, bool(", text)
        self.assertIn("cover::C(16, c)", text)
        self.assertIn("t = cover::kO << ", text)

    def test_jump_table(self):
        _text, points = decomp_cover.instrument(LIFTED[PICK], 0, TABLE.values())
        self.assertEqual([p[2] for p in points if p[0] == "jump"], ["to 0x00102010", "to 0x00102020"])

    def test_a_trap_is_not_wanted(self):
        _text, points = decomp_cover.instrument(
            "void F_00000010(lifted::Context& c) {\n    if (c.r[4] == 0ull) lifted::Trap(0x10u);\n    return;\n}\n", 0)
        self.assertEqual([p[0] for p in points], ["branch", "trap"])

    def test_constants(self):
        values = decomp_cover.constants_of(LIFTED[STEP])
        self.assertTrue({0x1233, 0x1234, 0x1235, 0x77, 0x40} <= set(values))
        self.assertNotIn(HELPER, values)


# A vector built in the frame for a callee that reads three words of it; the fourth
# is a leaving of the original's.
FRAMED = 0x00104000
VECTOR = """void F_00104000(lifted::Context& c) {
    u64 ra = c.r[31];
    c.r[29] = lifted::Sx32((u32)c.r[29] + 0xFFFFFFE0u);
    c.r[2] = generated::ReadS32((u32)c.r[4] + 0x10u);
    generated::Write32((u32)c.r[29], (u32)c.r[2]);
    c.r[2] = generated::ReadS32((u32)c.r[4] + 0x14u);
    generated::Write32((u32)c.r[29] + 0x4u, (u32)c.r[2]);
    c.r[2] = generated::ReadS32((u32)c.r[4] + 0x18u);
    generated::Write32((u32)c.r[29] + 0x8u, (u32)c.r[2]);
    generated::Write32((u32)c.r[29] + 0xCu, (u32)c.r[2]);
    c.r[4] = c.r[29];
    c.r[31] = 0x00104030ull; lifted::Call(c, 0x00109000u);
    c.r[29] = lifted::Sx32((u32)c.r[29] + 0x20u);
    c.r[31] = ra; return;
}
"""
VECTOR_SOURCE = """#include "ps2rt/decomp.h"
using namespace decomp;
void D_00104000(lifted::Context& c) {
    Entry e(c);
    const u32 me = e.uarg(0);
    Frame frame(c, 0x20);
    Store(frame.at(0), Load<s32>(me + 0x10));
    Store(frame.at(4), Load<s32>(me + %s));
    Store(frame.at(8), Load<s32>(me + 0x18));
    Invoke(c, 0x00109000, frame.at(0));
}
DECOMP(0x00104000, D_00104000, "Vector", void)
"""

ORDERED = 0x00105000
STORES = """void F_00105000(lifted::Context& c) {
    u64 ra = c.r[31];
    generated::Write32((u32)c.r[4] + 0x40u, 0x7u);
    c.r[31] = 0x00105010ull; lifted::Call(c, 0x00109000u);
    generated::Write32(0x00300000u, 0x9u);
    c.r[31] = ra; return;
}
"""
STORES_SOURCE = """#include "ps2rt/decomp.h"
using namespace decomp;
void D_00105000(lifted::Context& c) {
    Entry e(c);
    const u32 me = e.uarg(0);
    Store(me + 0x40, u32(%s));
    Invoke(c, 0x00109000, me);
    Store(0x00300000, u32(%s));
}
DECOMP(0x00105000, D_00105000, "Stores", void)
"""


class Reads(unittest.TestCase):
    """PassedReads on made-up machine code."""

    def summary(self, *words):
        code = struct.pack("<%dI" % len(words), *words)
        return decomp_cover.PassedReads(lambda a, n: code[a - 0x1000:a - 0x1000 + n]).summary(0x1000)

    def test_through_a_copy_past_a_branch(self):
        reads, _wrote, whole, _stores = self.summary(
            0x00804025,             # move $t0, $a0
            0x10A00003,             # beq $a1, $0, +3
            0x8D020004,             # lw $v0, 4($t0)
            0x91030009,             # lbu $v1, 9($t0)
            0x00000000,
            0x03E00008, 0)[0]
        self.assertEqual(sorted(reads), [4, 5, 6, 7, 9])
        self.assertTrue(whole)

    def test_a_list_walked_by_a_loop(self):
        reads, _wrote, whole, _stores = self.summary(
            0x10000004,             # b +4, to the loop's test
            0x00001025,             # move $v0, $0
            0x84830002,             # lh $v1, 2($a0)
            0x24420001,             # addiu $v0, $v0, 1
            0x2484000E,             # addiu $a0, $a0, 14
            0x0045182A,             # slt $v1, $v0, $a1
            0x1460FFFB, 0,          # bne $v1, $0, -5
            0x03E00008, 0)[0]
        self.assertEqual(sorted(reads), [2, 3])     # the first round's
        self.assertFalse(whole)

    def test_what_it_wrote_first_is_its_own(self):
        reads, wrote, whole, _stores = self.summary(0xAC800000, 0x8C820000, 0x03E00008, 0x8C830004)[0]
        self.assertEqual((sorted(reads), sorted(wrote), whole), ([4, 5, 6, 7], [0, 1, 2, 3], True))

    def test_an_indexed_pointer_is_not_followed(self):
        self.assertFalse(self.summary(0x00851021, 0x03E00008, 0x8C430000)[0][2])     # addu $v0, $a0, $a1

    def test_what_it_may_store(self):
        # sw $0, 8($a0); lui $v0, 0x20; sb $0, 5($v0)
        found = self.summary(0xAC800008, 0x3C020020, 0xA0400005, 0x03E00008, 0)
        self.assertEqual((sorted(found[0][3]), sorted(found[8][3])), ([8, 9, 10, 11], [0x00200005]))

    def test_through_a_call(self):
        reads, _wrote, whole, _stores = self.summary(
            0x24840008,             # addiu $a0, $a0, 8
            0x0C000406, 0,          # jal 0x1018
            0x03E00008, 0, 0,
            0x03E00008, 0x90820001)[0]      # 0x1018: lbu $v0, 1($a0)
        self.assertEqual((sorted(reads), whole), ([9], True))


class Tables(unittest.TestCase):
    def test_function_tables(self):
        words = [0x00300000, 0x00300100, 0, 0x00300200] + [7] * 508
        form = "    at = 0x500000ull;\n    v0 = ReadS32((u32)at + 0xFFFFF000u);\n"
        read = lambda a, n: struct.pack("<512I", *words) if a == 0x004FF000 else bytes(n)
        found = decomp_cover.function_tables([form], read, {0x00300000, 0x00300100, 0x00300200})
        self.assertEqual(found, {0x004FF000: 0x00300000, 0x004FF004: 0x00300100, 0x004FF00C: 0x00300200})

    def test_the_functions_own_addresses_are_no_constants(self):
        self.assertNotIn(0x00102010, decomp_cover.constants_of(LIFTED[PICK]))


class Steered(unittest.TestCase):
    def compiler(self):
        try:
            cppcheck.find_vcvars()
        except cppcheck.CompilerUnavailable as exc:
            self.skipTest(str(exc))

    def examine(self, argument):
        self.compiler()
        arity = decomp.Arity({HELPER: 1})
        # The library stays loaded, so its directory cannot go.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            return decomp_cover.examine(LIFTED, [SOURCE % argument], RETURNS, arity, work, TABLE,
                                        cases=600, steered=6000)

    def test_finds_what_the_cases_miss(self):
        found = self.examine("Load<s32>(me + 0x28)")          # the word, not its address
        step = found[STEP]
        self.assertFalse(step["ordinary_difference"])
        self.assertLess(step["ordinary"], step["points"])
        self.assertEqual(step["either"], step["points"])
        self.assertTrue(step["differences"])
        self.assertIn("integer argument 0", step["differences"][0])
        self.assertEqual(found[PICK]["missed"], [])
        self.assertEqual(found[PICK]["differences"], [])
        # A void function's leftovers are a note.
        self.assertEqual(found[QUIET]["differences"], [])
        self.assertGreater(found[QUIET]["v0_differs"], 0)

    def test_the_right_source_passes(self):
        found = self.examine("me + 0x28")
        self.assertEqual([o["differences"] for o in found.values()], [[], [], []])
        self.assertEqual([o["missed"] for o in found.values()], [[], [], []])


    def framed(self, offset, passed):
        self.compiler()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            return decomp_cover.examine({FRAMED: VECTOR}, [VECTOR_SOURCE % offset], {FRAMED: 0}, decomp.Arity({HELPER: 1}),
                                        work, cases=600, steered=3000, passed=passed)[FRAMED]["differences"]

    def test_what_is_in_the_frame(self):
        reads = {(HELPER, 0): (set(range(12)), True)}
        self.assertEqual(self.framed("0x14", reads), [])
        wrong = self.framed("0x24", reads)
        self.assertTrue(wrong)
        self.assertIn("points into the frame; byte 4", wrong[0])
        self.assertIn("is not known", self.framed("0x24", None)[0])

    def ordered(self, source, uses):
        self.compiler()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            return decomp_cover.examine({ORDERED: STORES}, [source], {ORDERED: 0}, decomp.Arity({HELPER: 1}),
                                        work, cases=600, steered=1500, uses=uses)[ORDERED]

    def test_a_store_on_the_wrong_side_of_a_call(self):
        reads = {(HELPER, 0, 0x40), (HELPER, 8, 0x00300000)}
        right, wrong = (STORES_SOURCE % (a, b) for a, b in (("7", "9"), ("9", "7")))
        good = self.ordered(right, reads)
        self.assertEqual((good["differences"], good["order"], good["ordinary_difference"]), ([], [], ""))
        late = STORES_SOURCE.replace("Store(me + 0x40, u32(%s));\n    Invoke(c, 0x00109000, me);",
                                     "Invoke(c, 0x00109000, me);\n    Store(me + 0x40, u32(%s));") % ("7", "9")
        found = self.ordered(late, reads)
        self.assertIn("which uses it", found["differences"][0])
        found = self.ordered(late, ())                          # not known to be used: a note
        self.assertEqual(found["differences"], [])
        self.assertIn("argument 0 + 40", found["order"][0])
        self.assertTrue(self.ordered(wrong, reads)["differences"])


if __name__ == "__main__":
    unittest.main()
