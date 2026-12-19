"""Folding single-use temporaries: what may move, and what must not."""

import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

from ps2decomp import liveness

SYNCED = {"v0", "v1", "a0", "a1", "t0", "t1"}
RETURNED = {"v0", "v1"}


def fold(code, condition=None, live=()):
    return liveness.fold(code, condition, set(live), SYNCED, RETURNED)


class TestFold(unittest.TestCase):
    def test_a_temporary_folds_into_the_condition_that_uses_it(self):
        code, condition = fold(["v0 = ReadS32((u32)a0 + 0x20u);", "v0 = (u64)((s64)a1 < (s64)v0);"],
                               "v0 != 0ull")
        self.assertEqual(code, [])
        self.assertIn("ReadS32((u32)a0 + 0x20u)", condition)

    def test_a_live_result_is_kept(self):
        code, _ = fold(["v0 = ReadS32((u32)a0);", "v0 = v0 + 1;"], live={"v0"})
        self.assertEqual(code, ["v0 = (ReadS32((u32)a0)) + 1;"])

    def test_a_load_is_not_moved_past_a_store(self):
        code, _ = fold(["t0 = ReadS32((u32)a0);", "Write32((u32)a0, 5u);", "v0 = t0;"])
        self.assertEqual(code[0], "t0 = ReadS32((u32)a0);")

    def test_nothing_moves_into_or_past_a_call(self):
        code, _ = fold(["t0 = a0 & 1;", "out(); Call(c, 0x100u); in();", "v0 = v0 + t0;"])
        self.assertEqual(code[0], "t0 = a0 & 1;")

    def test_an_operand_redefined_in_between_blocks_the_fold(self):
        code, _ = fold(["t0 = a0 + 1;", "a0 = 7;", "v0 = t0;"], live={"a0"})
        self.assertEqual(code[0], "t0 = a0 + 1;")

    def test_two_uses_keep_the_definition(self):
        code, _ = fold(["t0 = a0 + 1;", "v0 = t0 + t0;"])
        self.assertEqual(code[0], "t0 = a0 + 1;")

    def test_a_compound_statement_never_takes_a_fold(self):
        code, _ = fold(["t0 = lo + 1;", "{ u64 lo = Read64(q); t1 = t0; }"])
        self.assertEqual(code[0], "t0 = lo + 1;")


class TestReferenceOutputs(unittest.TestCase):
    def test_hi_is_not_read_after_the_next_divide(self):
        # CRI's adxt_stat_decinfo (Resident Evil Outbreak 0x001341B0): div; addiu;
        # mfhi; div. mfhi takes the first remainder - the loop's 488-byte skip.
        code, _ = fold(["Divide(hi, lo, v0, t0, true);", "v0 = Sx32(v0 + 0x7FFu);", "v1 = hi;",
                        "Divide(hi, lo, v0, t0, true);", "v1 = Sx32(t0 - v1);", "Write32((u32)a0, (u32)v1);"])
        mfhi = code.index("v1 = hi;") if "v1 = hi;" in code else None
        self.assertIsNotNone(mfhi, code)
        self.assertLess(mfhi, code.index("Divide(hi, lo, v0, t0, true);", 1) if code.count(
            "Divide(hi, lo, v0, t0, true);") > 1 else len(code), code)
        second = [k for k, line in enumerate(code) if line.startswith("Divide(") and k > 0][-1]
        self.assertLess(mfhi, second, code)

    def test_a_multiply_defines_hi_and_lo(self):
        _, defined = liveness.uses_defs("Multiply(hi, lo, a0, a1, true, false); v0 = lo;", SYNCED, RETURNED)
        self.assertEqual(defined, {"hi", "lo", "v0"})

    def test_a_lane_operation_defines_its_destination(self):
        _, defined = liveness.uses_defs("Lanes(kPadduw, v0, c.rh[2], a0, c.rh[4], a1, c.rh[5]);",
                                        SYNCED, RETURNED)
        self.assertEqual(defined, {"v0"})
        # t0 = v0 + 1 may not move past the Lanes that rewrites v0.
        code, _ = fold(["t0 = v0 + 1;", "Lanes(kPadduw, v0, c.rh[2], a0, c.rh[4], a1, c.rh[5]);",
                        "v1 = t0;"])
        self.assertEqual(code[0], "t0 = v0 + 1;")

    def test_nothing_folds_into_a_reference(self):
        code, _ = fold(["hi = a0;", "Multiply(hi, lo, a1, t0, true, true); v0 = lo;"])
        self.assertEqual(code[0], "hi = a0;")


class TestConditionalAssignment(unittest.TestCase):
    def test_a_conditional_assignment_does_not_kill_its_target(self):
        # movn after a shift: the shifted value survives when the condition fails.
        code = ["s1 = (s1 << 1);", "v0 = s1 | a3;", "if (v1 != 0) s1 = v0;"]
        folded, _ = liveness.fold(code, "v0 == 0ull", {"s1"}, {"s1", "v0", "v1", "a3"}, set())
        self.assertIn("s1 = (s1 << 1);", folded)


class _Block:
    def __init__(self, code, kind="cond", taken=None, next=None, condition=None, slot="", likely=False):
        self.code, self.kind, self.taken, self.next = code, kind, taken, next
        self.condition, self.slot, self.likely = condition, slot, likely


class TestLeavingBranch(unittest.TestCase):
    def test_a_branch_out_of_the_function_keeps_everything_live(self):
        # 0x002A5D40: `s3 = 5` then `beq v1, s3` to code past the function's end,
        # which returns s3. The branch is the only use the block sees, so without
        # the exit the 5 folded into the condition and the target returned 0.
        synced = {"v1", "a0", "s3"}
        blocks = {0x100: _Block(["s3 = 0x5ull;", "v1 = ReadS32((u32)a0 + 0x8u);"],
                                taken=0x900, next=0x110, condition="v1 == s3"),
                  0x110: _Block(["s3 = 0x2ull;"], kind="return")}
        live = liveness.live_out(blocks, {0x100: [0x110], 0x110: []}, synced, set(),
                                 lambda b: b.condition, lambda b: b.slot)
        self.assertIn("s3", live[0x100])
        code, _ = liveness.fold(blocks[0x100].code, "v1 == s3", live[0x100], synced, set())
        self.assertIn("s3 = 0x5ull;", code)


class TestBranchLikelySlot(unittest.TestCase):
    def test_likely_slot_write_does_not_kill_fallthrough_use(self):
        # AC2:AA 0x001E4A60 (0x001E5C2C..0x001E5C54): block 0x100 sets v1 and
        # uses it once; block 0x110 is a branch-likely whose delay slot overwrites
        # v1 on the taken edge only; fall-through 0x120 reads the original v1.
        synced = {"v0", "v1", "a1", "s0", "gp"}
        blocks = {
            0x100: _Block(["v1 = Sx32(a1 + s0);", "v0 = ReadS8((u32)v1 + 0x1520u);"],
                          taken=0x130, next=0x110, condition="v0 != 0ull",
                          slot="v0 = ReadS32((u32)a1 + 0x4504u);", likely=True),
            0x110: _Block(["v0 = ReadS8((u32)gp + 0xFFFFB5E9u);"],
                          taken=0x140, next=0x120, condition="v0 != 0ull",
                          slot="v1 = ReadS32((u32)gp + 0xFFFFADE8u);", likely=True),
            0x120: _Block(["v1 = ReadS8((u32)v1 + 0x1526u);"], kind="return"),
            0x130: _Block([], kind="return"),
            0x140: _Block(["v0 = ReadS8((u32)v1 + 0x23A2u);"], kind="return"),
        }
        succs = {0x100: [0x130, 0x110], 0x110: [0x140, 0x120], 0x120: [], 0x130: [], 0x140: []}
        live = liveness.live_out(blocks, succs, synced, {"v0"},
                                 lambda b: b.condition, lambda b: b.slot)
        self.assertIn("v1", live[0x100])
        self.assertIn("v1", live[0x110])
        code, _ = liveness.fold(blocks[0x100].code, blocks[0x100].condition, live[0x100],
                                synced, {"v0"}, [blocks[0x100].slot])
        self.assertIn("v1 = Sx32(a1 + s0);", code)

    def test_likely_slot_write_still_kills_taken_only_use(self):
        # When v1 is used only on the taken edge and overwritten by the likely
        # delay slot, v1 is genuinely dead before the branch-likely block.
        synced = {"v0", "v1", "a1", "s0", "gp"}
        blocks = {
            0x100: _Block(["v1 = Sx32(a1 + s0);", "v0 = ReadS8((u32)v1 + 0x1520u);"],
                          kind="fall", next=0x110),
            0x110: _Block(["v0 = ReadS8((u32)gp + 0xFFFFB5E9u);"],
                          taken=0x130, next=0x120, condition="v0 != 0ull",
                          slot="v1 = ReadS32((u32)gp + 0xFFFFADE8u);", likely=True),
            0x120: _Block(["v0 = 0ull;"], kind="return"),
            0x130: _Block(["v0 = ReadS8((u32)v1 + 0x23A2u);"], kind="return"),
        }
        succs = {0x100: [0x110], 0x110: [0x130, 0x120], 0x120: [], 0x130: []}
        live = liveness.live_out(blocks, succs, synced, {"v0"},
                                 lambda b: b.condition, lambda b: b.slot)
        self.assertNotIn("v1", live[0x100])

    def test_likely_slot_read_keeps_operand_live(self):
        # A register read only by a branch-likely delay slot must stay live
        # across both its own block and any preceding block.
        synced = {"v0", "v1", "a0", "gp"}
        blocks = {
            0x0F0: _Block(["v1 = Sx32(a0 + 0x4u);", "a0 = ReadS32((u32)v1);"],
                          kind="fall", next=0x100),
            0x100: _Block(["v0 = ReadS32((u32)gp);"],
                          taken=0x120, next=0x110, condition="v0 != 0ull",
                          slot="v0 = ReadS32((u32)v1 + 0x8u);", likely=True),
            0x110: _Block(["v0 = 0ull;"], kind="return"),
            0x120: _Block([], kind="return"),
        }
        succs = {0x0F0: [0x100], 0x100: [0x120, 0x110], 0x110: [], 0x120: []}
        live = liveness.live_out(blocks, succs, synced, {"v0"},
                                 lambda b: b.condition, lambda b: b.slot)
        self.assertIn("v1", live[0x100])
        self.assertIn("v1", live[0x0F0])


if __name__ == "__main__":
    unittest.main()
