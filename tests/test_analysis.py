"""Tests for function discovery's "does this look like code" judgement.

The check has to reject data that merely decodes - runs of zeroes are valid
`nop`s - while accepting real functions, including the very short ones: a getter
is `jr $ra; lw $v0, 8($a0)`, and an empty function is just `jr $ra; nop`. Getting
the short ones wrong lost 424 call targets, one called from 866 sites.
"""

import os
import struct
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

from ps2decomp.analysis import ImageAnalyzer

BASE = 0x00100000
JR_RA = 0x03E00008
NOP = 0
LW_V0_8_A0 = (0x23 << 26) | (4 << 21) | (2 << 16) | 8
J_ELSEWHERE = (2 << 26) | ((BASE + 0x100) >> 2)
JAL = (3 << 26) | ((BASE + 0x100) >> 2)
B_FORWARD = 0x10000004         # beq $zero, $zero, +4


def analyzer(words):
    words = list(words) + [NOP] * 64
    return ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)


class TestLooksLikeCode(unittest.TestCase):
    def test_getter_with_its_body_in_the_delay_slot(self):
        self.assertTrue(analyzer([JR_RA, LW_V0_8_A0])._looks_like_code(BASE))

    def test_empty_function_is_accepted_only_as_a_call_target(self):
        a = analyzer([JR_RA, NOP])
        self.assertTrue(a._looks_like_code(BASE, called=True))
        self.assertFalse(a._looks_like_code(BASE))

    def test_thunk_is_accepted_as_a_call_target(self):
        self.assertTrue(analyzer([J_ELSEWHERE, NOP])._looks_like_code(BASE, called=True))

    def test_zeroes_are_not_code(self):
        self.assertFalse(analyzer([NOP] * 8)._looks_like_code(BASE, called=True))

    def test_empty_delay_slot_does_not_count_as_padding(self):
        """`jal; nop; b; ...` is real code; counting its nop delay slot as padding
        tipped 37 pointer-table entries below the threshold."""
        self.assertTrue(analyzer([JAL, NOP, B_FORWARD, NOP])._looks_like_code(BASE))


class TestSwitches(unittest.TestCase):
    """A switch's cases belong to its function, not to functions of their own."""

    # switch (a0) { case 0: ...; case 1: ...; }, its table at BASE + 0x100.
    CODE = [
        0x2C810002,     # 00 sltiu $at, $a0, 2
        0x1020000A,     # 04 beq $at, $zero, 0x30
        NOP,            # 08
        0x3C030010,     # 0C lui $v1, 0x0010
        0x00042080,     # 10 sll $a0, $a0, 2
        0x24630100,     # 14 addiu $v1, $v1, 0x0100
        0x00832021,     # 18 addu $a0, $a0, $v1
        0x8C820000,     # 1C lw $v0, 0($a0)
        0x00400008,     # 20 jr $v0
        NOP,            # 24
        0x24420001,     # 28 case 0: addiu $v0, $v0, 1
        JR_RA, NOP,     # 2C
        0x24420002,     # 34 case 1: addiu $v0, $v0, 2
        JR_RA, NOP,     # 38
    ]

    def image(self):
        words = self.CODE + [NOP] * (0x40 - len(self.CODE))
        words += [BASE + 0x28, BASE + 0x34] + [NOP] * 32
        return ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)

    def test_the_table_is_read_from_the_code_before_the_jump(self):
        self.assertEqual(self.image().jump_table(BASE + 0x20, 2), [BASE + 0x28, BASE + 0x34])

    def test_the_low_half_may_be_in_the_load(self):
        # lui $v1, 0x0010; addu $v1, $v1, $a0; lw $v1, 0x0100($v1); jr $v1
        code = list(self.CODE)
        code[3:9] = [0x00042080, 0x3C030010, 0x00641821, NOP, 0x8C630100, 0x00600008]
        words = code + [NOP] * (0x40 - len(code)) + [BASE + 0x28, BASE + 0x34] + [NOP] * 32
        a = ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)
        self.assertEqual(a.jump_table(BASE + 0x20, 3), [BASE + 0x28, BASE + 0x34])

    def test_the_table_may_be_summed_into_another_register(self):
        # CodeWarrior: lui $v0, 0x0010; addiu $v1, $v0, 0x0100; sll $v0, $a0, 2;
        # addu $v0, $v0, $v1; lw $v0, 0($v0); jr $v0
        code = list(self.CODE)
        code[3:9] = [0x3C020010, 0x24430100, 0x00041080, 0x00431021, 0x8C420000, 0x00400008]
        words = code + [NOP] * (0x40 - len(code)) + [BASE + 0x28, BASE + 0x34] + [NOP] * 32
        a = ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)
        self.assertEqual(a.jump_table(BASE + 0x20, 2), [BASE + 0x28, BASE + 0x34])

    def test_the_table_may_be_in_another_section(self):
        # The table in .rodata, apart from the code (Armored Core 2's): lui $v1, 0x0050.
        code = list(self.CODE)
        code[3] = 0x3C030050
        words = code + [NOP] * (0x40 - len(code))
        a = ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)
        self.assertIsNone(a.jump_table(BASE + 0x20, 2))
        a.sections = [(struct.pack("<2I", BASE + 0x28, BASE + 0x34), 0x00500100)]
        self.assertEqual(a.jump_table(BASE + 0x20, 2), [BASE + 0x28, BASE + 0x34])

    def test_the_bound_tests_the_case_number(self):
        # Another sltiu on the way back, in the branch's delay slot (Armored Core 2's
        # 0x001AE5F8: sltiu $a2, $v0, 1), is not the bound.
        code = list(self.CODE)
        code[2] = 0x2C460001
        words = code + [NOP] * (0x40 - len(code)) + [BASE + 0x28, BASE + 0x34] + [NOP] * 32
        a = ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)
        self.assertEqual(a.jump_table(BASE + 0x20, 2), [BASE + 0x28, BASE + 0x34])

    def test_hoisted_sll_ignores_delay_slot_sltiu(self):
        # Armored Core 2's 0x0022631C: GCC hoists `sll $t3, $t4, 2` above the bound
        # and schedules an unrelated `sltiu $t0, $v1, 1` in the `beq`'s delay slot,
        # with another `sll $v0, $v0, 2` writing the table-base register in between.
        code = [
            0x000C5880,     # 00 sll $t3, $t4, 2
            0x00021080,     # 04 sll $v0, $v0, 2 (table-base reg, not case index)
            0x2D820002,     # 08 sltiu $v0, $t4, 2
            0x1040000D,     # 0C beq $v0, $zero, 0x44
            0x2C680001,     # 10 sltiu $t0, $v1, 1 (delay slot, unguarded)
            0x3C020010,     # 14 lui $v0, 0x0010
            0x24420100,     # 18 addiu $v0, $v0, 0x0100
            0x01621021,     # 1C addu $v0, $t3, $v0
            0x8C430000,     # 20 lw $v1, 0($v0)
            0x00600008,     # 24 jr $v1
            NOP,            # 28
            0x24420001,     # 2C case 0
            JR_RA, NOP,     # 30
            0x24420002,     # 38 case 1
            JR_RA, NOP,     # 3C
            JR_RA, NOP,     # 44 default
        ]
        words = code + [NOP] * (0x40 - len(code)) + [BASE + 0x2C, BASE + 0x38] + [NOP] * 32
        a = ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)
        self.assertEqual(a.jump_table(BASE + 0x24, 3), [BASE + 0x2C, BASE + 0x38])
        a.run()
        self.assertEqual(sorted(a.functions), [BASE])
        self.assertEqual(a.functions[BASE].end, BASE + 0x4C)

    def test_unguarded_sltiu_is_not_the_bound(self):
        # An sltiu whose result is not tested by a branch cannot bound the table.
        code = list(self.CODE)
        code[1] = NOP       # remove `beq $at, $zero, 0x30`
        words = code + [NOP] * (0x40 - len(code)) + [BASE + 0x28, BASE + 0x34] + [NOP] * 32
        a = ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)
        self.assertIsNone(a.jump_table(BASE + 0x20, 2))

    def test_the_bound_may_be_in_a_branch_to_the_block(self):
        # Nothing falls into the jump's block: it is reached by a bne whose delay slot
        # bounds the case (Armored Core 2's 0x001A88EC). A call between stops a plain walk.
        code = [
            0x14A00005,     # 00 bne $a1, $zero, 0x18
            0x2C810002,     # 04 sltiu $at, $a0, 2
            0x0C04000E,     # 08 jal 0x38
            NOP,            # 0C
            0x1000000D,     # 10 b 0x48
            NOP,            # 14
            0x1020000B,     # 18 beq $at, $zero, 0x48
            0x3C030010,     # 1C lui $v1, 0x0010
            0x00042080,     # 20 sll $a0, $a0, 2
            0x24630100,     # 24 addiu $v1, $v1, 0x0100
            0x00832021,     # 28 addu $a0, $a0, $v1
            0x8C820000,     # 2C lw $v0, 0($a0)
            0x00400008,     # 30 jr $v0
            NOP,            # 34
            JR_RA, NOP,     # 38 case 0
            JR_RA, NOP,     # 40 case 1
            JR_RA, NOP,     # 48 default
        ]
        words = code + [NOP] * (0x40 - len(code)) + [BASE + 0x38, BASE + 0x40] + [NOP] * 32
        a = ImageAnalyzer(struct.pack("<%dI" % len(words), *words), BASE, BASE)
        self.assertEqual(a.jump_table(BASE + 0x30, 2), [BASE + 0x38, BASE + 0x40])

    def test_cases_are_labels_of_the_switch(self):
        a = self.image()
        a.run()
        self.assertEqual(sorted(a.functions), [BASE])
        self.assertEqual(a.functions[BASE].end, BASE + 0x40)



class TestScheduledEntry(unittest.TestCase):
    """An instruction scheduled above the frame setup belongs to the function.

        f:  jr $ra; nop
        g:  lui $v0, 0x21; addiu $sp, $sp, -0x10; lw $v1, 0($v0); ...; jr $ra
    """

    LUI_V0 = (0x0F << 26) | (2 << 16) | 0x21
    ADDIU_SP = (0x09 << 26) | (29 << 21) | (29 << 16) | 0xFFF0
    ADDIU_SP_BACK = (0x09 << 26) | (29 << 21) | (29 << 16) | 0x10
    LW_V1_V0 = (0x23 << 26) | (2 << 21) | (3 << 16)

    def run_on(self, words):
        a = analyzer(words)
        a.run()
        return sorted(a.functions)

    def test_the_function_starts_at_the_scheduled_instruction(self):
        words = [JR_RA, NOP, self.LUI_V0, self.ADDIU_SP, self.LW_V1_V0, JR_RA,
                 self.ADDIU_SP_BACK]
        self.assertIn(BASE + 8, self.run_on(words))
        self.assertNotIn(BASE + 12, self.run_on(words))

    def test_padding_may_come_between(self):
        words = [JR_RA, NOP, NOP, self.LUI_V0, self.ADDIU_SP, self.LW_V1_V0, JR_RA,
                 self.ADDIU_SP_BACK]
        self.assertIn(BASE + 12, self.run_on(words))
        self.assertNotIn(BASE + 16, self.run_on(words))

    def test_five_scheduled_instructions(self):
        # 0x001ADF00: sll, lui, addu, sll, sll, then the frame setup.
        SLL_V0 = (2 << 11) | (4 << 16) | (1 << 6)
        words = [JR_RA, NOP] + [SLL_V0] * 4 + [self.LUI_V0, self.ADDIU_SP, self.LW_V1_V0,
                                               JR_RA, self.ADDIU_SP_BACK]
        self.assertIn(BASE + 8, self.run_on(words))
        self.assertNotIn(BASE + 28, self.run_on(words))

    def test_a_branch_before_the_setup_is_not_taken_in(self):
        words = [JR_RA, NOP, B_FORWARD, self.ADDIU_SP, self.LW_V1_V0, JR_RA,
                 self.ADDIU_SP_BACK]
        self.assertNotIn(BASE + 8, self.run_on(words))

    def test_prologue_in_entry_conditional_branch_delay_slot(self):
        # Armored Core 2's 0x001FE1D8: GCC schedules `addiu $sp, $sp, -N` into
        # the delay slot of an entry-block forward conditional branch so both
        # paths open the frame and share the epilogue.
        BEQ_V0_ZERO_FWD = (0x04 << 26) | (2 << 21) | (0 << 16) | 3  # to shared epilogue
        LW_V0_GP = (0x23 << 26) | (28 << 21) | (2 << 16) | 0xC100
        words = [
            JR_RA, NOP,                                       # 00..04 previous function
            LW_V0_GP, BEQ_V0_ZERO_FWD, self.ADDIU_SP,         # 08..10 entry + beq + delay-slot prologue
            self.LW_V1_V0,                                    # 14 fall-through path
            JR_RA, self.ADDIU_SP_BACK,                        # 18..1C shared epilogue (branch target)
        ]
        a = analyzer(words)
        a.run()
        self.assertIn(BASE + 8, a.functions)
        self.assertNotIn(BASE + 16, a.functions)
        self.assertEqual(a.functions[BASE + 8].end, BASE + 0x20)

    def test_prologue_in_branch_likely_or_backward_branch_is_not_taken_in(self):
        BEQL_V0_ZERO_FWD = (0x14 << 26) | (2 << 21) | (0 << 16) | 3
        BEQ_V0_ZERO_BACK = (0x04 << 26) | (2 << 21) | (0 << 16) | 0xFFFE
        LW_V0_GP = (0x23 << 26) | (28 << 21) | (2 << 16) | 0xC100
        for branch in (BEQL_V0_ZERO_FWD, BEQ_V0_ZERO_BACK):
            words = [
                JR_RA, NOP,
                LW_V0_GP, branch, self.ADDIU_SP,
                self.LW_V1_V0,
                JR_RA, self.ADDIU_SP_BACK,
            ]
            self.assertNotIn(BASE + 8, self.run_on(words))


if __name__ == "__main__":
    unittest.main()
