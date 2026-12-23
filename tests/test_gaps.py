"""Recovering functions the call-graph analysis cannot reach."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ps2decomp import gaps  # noqa: E402

JR_RA, NOP = 0x03E00008, 0


def code(*words):
    return struct.pack("<%dI" % len(words), *words)


def j(target):
    return (2 << 26) | ((target >> 2) & 0x3FFFFFF)


class TestExtent(unittest.TestCase):
    def test_a_function_ends_at_its_return(self):
        self.assertEqual(gaps.function_extent(code(NOP, JR_RA, NOP, 0xDEADBEEF), 0x1000, 0x1000), 12)

    def test_a_branch_past_a_return_extends_the_function(self):
        b_forward_3 = (4 << 26) | 3          # beq $zero, $zero: to the second return
        words = code(b_forward_3, NOP, JR_RA, NOP, JR_RA, NOP)
        self.assertEqual(gaps.function_extent(words, 0x1000, 0x1000), 24)

    def test_a_tail_jump_ends_a_function(self):
        self.assertEqual(gaps.function_extent(code(NOP, j(0x8000), NOP, 0xDEADBEEF), 0x1000, 0x1000), 12)

    def test_a_jump_inside_the_function_does_not(self):
        words = code(j(0x100C), NOP, NOP, JR_RA, NOP)
        self.assertEqual(gaps.function_extent(words, 0x1000, 0x1000), 20)

    def test_no_exit_before_the_limit_is_an_error(self):
        with self.assertRaises(ValueError):
            gaps.function_extent(code(NOP, NOP, JR_RA, NOP), 0x1000, 0x1000, limit=0x1008)


class TestRecover(unittest.TestCase):
    def test_a_pointed_to_function_in_a_gap_is_recovered(self):
        # known: [0x1000, 0x1008); gap function at 0x1010; a pointer to it in data.
        image = code(JR_RA, NOP, NOP, NOP, NOP, JR_RA, NOP, 0x1010)
        found = gaps.recover(image, 0x1000, [(0x1000, 0x1008)])
        self.assertIn((0x1010, 0x101C, "pointer"), found)

    def test_stubs_laid_end_to_end_are_each_recovered(self):
        # known: [0x1000, 0x1008); three tail-jump stubs after it, none referenced.
        image = code(JR_RA, NOP, NOP, j(0x8000), NOP, j(0x8000), NOP, j(0x8000), NOP)
        found = gaps.recover(image, 0x1000, [(0x1000, 0x1008)])
        self.assertEqual([(s, e) for s, e, _ev in found],
                         [(0x100C, 0x1014), (0x1014, 0x101C), (0x101C, 0x1024)])

    def test_an_entry_after_a_tail_jump_inside_a_function_is_found(self):
        # One "function" [0x1000, 0x1018): a stub that j's on, padding, then a
        # frame opened at 0x100C (addiu $sp, $sp, -16) that a pointer names.
        prologue = 0x27BDFFF0
        image = code(j(0x8000), NOP, NOP, prologue, JR_RA, NOP)
        is_prologue = lambda a: a == 0x100C
        self.assertEqual(gaps.entries_inside(image, 0x1000, [(0x1000, 0x1018)], {0x100C}, is_prologue),
                         [(0x1000, 0x100C)])

    def test_a_case_that_opens_no_frame_is_not_an_entry(self):
        image = code(j(0x8000), NOP, NOP, NOP, JR_RA, NOP)
        self.assertEqual(gaps.entries_inside(image, 0x1000, [(0x1000, 0x1018)], {0x100C}, lambda a: False), [])

    def test_an_adjacent_epilogue_of_another_frame_is_not_a_function(self):
        # known: [0x1000, 0x1008); after it, code that reloads $ra (ld $ra, 0($sp))
        # it never saved, and returns: another function's out-of-line tail.
        ld_ra = (0x37 << 26) | (29 << 21) | (31 << 16)
        image = code(JR_RA, NOP, ld_ra, JR_RA, NOP)
        self.assertEqual(gaps.recover(image, 0x1000, [(0x1000, 0x1008)]), [])
        # Named by a pointer, it is kept: the weak evidence alone is refused.
        self.assertIn((0x1008, 0x1014, "pointer"),
                      gaps.recover(image + code(0x1008), 0x1000, [(0x1000, 0x1008)]))

    def test_a_function_goes_on_past_a_branch_over_an_address(self):
        b = lambda words: (4 << 26) | (words & 0xFFFF)      # beq $zero, $zero
        over = [b(4), NOP, b(4), NOP, NOP, NOP, NOP, JR_RA, NOP]           # 0x1000: b 0x1014; 0x1008: b 0x101C
        self.assertTrue(gaps.goes_on_at(over, 0x1000, 0x1000, 0x1010, 0x1024))
        self.assertTrue(gaps.goes_on_at(over, 0x1000, 0x1000, 0x1010, 0x1024, called=False))
        self.assertFalse(gaps.goes_on_at(over, 0x1000, 0x1000, 0x1010, 0x1014, called=False))   # the next function is nearer

    def test_a_delay_slot_is_inside_its_function(self):
        self.assertTrue(gaps.goes_on_at([NOP, (4 << 26) | 0xFFFE, NOP, JR_RA, NOP], 0x1000, 0x1000, 0x1008, 0x1014, called=False))

    def test_a_function_after_a_return_is_its_own(self):
        words = [NOP, JR_RA, NOP, 1 << 16, JR_RA, NOP]
        self.assertFalse(gaps.goes_on_at(words, 0x1000, 0x1000, 0x100C, 0x1018))
        self.assertFalse(gaps.goes_on_at(words, 0x1000, 0x1000, 0x100C, 0x1018, called=False))

    def test_only_a_called_address_is_inside_where_nothing_has_ended(self):
        words = [NOP, 1 << 16, 1 << 16, JR_RA, NOP]
        self.assertTrue(gaps.goes_on_at(words, 0x1000, 0x1000, 0x1008, 0x1014))
        self.assertFalse(gaps.goes_on_at(words, 0x1000, 0x1000, 0x1008, 0x1014, called=False))

    def test_whether_the_code_before_an_address_has_ended(self):
        # What another overlay's address looks like in this one: code runs into it.
        import struct as st
        words = lambda *w: st.unpack("<%dI" % len(w), code(*w))
        addiu = 0x24040041
        self.assertTrue(gaps.ended_before(words(addiu, JR_RA, addiu, NOP, NOP, addiu), 0x1000, 0x1014))
        self.assertTrue(gaps.ended_before(words(addiu, JR_RA, NOP, addiu), 0x1000, 0x100C))
        self.assertTrue(gaps.ended_before(words(addiu, addiu), 0x1000, 0x1000))
        self.assertFalse(gaps.ended_before(words(JR_RA, NOP, addiu, addiu, addiu), 0x1000, 0x1010))
        self.assertFalse(gaps.ended_before(words(addiu, addiu, NOP, addiu), 0x1000, 0x100C))

    def test_nothing_is_recovered_inside_a_known_function(self):
        image = code(NOP, NOP, JR_RA, NOP, 0x1004)
        self.assertEqual(gaps.recover(image, 0x1000, [(0x1000, 0x1010)]), [])


if __name__ == "__main__":
    unittest.main()
