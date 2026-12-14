"""The native equivalence harness renders: its C++ is a %-format template, and a
stray `%` in it once failed a lift forty minutes in, after every verdict."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ps2decomp import equivalence  # noqa: E402


class TestHarness(unittest.TestCase):
    def test_the_driver_and_bodies_render(self):
        body = "void F_00100000(lifted::Context& c) { c.r[2] = 1; }"
        driver, bodies = equivalence.sources({0x00100000: (body, body, 0)})
        self.assertIn("P_00100000", driver)
        self.assertIn("S_00100000", driver)
        self.assertIn("% 9", driver)               # the small-value cases survive formatting
        self.assertEqual(len(bodies), 1)
        self.assertIn("void P_00100000", bodies[0])

    def test_shares_on_threads_keep_their_own_cases(self):
        """Every pair agrees with itself and a store's changed value is caught,
        while the shares run on threads at once (the case state is per thread)."""
        import tempfile

        from ps2decomp import cppcheck

        try:
            cppcheck.require_compiler()
        except cppcheck.CompilerUnavailable as exc:
            self.skipTest(str(exc))
        store = ("void F_%08X(lifted::Context& c) {"
                 " for (int i = 0; i < 64; ++i) generated::PortWrite(u32(c.r[4]) + 4 * i, c.r[5] + %d, 4); }")
        pairs = {0x00100000 + 0x100 * n: (store % (0x00100000 + 0x100 * n, 0),
                                          store % (0x00100000 + 0x100 * n, n == 37), 0)
                 for n in range(64)}
        with tempfile.TemporaryDirectory() as work:
            outcome = equivalence.check(pairs, work, cases=200)
        self.assertIsNotNone(outcome.pop(0x00100000 + 0x100 * 37))
        self.assertEqual(set(outcome.values()), {None})


if __name__ == "__main__":
    unittest.main()
