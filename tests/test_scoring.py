# -*- coding: utf-8 -*-
"""大众度打分与内置形态判定测试（技能不可用时也可复现）。"""
import unittest

from ssq.scoring import (PATTERN_MODE, builtin_pattern_hits, mass_components,
                         mass_score)


class TestBuiltinPatterns(unittest.TestCase):
    def test_consecutive(self):
        hits = builtin_pattern_hits([1, 2, 3, 10, 15, 20])
        consec = [h for h in hits if h["family"] == "consecutive"]
        self.assertEqual([h["params"]["length"] for h in consec], [3])

    def test_tail_group(self):
        hits = builtin_pattern_hits([7, 17, 27, 3, 12, 25])
        tail = [h for h in hits if h["family"] == "tail_group"]
        self.assertEqual(len(tail), 1)
        self.assertEqual(tail[0]["params"]["pairs"], 3)
        self.assertEqual(tail[0]["params"]["size"], 3)

    def test_arithmetic_progression(self):
        hits = builtin_pattern_hits([2, 4, 6, 19, 25, 31])
        aps = [h for h in hits if h["family"] == "ap3"]
        self.assertIn(2, [h["params"]["d"] for h in aps])

    def test_mass_components_shape(self):
        c = mass_components([1, 2, 3, 7, 17, 27], 8)
        self.assertAlmostEqual(c["consec"], 2 / 3, places=6)
        self.assertAlmostEqual(c["tail"], 1.0, places=6)
        self.assertAlmostEqual(c["ap"], 0.5, places=6)
        self.assertAlmostEqual(c["birth31"], 1.0, places=6)
        self.assertTrue(0.0 <= mass_score([1, 2, 3, 7, 17, 27], 8)[0] <= 1.0)

    def test_mode_explicit(self):
        self.assertIn(PATTERN_MODE, ("skill", "builtin"))


if __name__ == "__main__":
    unittest.main()
