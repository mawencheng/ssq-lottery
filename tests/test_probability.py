#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""概率与期望的核心测试。

最重要的是 test_any_two_tickets_identical：任意两注的六个奖级概率完全相同。
运行：python3 -m unittest discover -s tests -v   （或 python3 tests/test_probability.py）
"""
import os
import random
import sys
import unittest
from fractions import Fraction
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ssq.probability import (FIXED_PRIZES, LEVEL_WAYS, PRIZE_PROB, TOTAL,  # noqa: E402
                             fixed_return_fraction, prize_level,
                             ticket_probabilities, total_win_fraction,
                             validate_ticket)
from ssq.ev import (TICKET_COST, compute_ev, floating_estimates,  # noqa: E402
                    load_prize_stats)


class TestExactProbability(unittest.TestCase):
    def test_total_space(self):
        self.assertEqual(TOTAL, 17_721_088)
        self.assertEqual(TOTAL, comb(33, 6) * 16)
        # 所有 (红命中, 蓝命中) 组合数之和 == 样本空间
        s = sum(comb(6, r) * comb(27, 6 - r) * (1 if b else 15)
                for r in range(7) for b in (True, False))
        self.assertEqual(s, TOTAL)

    def test_level_ways(self):
        self.assertEqual(LEVEL_WAYS[1], 1)
        self.assertEqual(LEVEL_WAYS[2], 15)
        self.assertEqual(LEVEL_WAYS[3], 162)
        self.assertEqual(LEVEL_WAYS[4], 7_695)
        self.assertEqual(LEVEL_WAYS[5], 137_475)
        self.assertEqual(LEVEL_WAYS[6], 1_043_640)
        self.assertEqual(sum(LEVEL_WAYS.values()), 1_188_988)

    def test_total_win_probability(self):
        self.assertEqual(total_win_fraction(), Fraction(1_188_988, 17_721_088))
        self.assertAlmostEqual(float(total_win_fraction()), 0.0670942, places=6)

    def test_any_two_tickets_identical(self):
        """核心断言：任意两注，六个奖级的概率完全相同。"""
        rng = random.Random(20241214)
        tables = []
        for _ in range(200):
            reds = tuple(sorted(rng.sample(range(1, 34), 6)))
            blue = rng.randint(1, 16)
            tables.append(ticket_probabilities(reds, blue))
        base = tables[0]
        self.assertEqual(set(base.keys()), {1, 2, 3, 4, 5, 6})
        for t in tables[1:]:
            self.assertEqual(t, base)
            for lv in range(1, 7):
                self.assertEqual(t[lv], PRIZE_PROB[lv])

    def test_probabilities_sum(self):
        s = sum(PRIZE_PROB.values())
        self.assertEqual(s, total_win_fraction())
        self.assertLess(s, Fraction(1, 1))

    def test_validation(self):
        with self.assertRaises(ValueError):
            validate_ticket((1, 2, 3, 4, 5), 7)
        with self.assertRaises(ValueError):
            validate_ticket((1, 2, 3, 4, 5, 5), 7)
        with self.assertRaises(ValueError):
            validate_ticket((1, 2, 3, 4, 5, 34), 7)
        with self.assertRaises(ValueError):
            validate_ticket((1, 2, 3, 4, 5, 6), 17)
        self.assertEqual(validate_ticket((6, 5, 4, 3, 2, 1), 7), ((1, 2, 3, 4, 5, 6), 7))


class TestPrizeLevel(unittest.TestCase):
    WIN = (1, 2, 3, 4, 5, 6)
    BLUE = 7

    def lv(self, reds, blue):
        return prize_level(reds, blue, self.WIN, self.BLUE)

    def test_levels(self):
        self.assertEqual(self.lv((1, 2, 3, 4, 5, 6), 7), 1, "6红+1蓝")
        self.assertEqual(self.lv((1, 2, 3, 4, 5, 6), 8), 2, "6红+0蓝")
        self.assertEqual(self.lv((1, 2, 3, 4, 5, 7), 7), 3, "5红+1蓝")
        self.assertEqual(self.lv((1, 2, 3, 4, 5, 7), 8), 4, "5红+0蓝")
        self.assertEqual(self.lv((1, 2, 3, 4, 7, 8), 7), 4, "4红+1蓝")
        self.assertEqual(self.lv((1, 2, 3, 4, 7, 8), 8), 5, "4红+0蓝")
        self.assertEqual(self.lv((1, 2, 3, 7, 8, 9), 7), 5, "3红+1蓝")
        self.assertEqual(self.lv((1, 2, 7, 8, 9, 10), 7), 6, "2红+1蓝")
        self.assertEqual(self.lv((1, 7, 8, 9, 10, 11), 7), 6, "1红+1蓝")
        self.assertEqual(self.lv((7, 8, 9, 10, 11, 12), 7), 6, "0红+1蓝")
        self.assertEqual(self.lv((1, 2, 3, 7, 8, 9), 8), 0, "3红+0蓝 不中奖")
        self.assertEqual(self.lv((7, 8, 9, 10, 11, 12), 8), 0, "0红+0蓝 不中奖")


class TestExpectedValue(unittest.TestCase):
    def test_fixed_return_exact(self):
        self.assertEqual(fixed_return_fraction(), Fraction(8_617_950, 17_721_088))
        self.assertAlmostEqual(float(fixed_return_fraction()), 0.4863, places=4)

    def test_ev_with_assumption(self):
        floating = floating_estimates({})   # 无历史 -> 全部假设
        self.assertTrue(all(v["source"] == "assume" for v in floating.values()))
        ev = compute_ev(floating)
        self.assertGreater(ev["ev"], 0)
        self.assertLess(ev["ev"], TICKET_COST)
        self.assertAlmostEqual(ev["loss"], TICKET_COST - ev["ev"], places=9)
        self.assertAlmostEqual(ev["return_rate"], ev["ev"] / TICKET_COST, places=9)
        self.assertEqual(ev["fixed_return"], float(fixed_return_fraction()))

    def test_ev_breakdown_sources(self):
        from ssq.ev import breakdown
        floating = floating_estimates({})
        rows = breakdown(floating)
        self.assertEqual([r["level"] for r in rows], [1, 2, 3, 4, 5, 6])
        for r in rows:
            if r["level"] in FIXED_PRIZES:
                self.assertEqual(r["source"], "fixed")
            else:
                self.assertEqual(r["source"], "assume")

    def test_load_prize_stats_filters_zero(self):
        import tempfile
        content = ("period,level,winners,prize\n"
                   "2026143,1,7,8309356\n"
                   "2026142,1,0,0\n"
                   "2026143,2,140,206834\n")
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                         encoding="utf-8") as f:
            f.write(content)
            path = f.name
        try:
            stats = load_prize_stats(path)
            self.assertEqual(stats[1]["n"], 1)
            self.assertAlmostEqual(stats[1]["mean"], 8_309_356)
            self.assertEqual(stats[2]["n"], 1)
            self.assertAlmostEqual(stats[2]["mean"], 206_834)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
