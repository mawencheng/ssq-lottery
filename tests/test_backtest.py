# -*- coding: utf-8 -*-
"""回测层单元测试：超几何基线、无数据泄漏、同注数基线、CSV 落盘。"""
import csv
import os
import tempfile
import unittest

from ssq import backtest
from ssq.config import Config
from ssq.data import load_draws_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAWS = load_draws_csv(os.path.join(ROOT, "draws.csv"))[:40]


class TestHypergeom(unittest.TestCase):
    def test_pmf_values(self):
        pmf = backtest.hypergeom_pmf()
        self.assertAlmostEqual(sum(pmf.values()), 1.0, places=9)
        self.assertAlmostEqual(pmf[0], 0.267261, places=6)
        self.assertAlmostEqual(pmf[1], 0.437337, places=6)
        self.assertAlmostEqual(pmf[2], 0.237683, places=6)
        self.assertAlmostEqual(pmf[3], 0.052818, places=6)
        self.assertAlmostEqual(pmf[4], 0.004754, places=6)

    def test_mean(self):
        pmf = backtest.hypergeom_pmf()
        mean = sum(h * p for h, p in pmf.items())
        self.assertAlmostEqual(mean, 6 * 6 / 33, places=9)


class TestNoLeakage(unittest.TestCase):
    def test_only_past_data_used(self):
        seen = []
        orig = backtest.build_context

        def spy(draws, cfg):
            seen.append(len(draws))
            return orig(draws, cfg)

        backtest.build_context = spy
        try:
            rep = backtest.run_backtest(DRAWS[:20], Config(seed=1), k=1, start=5, seed=7)
        finally:
            backtest.build_context = orig
        self.assertEqual(rep.periods, 15)
        self.assertEqual(seen, list(range(5, 20)))
        self.assertEqual([p.index for p in rep.per_period], list(range(5, 20)))


class TestReportAndBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = backtest.run_backtest(DRAWS, Config(seed=1), k=2, start=10, seed=20241214)
        cls.base = backtest.run_random_baseline(
            DRAWS, k=2, start=10, seed=20241214,
            counts=[len(p.hits) for p in cls.gen.per_period])

    def test_same_ticket_count(self):
        self.assertEqual(self.gen.tickets_total, self.base.tickets_total)
        self.assertEqual(self.gen.periods, self.base.periods)

    def test_fields_consistent(self):
        n = sum(len(p.hits) for p in self.gen.per_period)
        self.assertEqual(n, self.gen.tickets_total)
        self.assertEqual(len([b for p in self.gen.per_period for b in p.blue_hits]), n)
        self.assertEqual(len([lv for p in self.gen.per_period for lv in p.levels]), n)
        self.assertAlmostEqual(sum(self.gen.hit_dist.values()), 1.0, places=9)
        self.assertEqual(sum(self.gen.level_counts.values()),
                         sum(1 for p in self.gen.per_period for lv in p.levels if lv > 0))

    def test_blue_rate_near_uniform(self):
        # 样本小，只做量级检查：蓝球命中率不应离谱
        self.assertTrue(0.0 <= self.gen.blue_hit_rate <= 0.3)
        self.assertEqual(self.gen.blue_expected_rate, 1 / 16)

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = backtest.write_periods_csv(
                self.gen, os.path.join(d, "periods.csv"),
                [f"P{i}" for i in range(len(DRAWS))])
            p2 = backtest.write_summary_csv(
                self.gen, os.path.join(d, "summary.csv"), self.base)
            with open(p1, encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], list(backtest.PERIOD_FIELDS))
            self.assertEqual(len(rows) - 1, self.gen.periods)
            with open(p2, encoding="utf-8", newline="") as f:
                srows = {r[0]: r for r in csv.reader(f)}
            self.assertEqual(srows["metric"][0], "metric")
            for key in ("tickets_total", "red_mean_hits", "blue_hit_rate",
                        "prize_level_6_count", "win_rate"):
                self.assertIn(key, srows)
            self.assertEqual(int(srows["tickets_total"][1]), self.gen.tickets_total)
            self.assertEqual(int(srows["tickets_total"][2]), self.base.tickets_total)


if __name__ == "__main__":
    unittest.main()
