# -*- coding: utf-8 -*-
"""冷热配额边界测试：冷池为空、历史不足、0 注场景、配额区间。"""
import os
import unittest
from dataclasses import replace

from ssq.config import Config, ConfigError, Quota
from ssq.data import load_draws_csv
from ssq.generator import build_context, generate
from ssq.backtest import run_backtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAWS = load_draws_csv(os.path.join(ROOT, "draws.csv"))
HARD = dict(min_hot=3, max_hot=3, min_warm=2, max_warm=2,
            min_cold=1, max_cold=1, quota=Quota(3, 2, 1))


def cold_empty_draws():
    """构造 9 期：最后 8 期覆盖全部 33 个红球 → 冷池为空。"""
    chunks = [
        [1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18],
        [19, 20, 21, 22, 23, 24], [25, 26, 27, 28, 29, 30], [31, 32, 33, 1, 2, 3],
        [4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15],
    ]
    first = ((16, 17, 18, 19, 20, 21), 1)
    return [first] + [(tuple(sorted(c)), (i % 16) + 1) for i, c in enumerate(chunks)]


class TestColdPoolEmpty(unittest.TestCase):
    def setUp(self):
        self.draws = cold_empty_draws()
        self.cfg = Config(seed=7, window_period=43, miss_cap=43).resolve()
        self.ctx = build_context(self.draws, self.cfg)
        self.assertEqual(self.ctx.profile.cold, ())
        self.assertEqual(len(self.ctx.profile.hot) + len(self.ctx.profile.warm), 33)

    def test_hard_quota_relaxes_to_feasible(self):
        cfg = replace(self.cfg, **HARD)
        res = generate(cfg, self.ctx, k=3)
        self.assertEqual(len(res.tickets), 3)
        self.assertTrue(res.hwc_relaxed)
        self.assertTrue(any("放宽为" in w for w in res.warnings))
        self.assertEqual({self.ctx.profile.composition(r) for r in res.tickets}, {(3, 3, 0)})

    def test_range_quota_stays_feasible(self):
        res = generate(self.cfg, self.ctx, k=5)
        self.assertEqual(len(res.tickets), 5)
        self.assertFalse(res.hwc_relaxed)
        for red in res.tickets:
            h, w, c = self.ctx.profile.composition(red)
            self.assertTrue(self.cfg.min_hot <= h <= self.cfg.max_hot)
            self.assertTrue(self.cfg.min_warm <= w <= self.cfg.max_warm)
            self.assertTrue(self.cfg.min_cold <= c <= self.cfg.max_cold)

    def test_real_data_cold_empty_periods_no_zero(self):
        for end, start in ((1038, 1036), (1233, 1232)):
            rep = run_backtest(DRAWS[:end], self.cfg, k=3, start=start)
            self.assertEqual(rep.tickets_total, 3 * rep.periods,
                             f"index {start} 仍有 0 注：{rep.warnings}")
            self.assertEqual(rep.relaxed_periods, 0)


class TestBoundaries(unittest.TestCase):
    def test_short_history(self):
        cfg = Config(seed=1, window_period=43)
        rep = run_backtest(DRAWS[:5], cfg, k=1, start=1)
        self.assertEqual(rep.periods, 4)
        self.assertGreater(rep.tickets_total, 0)

    def test_empty_history_context_and_generate(self):
        cfg = Config(seed=1)
        ctx = build_context([], cfg)
        self.assertEqual(ctx.last_red, ())
        res = generate(cfg, ctx, k=2)
        self.assertEqual(len(res.tickets), 2)

    def test_zero_ticket_scenario(self):
        cfg = Config(seed=1, min_sum=200, max_sum=200, max_try_times=50)
        rep = run_backtest(DRAWS[:20], cfg, k=2, start=10)
        self.assertEqual(rep.tickets_total, 0)
        self.assertEqual(rep.periods, 10)
        self.assertTrue(rep.warnings)

    def test_impossible_bounds_rejected(self):
        cfg = Config(min_hot=4, max_hot=4, min_warm=2, max_warm=2,
                     min_cold=1, max_cold=1)
        with self.assertRaises(ConfigError) as e:
            cfg.validate()
        self.assertIn(e.exception.code, ("HWC_MIN_SUM", "QUOTA_MISMATCH"))


if __name__ == "__main__":
    unittest.main()
