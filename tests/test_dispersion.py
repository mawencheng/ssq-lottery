# -*- coding: utf-8 -*-
"""注间分散度约束测试：重合上限 / 蓝球唯一 / 降级 / 注数 1 与 3 / 池子不足。"""
import unittest
from dataclasses import replace

import ssq_last_last as app
from ssq.config import Config, ConfigError
from ssq.generator import build_context, generate

DRAWS = app.history_draws[-400:]


def _ctx(cfg):
    return build_context(DRAWS, cfg)


class TestConfig(unittest.TestCase):
    def test_defaults_off(self):
        cfg = Config()
        self.assertIsNone(cfg.ticket_overlap_max)
        self.assertFalse(cfg.unique_blue)

    def test_range_validation(self):
        for bad in (-1, 7):
            with self.assertRaises(ConfigError):
                Config(ticket_overlap_max=bad).validate()
        Config(ticket_overlap_max=0).validate()
        Config(ticket_overlap_max=6).validate()


class TestDispersion(unittest.TestCase):
    def test_overlap_limit_respected(self):
        cfg = replace(app.config_from_globals(), seed=11, ticket_overlap_max=1)
        res = generate(cfg, _ctx(cfg), k=3)
        self.assertEqual(len(res.tickets), 3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertLessEqual(len(set(res.tickets[i]) & set(res.tickets[j])), 1)
        self.assertFalse(res.dispersion_relaxed)

    def test_unique_blue(self):
        cfg = replace(app.config_from_globals(), seed=12, unique_blue=True)
        res = generate(cfg, _ctx(cfg), k=3)
        self.assertEqual(len(res.tickets), 3)
        self.assertEqual(len(set(res.blues)), 3)

    def test_both_constraints(self):
        cfg = replace(app.config_from_globals(), seed=13,
                      ticket_overlap_max=1, unique_blue=True)
        res = generate(cfg, _ctx(cfg), k=3)
        self.assertEqual(len(res.tickets), 3)
        self.assertEqual(len(set(res.blues)), 3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertLessEqual(len(set(res.tickets[i]) & set(res.tickets[j])), 1)

    def test_single_ticket_unaffected(self):
        cfg = replace(app.config_from_globals(), seed=14,
                      ticket_overlap_max=0, unique_blue=True)
        res = generate(cfg, _ctx(cfg), k=1)
        self.assertEqual(len(res.tickets), 1)
        self.assertEqual(res.dispersion_rejected, 0)

    def test_reproducible(self):
        cfg = replace(app.config_from_globals(), seed=15,
                      ticket_overlap_max=1, unique_blue=True)
        a = generate(cfg, _ctx(cfg), k=3)
        b = generate(cfg, _ctx(cfg), k=3)
        self.assertEqual(a.tickets, b.tickets)
        self.assertEqual(a.blues, b.blues)


class TestDegrade(unittest.TestCase):
    def test_blue_pool_shortage(self):
        """可选蓝球少于注数：蓝球唯一自动关闭，仍出满 3 注。"""
        cfg = replace(app.config_from_globals(), seed=21, unique_blue=True,
                      blue_min=1, blue_max=2)
        res = generate(cfg, _ctx(cfg), k=3)
        self.assertEqual(len(res.tickets), 3)
        self.assertTrue(res.dispersion_relaxed)
        self.assertTrue(any("蓝球唯一" in w for w in res.warnings))

    def test_impossible_overlap_disabled(self):
        """6 注 × 6 个号 = 36 > 33，overlap=0 不可能，应提前关闭而非死循环。"""
        cfg = replace(app.config_from_globals(), seed=22, ticket_overlap_max=0)
        res = generate(cfg, _ctx(cfg), k=6)
        self.assertEqual(len(res.tickets), 6)
        self.assertTrue(res.dispersion_relaxed)
        self.assertTrue(any("不可行" in w for w in res.warnings))

    def test_retry_budget_degrade(self):
        """预算耗尽时降级为不限制，保证出满注数。"""
        cfg = replace(app.config_from_globals(), seed=23, ticket_overlap_max=0,
                      max_try_times=2000)
        res = generate(cfg, _ctx(cfg), k=3)
        self.assertEqual(len(res.tickets), 3)

    def test_budget_exhausted_no_hang(self):
        """尝试预算很小：不死循环，返回不足注数并标记 exhausted。"""
        cfg = replace(app.config_from_globals(), seed=24, ticket_overlap_max=0,
                      max_try_times=2)
        res = generate(cfg, _ctx(cfg), k=3)
        self.assertLessEqual(len(res.tickets), 3)
        self.assertTrue(res.exhausted)


class TestScoredPath(unittest.TestCase):
    """大众度软排序路径（主程序实际走这条）也要遵守分散约束。"""

    class _Scorer:
        def score(self, red):
            return float(sum(red)), []

    def test_scored_path_respects_dispersion(self):
        cfg = replace(app.config_from_globals(), seed=41, ticket_overlap_max=1,
                      unique_blue=True, candidate_pool_size=200)
        res = generate(cfg, _ctx(cfg), k=3, scorer=self._Scorer())
        self.assertEqual(len(res.tickets), 3)
        self.assertEqual(len(set(res.blues)), 3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertLessEqual(len(set(res.tickets[i]) & set(res.tickets[j])), 1)


class TestDefaultUnchanged(unittest.TestCase):
    def test_off_matches_no_dispersion(self):
        """默认关闭时不应产生任何分散拒绝，且与旧行为同注。"""
        cfg = replace(app.config_from_globals(), seed=31)
        res = generate(cfg, _ctx(cfg), k=3)
        self.assertEqual(res.dispersion_rejected, 0)
        self.assertFalse(res.dispersion_relaxed)
        self.assertEqual(len(res.tickets), 3)


if __name__ == "__main__":
    unittest.main()
