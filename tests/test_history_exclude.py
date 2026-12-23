# -*- coding: utf-8 -*-
"""历史完整 6+1 排除（exclude_history_full）测试。"""
import unittest
from dataclasses import replace

import ssq_last_last as app
from ssq.config import Config
from ssq.generator import (_HistoryGuard, GenerationResult, build_context,
                           generate)
from ssq.metrics import count_zone  # noqa: F401  （保持与其它测试一致的导入风格）

DRAWS = app.history_draws[-600:]


class TestConfig(unittest.TestCase):
    def test_default_on(self):
        self.assertTrue(Config().exclude_history_full)
        self.assertTrue(app.config_from_globals().exclude_history_full)
        self.assertEqual(Config().generate_count, 2)

    def test_context_history_only_when_enabled(self):
        cfg = app.config_from_globals()
        self.assertEqual(len(build_context(DRAWS, cfg).history_full), len(DRAWS))
        off = replace(cfg, exclude_history_full=False)
        self.assertEqual(len(build_context(DRAWS, off).history_full), 0)
        hist = build_context(DRAWS, cfg).history_full
        last = tuple(int(x) for x in DRAWS[-1][0])
        self.assertIn((last, int(DRAWS[-1][1])), hist)


class TestGeneration(unittest.TestCase):
    def test_default_enabled_same_as_explicit_true(self):
        cfg = replace(app.config_from_globals(), seed=3)
        a = generate(cfg, build_context(DRAWS, cfg), k=2)
        b = generate(replace(cfg, exclude_history_full=True),
                     build_context(DRAWS, cfg), k=2)
        self.assertEqual(a.tickets, b.tickets)
        self.assertEqual(a.blues, b.blues)
        self.assertFalse(a.history_relaxed)

    def test_disabled_produces_no_rejection(self):
        cfg = replace(app.config_from_globals(), seed=3, exclude_history_full=False)
        res = generate(cfg, build_context(DRAWS, cfg), k=2)
        self.assertEqual(res.history_excluded, 0)
        self.assertFalse(res.history_relaxed)

    def test_generated_not_in_history(self):
        cfg = replace(app.config_from_globals(), exclude_history_full=True)
        ctx = build_context(DRAWS, cfg)
        hist = ctx.history_full
        for seed in range(10):
            res = generate(replace(cfg, seed=seed), ctx, k=3)
            self.assertEqual(len(res.tickets), 3)
            for red, blue in zip(res.tickets, res.blues):
                self.assertNotIn((tuple(red), int(blue)), hist)

    def test_same_red_different_blue_allowed(self):
        """蓝球固定为 5：历史里放 (同一红球, 6) 不应影响结果。"""
        base = replace(app.config_from_globals(), seed=7, blue_min=5, blue_max=5)
        plain = generate(base, build_context(DRAWS, base), k=1)
        red = tuple(plain.tickets[0])
        cfg = replace(base, exclude_history_full=True)
        ctx = replace(build_context(DRAWS, cfg),
                      history_full=frozenset({(red, 6)}))
        res = generate(cfg, ctx, k=1)
        self.assertEqual((tuple(res.tickets[0]), res.blues[0]), (red, 5))
        self.assertEqual(res.history_excluded, 0)

    def test_exact_full_match_excluded(self):
        """历史里放 (红, 5)，同样 seed 下该注必须被拒绝并换号。"""
        base = replace(app.config_from_globals(), seed=7, blue_min=5, blue_max=5)
        plain = generate(base, build_context(DRAWS, base), k=1)
        red = tuple(plain.tickets[0])
        cfg = replace(base, exclude_history_full=True)
        ctx = replace(build_context(DRAWS, cfg),
                      history_full=frozenset({(red, 5)}))
        res = generate(cfg, ctx, k=1)
        self.assertEqual(len(res.tickets), 1)
        self.assertNotEqual((tuple(res.tickets[0]), res.blues[0]), (red, 5))
        self.assertGreaterEqual(res.history_excluded, 1)

    def test_scored_path_respects_exclusion(self):
        class _Scorer:
            def score(self, red):
                return float(sum(red)), []

        base = replace(app.config_from_globals(), seed=11, blue_min=5, blue_max=5)
        plain = generate(base, build_context(DRAWS, base), k=1, scorer=_Scorer())
        red = tuple(plain.tickets[0])
        cfg = replace(base, exclude_history_full=True, candidate_pool_size=200)
        ctx = replace(build_context(DRAWS, cfg),
                      history_full=frozenset({(red, 5)}))
        res = generate(cfg, ctx, k=1, scorer=_Scorer())
        self.assertEqual(len(res.tickets), 1)
        self.assertNotEqual((tuple(res.tickets[0]), res.blues[0]), (red, 5))

    def test_empty_history_ok(self):
        cfg = replace(app.config_from_globals(), seed=1, exclude_history_full=True)
        ctx = replace(build_context(DRAWS, cfg), history_full=frozenset())
        res = generate(cfg, ctx, k=3)
        self.assertEqual(len(res.tickets), 3)
        self.assertEqual(res.history_excluded, 0)


class TestDegrade(unittest.TestCase):
    def test_budget_relaxes(self):
        cfg = replace(app.config_from_globals(), generate_count=1,
                      exclude_history_full=True)
        ctx = replace(build_context(DRAWS, cfg), history_full=frozenset({((1, 2, 3, 4, 5, 6), 5)}))
        res = GenerationResult(tickets=[])
        guard = _HistoryGuard(cfg, ctx, res)
        for _ in range(guard.budget):
            guard.note_reject()
        self.assertFalse(guard.active)
        self.assertTrue(res.history_relaxed)
        self.assertEqual(res.history_excluded, guard.budget)


class TestWalkForwardNoLeak(unittest.TestCase):
    def test_context_uses_prefix_only(self):
        cfg = replace(app.config_from_globals(), exclude_history_full=True)
        t = len(DRAWS) - 5
        ctx = build_context(DRAWS[:t], cfg)
        prefix = {(tuple(int(x) for x in r), int(b)) for r, b in DRAWS[:t]}
        self.assertEqual(ctx.history_full, frozenset(prefix))
        for r, b in DRAWS[t:]:
            self.assertNotIn((tuple(int(x) for x in r), int(b)), ctx.history_full)

    def test_backtest_does_not_use_future(self):
        cfg = replace(app.config_from_globals(), exclude_history_full=True,
                      max_try_times=20000)
        from ssq.backtest import run_backtest
        rep = run_backtest(app.history_draws, cfg, k=1, start=len(app.history_draws) - 8, seed=5)
        for idx, period in enumerate(rep.per_period):
            if not period.predicted:
                continue
            t = len(app.history_draws) - 8 + idx
            hist = {(tuple(int(x) for x in r), int(b)) for r, b in app.history_draws[:t]}
            for red, blue in period.predicted:
                self.assertNotIn((tuple(red), int(blue)), hist)


if __name__ == "__main__":
    unittest.main()
