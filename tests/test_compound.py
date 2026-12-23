# -*- coding: utf-8 -*-
"""复式生成器测试：注数/成本、默认关闭、best/strict、历史排除、参数校验。"""
import random
import unittest
from argparse import Namespace
from itertools import combinations

import ssq_last_last as app
import ssq_cli
from ssq.compound import (CompoundError, cost_of, evaluate, expand_count,
                          generate_compounds, is_compound, render_plan, validate)
from ssq.config import Config


def _check_even(red6, blue):
    return sum(red6) % 2 == 0


def _always_true(red6, blue):
    return True


class TestCounts(unittest.TestCase):
    def test_expanded_and_cost(self):
        self.assertEqual((expand_count(7, 1), cost_of(7, 1)), (7, 14))
        self.assertEqual((expand_count(6, 2), cost_of(6, 2)), (2, 4))
        self.assertEqual((expand_count(7, 3), cost_of(7, 3)), (21, 42))

    def test_is_compound(self):
        self.assertFalse(is_compound(6, 1))
        self.assertTrue(is_compound(7, 1))
        self.assertTrue(is_compound(6, 2))

    def test_default_no_compound(self):
        cfg = Config().resolve()
        self.assertEqual((cfg.compound_red, cfg.compound_blue), (0, 0))
        args = ssq_cli.build_parser().parse_args([])
        self.assertIsNone(args.compound_red)
        self.assertIsNone(args.compound_blue)
        p = ssq_cli.resolve_params(args)
        self.assertIsNone(p["compound_red"])
        self.assertEqual(p["expanded"], 0)

    def test_limits(self):
        with self.assertRaises(CompoundError):
            validate(21, 1, 1, "best")
        with self.assertRaises(CompoundError):
            validate(7, 17, 1, "best")
        with self.assertRaises(CompoundError):
            validate(7, 1, 0, "best")
        with self.assertRaises(CompoundError):
            validate(6, 1, 1, "best")          # 6+1 是单式
        with self.assertRaises(CompoundError):
            validate(8, 16, 1, "best")         # C(8,6)*16=448 >100
        with self.assertRaises(CompoundError):
            validate(9, 1, 1, "strict")        # 84 注 ≤100 但 >50
        self.assertEqual(validate(9, 1, 1, "best"), 84)
        with self.assertRaises(CompoundError):
            validate(7, 1, 1, "unknown")


class TestEvaluate(unittest.TestCase):
    def test_counts(self):
        reds = (1, 2, 3, 4, 5, 6, 7)
        blues = (5, 9)
        passed, total, hits = evaluate(reds, blues, _always_true)
        self.assertEqual((passed, total, hits), (14, 14, 0))
        # 历史命中：7 个 6 子集 × 2 蓝 = 14 个底层注，其中一个进历史
        hist = frozenset({((1, 2, 3, 4, 5, 6), 5)})
        passed, total, hits = evaluate(reds, blues, _always_true, hist)
        self.assertEqual((passed, total, hits), (13, 14, 1))

    def test_pass_rate_partial(self):
        reds = (1, 2, 3, 4, 5, 6, 7)
        passed, total, _h = evaluate(reds, (5,), _check_even)
        self.assertEqual(total, 7)
        self.assertEqual(passed, len([s for s in combinations(reds, 6) if sum(s) % 2 == 0]))


class TestGenerate(unittest.TestCase):
    def _sampler(self, reds, extra=()):
        seq = [tuple(reds)] + [tuple(x) for x in extra]

        def sample(_rng):
            return seq.pop(0) if seq else tuple(reds)

        return sample

    def test_best_plan_fields(self):
        reds = (1, 2, 3, 4, 5, 6, 7)
        plans = generate_compounds(
            7, 1, 1, "best", sample_reds=self._sampler(reds), blues_pool=[5],
            check=_check_even, history=frozenset(), singles=[], rng=random.Random(1))
        self.assertEqual(len(plans), 1)
        p = plans[0]
        self.assertEqual((p.expanded, p.cost, p.total), (7, 14, 7))
        self.assertEqual(p.passed, len([s for s in combinations(reds, 6) if sum(s) % 2 == 0]))
        self.assertAlmostEqual(p.pass_rate, p.passed / 7)
        self.assertEqual(p.history_hits, 0)

    def test_strict_all_pass(self):
        plans = generate_compounds(
            7, 1, 1, "strict", sample_reds=self._sampler((1, 2, 3, 4, 5, 6, 7)),
            blues_pool=[5], check=_always_true, history=frozenset(), singles=[],
            rng=random.Random(2))
        self.assertEqual(plans[0].passed, 7)

    def test_strict_fails_explicitly(self):
        with self.assertRaises(CompoundError) as ctx:
            generate_compounds(
                7, 1, 1, "strict", sample_reds=self._sampler((1, 2, 3, 4, 5, 6, 7)),
                blues_pool=[5], check=_check_even, history=frozenset(), singles=[],
                rng=random.Random(3), budget=5)
        self.assertIn("全部底层单注", str(ctx.exception))

    def test_history_exclusion_rejects_whole_candidate(self):
        reds = (1, 2, 3, 4, 5, 6, 7)
        hist = frozenset({((1, 2, 3, 4, 5, 6), 5)})
        with self.assertRaises(CompoundError) as ctx:
            generate_compounds(
                7, 1, 1, "best", sample_reds=self._sampler(reds), blues_pool=[5],
                check=_always_true, history=hist, singles=[], rng=random.Random(4),
                budget=5)
        self.assertIn("历史", str(ctx.exception))

    def test_history_exclusion_allows_other_blue(self):
        """红球相同、蓝球不同不算历史重复。"""
        reds = (1, 2, 3, 4, 5, 6, 7)
        hist = frozenset({((1, 2, 3, 4, 5, 6), 6)})     # 蓝 6，不是 5
        plans = generate_compounds(
            7, 1, 1, "best", sample_reds=self._sampler(reds), blues_pool=[5],
            check=_always_true, history=hist, singles=[], rng=random.Random(5))
        self.assertEqual(plans[0].history_hits, 0)

    def test_reproducible(self):
        def run():
            return generate_compounds(
                7, 2, 2, "best",
                sample_reds=lambda rng: rng.sample(range(1, 34), 7),
                blues_pool=[1, 2, 3, 4], check=_always_true,
                history=frozenset(), singles=[], rng=random.Random(9), budget=30)

        a, b = run(), run()
        self.assertEqual([p.reds for p in a], [p.reds for p in b])
        self.assertEqual([p.blues for p in a], [p.blues for p in b])
        self.assertNotEqual(a[0].reds, a[1].reds)       # 两张复式不能完全相同

    def test_render_expand_lines(self):
        plans = generate_compounds(
            7, 1, 1, "best", sample_reds=self._sampler((1, 2, 3, 4, 5, 6, 7)),
            blues_pool=[5], check=_always_true, history=frozenset(), singles=[],
            rng=random.Random(6))
        lines = render_plan(plans[0], 1, expand=True)
        self.assertEqual(sum(1 for ln in lines if ln.startswith("    ")), 7)


class TestCliParams(unittest.TestCase):
    def _ns(self, **kw):
        base = dict(single_count=3, compound_red=None, compound_blue=None,
                    compound_count=1, compound_d1="best", interactive=False,
                    expand_compound=False, seed=None)
        base.update(kw)
        return Namespace(**base)

    def test_cli_compound_ok(self):
        p = ssq_cli.resolve_params(self._ns(compound_red=7, compound_blue=3))
        self.assertEqual((p["compound_red"], p["compound_blue"], p["expanded"]), (7, 3, 21))

    def test_cli_single_is_not_compound(self):
        with self.assertRaises(ValueError):
            ssq_cli.resolve_params(self._ns(compound_red=6, compound_blue=1))

    def test_cli_over_100(self):
        with self.assertRaises(CompoundError):
            ssq_cli.resolve_params(self._ns(compound_red=8, compound_blue=16))

    def test_cli_strict_over_50(self):
        with self.assertRaises(CompoundError):
            ssq_cli.resolve_params(self._ns(compound_red=9, compound_blue=1,
                                            compound_d1="strict"))

    def test_interactive_defaults_and_validation(self):
        answers = iter(["abc", "-1", "2", "0", "0"])
        p = ssq_cli.resolve_params(self._ns(interactive=True), input_fn=lambda _p: next(answers))
        self.assertEqual(p["single_count"], 2)
        self.assertIsNone(p["compound_red"])

    def test_interactive_compound(self):
        answers = iter(["", "7", "2", "1", "strict"])
        p = ssq_cli.resolve_params(self._ns(interactive=True), input_fn=lambda _p: next(answers))
        self.assertEqual((p["compound_red"], p["compound_blue"], p["mode"]), (7, 2, "strict"))
        self.assertEqual(p["expanded"], 14)


class TestDefaultsUnchanged(unittest.TestCase):
    def test_config_and_app_defaults(self):
        self.assertTrue(app.exclude_history_full)   # 默认开启（2026-12 起）
        cfg = app.config_from_globals()
        self.assertEqual(cfg.compound_red, 0)
        self.assertEqual(cfg.compound_blue, 0)
        self.assertEqual(cfg.compound_mode, "best")


if __name__ == "__main__":
    unittest.main()
