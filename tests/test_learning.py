# -*- coding: utf-8 -*-
"""号码级在线学习测试：防泄漏 / 更新方向 / 可运行 / 可复现 / 奖级规则。"""
import random
import unittest

from ssq.learning import (FEATURE_NAMES, LogisticModel, build_features,
                          prize_level, run_walk_forward, simulate_tickets,
                          tier_probabilities)


def _synthetic(n, seed=0):
    rng = random.Random(seed)
    return [(tuple(sorted(rng.sample(range(1, 34), 6))), rng.randint(1, 16))
            for _ in range(n)]


class TestNoLeakage(unittest.TestCase):
    def test_features_ignore_future(self):
        """第 end 期特征只能来自 draws[:end]。"""
        draws = _synthetic(60, seed=1)
        base = build_features(draws, 40)
        mutated = list(draws[:40]) + _synthetic(20, seed=99)
        self.assertEqual(base, build_features(mutated, 40))

        # 只改最后一期（draws[end]）也不应影响第 end 期特征
        draws2 = list(draws[:40]) + [((1, 2, 3, 4, 5, 6), 7)]
        self.assertEqual(base, build_features(draws2, 40))

    def test_walk_forward_predictions_ignore_future(self):
        """修改第 140 期之后的数据，不应改变第 140 期之前的任何预测。"""
        d1 = _synthetic(160, seed=7)
        d2 = list(d1[:140]) + _synthetic(20, seed=99)
        r1 = run_walk_forward(d1, warmup=100, seed=0)
        r2 = run_walk_forward(d2, warmup=100, seed=0)
        self.assertEqual(r1.periods, r2.periods)
        for idx, t in enumerate(r1.periods):
            if t < 140:
                self.assertEqual(r1.probs[idx], r2.probs[idx], f"第 {t} 期预测被未来数据污染")


class TestModelUpdate(unittest.TestCase):
    def test_weight_moves_in_correct_direction(self):
        model = LogisticModel(2, l2=0.0)
        x = [1.0, 0.0]
        p0 = model.proba(x)
        model.update(x, 1, lr=0.5)
        self.assertGreater(model.w[0], 0.0)
        self.assertGreater(model.proba(x), p0)

        w_before = model.w[0]
        model.update(x, 0, lr=0.5)
        self.assertLess(model.w[0], w_before)

    def test_l2_decays_weight(self):
        model = LogisticModel(1, l2=0.1)
        model.w = [1.0]
        model.update([0.0], 0, lr=0.1)     # 梯度项为 0，只剩 L2 衰减
        self.assertLess(model.w[0], 1.0)


class TestWalkForward(unittest.TestCase):
    def test_runs_and_reproducible(self):
        draws = _synthetic(160, seed=3)
        r1 = run_walk_forward(draws, warmup=100, seed=11)
        r2 = run_walk_forward(draws, warmup=100, seed=11)
        self.assertEqual(len(r1.periods), 60)
        self.assertEqual(r1.probs, r2.probs)
        self.assertEqual(r1.hits, r2.hits)
        self.assertEqual(r1.summary(), r2.summary())
        for probs, hit in zip(r1.probs, r1.hits):
            self.assertEqual(len(probs), 33)
            self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
            self.assertIn(hit, range(7))

    def test_summary_fields(self):
        s = run_walk_forward(_synthetic(150, seed=5), warmup=100, seed=0).summary()
        for key in ("n_periods", "auc_mean", "auc_z", "logloss", "hits_mean",
                    "hits_dist", "hits_base"):
            self.assertIn(key, s)
        self.assertAlmostEqual(s["hits_base"], 36 / 33, places=9)

    def test_ticket_simulation_counts(self):
        draws = _synthetic(150, seed=8)
        res = run_walk_forward(draws, warmup=100, seed=0)
        out = simulate_tickets(res, draws, tickets=2, seed=1)
        self.assertEqual(out["tickets"], 2 * len(res.periods))
        self.assertTrue(0.0 <= out["win_rate"] <= 1.0)


class TestPrizeRules(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(prize_level(6, True), 1)
        self.assertEqual(prize_level(6, False), 2)
        self.assertEqual(prize_level(5, True), 3)
        self.assertEqual(prize_level(5, False), 4)
        self.assertEqual(prize_level(4, True), 4)
        self.assertEqual(prize_level(4, False), 5)
        self.assertEqual(prize_level(3, True), 5)
        self.assertEqual(prize_level(3, False), None)
        self.assertEqual(prize_level(2, True), 6)
        self.assertEqual(prize_level(0, False), None)

    def test_total_win_probability(self):
        self.assertAlmostEqual(sum(tier_probabilities().values()), 0.0670945, places=6)

    def test_feature_count_in_range(self):
        self.assertTrue(8 <= len(FEATURE_NAMES) <= 12)


if __name__ == "__main__":
    unittest.main()
