# -*- coding: utf-8 -*-
"""D1 边界行为测试：AC 5 通过 / 4 拒绝；重号 3 通过 / 4 拒绝；三区 5 通过 / 6 拒绝。"""
import itertools
import unittest
from dataclasses import replace

from ssq.config import Config
from ssq.constraints import ConstraintContext, build_red_predicates
from ssq.metrics import calc_ac_value, count_zone


def _preds(cfg, last_red=()):
    ctx = ConstraintContext(miss={n: 0 for n in range(1, 34)},
                            last_red=last_red, cfg=cfg)
    return {p((1, 2, 3, 4, 5, 6), ctx).code: p for p in build_red_predicates(cfg)}, ctx


def _find_ac(target, limit=200000):
    for i, comb in enumerate(itertools.combinations(range(1, 34), 6)):
        if calc_ac_value(comb) == target:
            return comb
        if i > limit:
            break
    raise AssertionError(f"没找到 AC={target} 的组合")


class TestD1Bounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config().resolve()
        cls.cfg.validate()
        cls.preds, cls.ctx = _preds(cls.cfg, last_red=(1, 2, 3, 4, 5, 6))

    def test_defaults_are_d1(self):
        self.assertEqual((self.cfg.ac_min, self.cfg.ac_max), (5, 10))
        self.assertEqual((self.cfg.min_repeat, self.cfg.max_repeat), (0, 3))
        self.assertEqual((self.cfg.min_zone_cnt, self.cfg.max_zone_cnt), (0, 5))

    def test_ac_boundary(self):
        ac5 = _find_ac(5)
        ac4 = _find_ac(4)
        self.assertEqual(calc_ac_value(ac5), 5)
        self.assertEqual(calc_ac_value(ac4), 4)
        self.assertTrue(self.preds["RED_AC"](ac5, self.ctx).ok, "AC=5 应通过")
        self.assertFalse(self.preds["RED_AC"](ac4, self.ctx).ok, "AC=4 应被拒绝")

    def test_repeat_boundary(self):
        ok3 = (1, 2, 3, 20, 25, 30)        # 与上期重合 3 个
        bad4 = (1, 2, 3, 4, 25, 30)        # 与上期重合 4 个
        self.assertTrue(self.preds["RED_REPEAT"](ok3, self.ctx).ok, "重号 3 应通过")
        self.assertFalse(self.preds["RED_REPEAT"](bad4, self.ctx).ok, "重号 4 应被拒绝")

    def test_zone_boundary(self):
        ok5 = (1, 2, 3, 4, 5, 12)          # 一区 5 个
        bad6 = (1, 2, 3, 4, 5, 6)          # 一区 6 个
        self.assertEqual(count_zone(ok5), (5, 1, 0))
        self.assertEqual(count_zone(bad6), (6, 0, 0))
        self.assertTrue(self.preds["RED_ZONE"](ok5, self.ctx).ok, "三区 5 应通过")
        self.assertFalse(self.preds["RED_ZONE"](bad6, self.ctx).ok, "三区 6 应被拒绝")

    def test_unchanged_c_bounds(self):
        """其余 C 参数不变。"""
        self.assertEqual((self.cfg.min_sum, self.cfg.max_sum), (40, 150))
        self.assertEqual((self.cfg.max_consec_group, self.cfg.max_consec_len), (3, 3))
        self.assertEqual((self.cfg.min_odd, self.cfg.max_odd), (1, 5))
        self.assertEqual(self.cfg.min_need_high_freq_num, 1)
        self.assertLessEqual(self.cfg.max_single_miss or 43, self.cfg.miss_cap)

    def test_old_c_values_reject_d1_shapes(self):
        """用旧的 C 口径对照：同一批边界样本应被挡掉（证明放宽真实生效）。"""
        old = replace(self.cfg, ac_min=6, max_repeat=2, max_zone_cnt=4)
        preds_old, ctx_old = _preds(old, last_red=(1, 2, 3, 4, 5, 6))
        self.assertFalse(preds_old["RED_AC"](_find_ac(5), ctx_old).ok)
        self.assertFalse(preds_old["RED_REPEAT"]((1, 2, 3, 20, 25, 30), ctx_old).ok)
        self.assertFalse(preds_old["RED_ZONE"]((1, 2, 3, 4, 5, 12), ctx_old).ok)


if __name__ == "__main__":
    unittest.main()
