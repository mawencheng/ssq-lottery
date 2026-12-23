# -*- coding: utf-8 -*-
"""参数区与 ssq.config.Config 默认值一致性测试（单一来源守护）。"""
import unittest
from dataclasses import fields

import ssq_last_last as app
from ssq.config import Config
from ssq.constraints import ConstraintContext, build_red_predicates


class TestParamConsistency(unittest.TestCase):
    def test_all_resolved_fields_equal(self):
        """参数区是唯一权威来源；Config() 默认值必须逐字段一致。"""
        a = app.config_from_globals().resolve()
        b = Config().resolve()
        diff = [(f.name, getattr(a, f.name), getattr(b, f.name))
                for f in fields(Config) if getattr(a, f.name) != getattr(b, f.name)]
        self.assertEqual(diff, [], f"参数区与 Config 默认值不一致：{diff}")

    def test_flagged_values(self):
        cfg = app.config_from_globals()
        self.assertEqual(cfg.ac_max, 10)
        self.assertEqual(cfg.recent_high_freq_threshold, 9)
        self.assertTrue(cfg.dedupe)
        self.assertEqual((cfg.min_hot, cfg.max_hot), (1, 6))
        self.assertEqual((cfg.min_warm, cfg.max_warm), (0, 4))
        self.assertEqual((cfg.min_cold, cfg.max_cold), (0, 3))

    def test_relaxed_bounds(self):
        """方案 D1 的硬边界：和值/连号/奇偶沿用 C，AC/重号/三区按 D1 放宽。"""
        cfg = app.config_from_globals()
        self.assertEqual((cfg.min_sum, cfg.max_sum), (40, 150))
        self.assertEqual((cfg.max_consec_group, cfg.max_consec_len), (3, 3))
        self.assertEqual((cfg.min_odd, cfg.max_odd), (1, 5))
        self.assertEqual((cfg.min_even, cfg.max_even), (1, 5))
        self.assertEqual((cfg.min_zone_cnt, cfg.max_zone_cnt), (0, 5))
        self.assertEqual((cfg.min_repeat, cfg.max_repeat), (0, 3))
        self.assertEqual((cfg.ac_min, cfg.ac_max), (5, 10))
        self.assertEqual(cfg.min_need_high_freq_num, 1)
        # 历史完整组合排除：默认开启（2026-12 起）
        self.assertTrue(cfg.exclude_history_full)
        self.assertEqual(cfg.generate_count, 2)
        # 复式：默认不生成
        self.assertEqual((cfg.compound_red, cfg.compound_blue), (0, 0))
        self.assertEqual(cfg.compound_count, 1)
        self.assertEqual(cfg.compound_mode, "best")

    def test_hwc_ranges_can_sum_to_six(self):
        cfg = Config().resolve()
        lo = cfg.min_hot + cfg.min_warm + cfg.min_cold
        hi = cfg.max_hot + cfg.max_warm + cfg.max_cold
        self.assertLessEqual(lo, 6)
        self.assertGreaterEqual(hi, 6)
        cfg.validate()


class TestRelaxedPlanC(unittest.TestCase):
    """方案 C 的边界行为：只挡极端形态，不挡常见形态。"""

    @classmethod
    def setUpClass(cls):
        cls.cfg = Config().resolve()
        cls.ctx = ConstraintContext(miss={n: 0 for n in range(1, 34)},
                                    last_red=(), cfg=cls.cfg)
        cls.preds = {p((1, 2, 3, 4, 5, 6), cls.ctx).code: p
                     for p in build_red_predicates(cls.cfg)}

    def ok(self, code, red):
        return self.preds[code](tuple(sorted(red)), self.ctx).ok

    def test_sum_bounds(self):
        self.assertTrue(self.ok("RED_SUM", (10, 13, 27, 30, 31, 32)))   # 和值143
        self.assertTrue(self.ok("RED_SUM", (1, 2, 3, 4, 13, 17)))       # 和值40
        self.assertFalse(self.ok("RED_SUM", (1, 2, 3, 4, 5, 6)))        # 和值21
        self.assertFalse(self.ok("RED_SUM", (28, 29, 30, 31, 32, 33)))  # 和值183

    def test_consecutive_bounds(self):
        self.assertTrue(self.ok("RED_CONSEC", (1, 2, 3, 10, 15, 20)))   # 3连
        self.assertTrue(self.ok("RED_CONSEC", (1, 2, 4, 5, 7, 8)))      # 3组2连
        self.assertTrue(self.ok("RED_CONSEC", (1, 2, 3, 5, 6, 8)))      # 2组(含3连)
        self.assertFalse(self.ok("RED_CONSEC", (1, 2, 3, 4, 10, 20)))   # 4连

    def test_odd_even_bounds(self):
        self.assertTrue(self.ok("RED_ODD_EVEN", (1, 3, 5, 7, 9, 2)))    # 5奇1偶
        self.assertFalse(self.ok("RED_ODD_EVEN", (1, 3, 5, 7, 9, 11)))  # 全奇


if __name__ == "__main__":
    unittest.main()