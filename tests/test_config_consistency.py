# -*- coding: utf-8 -*-
"""参数区与 ssq.config.Config 默认值一致性测试（单一来源守护）。"""
import unittest
from dataclasses import fields

import ssq_last_last as app
from ssq.config import Config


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
        self.assertEqual((cfg.min_hot, cfg.max_hot), (2, 4))
        self.assertEqual((cfg.min_warm, cfg.max_warm), (1, 3))
        self.assertEqual((cfg.min_cold, cfg.max_cold), (0, 2))

    def test_hwc_ranges_can_sum_to_six(self):
        cfg = Config().resolve()
        lo = cfg.min_hot + cfg.min_warm + cfg.min_cold
        hi = cfg.max_hot + cfg.max_warm + cfg.max_cold
        self.assertLessEqual(lo, 6)
        self.assertGreaterEqual(hi, 6)
        cfg.validate()


if __name__ == "__main__":
    unittest.main()
