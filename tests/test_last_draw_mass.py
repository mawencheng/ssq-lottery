# -*- coding: utf-8 -*-
"""“上期开奖”行的大众度输出测试（复用 mass_score，不重写公式）。"""
import os
import re
import subprocess
import sys
import unittest

import ssq_last_last as app
from ssq.report import mass_level
from ssq.scoring import mass_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestMassLevel(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(mass_level(0.0), "低")
        self.assertEqual(mass_level(0.349), "低")
        self.assertEqual(mass_level(0.35), "中")
        self.assertEqual(mass_level(0.549), "中")
        self.assertEqual(mass_level(0.55), "高")
        self.assertEqual(mass_level(1.0), "高")


class TestLastDrawMassLine(unittest.TestCase):
    def _score(self):
        reds, blue = app.history_draws[-1]
        return sorted(int(x) for x in reds), int(blue), mass_score(reds, blue)[0]

    def test_main_report_line(self):
        reds, blue, expected = self._score()
        out = subprocess.run([sys.executable, "ssq_last_last.py"], cwd=HERE,
                             capture_output=True, text=True, timeout=300).stdout
        line = next(ln for ln in out.splitlines() if ln.startswith("上期开奖红球"))
        self.assertIn("大众度", line)
        m = re.search(r"大众度：([0-9.]+)\((低|中|高)\)", line)
        self.assertIsNotNone(m, line)
        self.assertEqual(m.group(1), f"{expected:.3f}")
        self.assertEqual(m.group(2), mass_level(expected))
        self.assertIn(f"{blue:02d}", line)

    def test_cli_report_line(self):
        reds, blue, expected = self._score()
        out = subprocess.run([sys.executable, "ssq_cli.py", "--single-count", "0", "--seed", "1"],
                             cwd=HERE, capture_output=True, text=True, timeout=300).stdout
        line = next(ln for ln in out.splitlines() if ln.startswith("上期开奖："))
        m = re.search(r"大众度：([0-9.]+)\((低|中|高)\)", line)
        self.assertIsNotNone(m, line)
        self.assertEqual(m.group(1), f"{expected:.3f}")


if __name__ == "__main__":
    unittest.main()
