# -*- coding: utf-8 -*-
"""draws.csv 期号 / 日期校验测试。"""
import os
import tempfile
import unittest

from ssq.data import DataError, load_draws_csv

HEAD = "period,red1,red2,red3,red4,red5,red6,blue"
HEAD_DATE = HEAD + ",date"
ROW = "2026001,1,2,3,4,5,6,7"
ROW2 = "2026002,1,2,3,4,5,6,8"


class TestDrawValidation(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "draws.csv")
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            return load_draws_csv(p)

    def assert_code(self, text, code):
        with self.assertRaises(DataError) as e:
            self.load(text)
        self.assertEqual(e.exception.code, code)

    def test_valid_8_and_9_columns(self):
        self.assertEqual(len(self.load(f"{HEAD}\n{ROW}\n{ROW2}\n")), 2)
        text = f"{HEAD_DATE}\n2026001,1,2,3,4,5,6,7,2026-01-01\n" \
               f"2026002,1,2,3,4,5,6,8,2026-01-03\n"
        self.assertEqual(len(self.load(text)), 2)

    def test_duplicate_period(self):
        self.assert_code(f"{HEAD}\n{ROW}\n{ROW}\n", "DRAWS_PERIOD_DUP")

    def test_order(self):
        self.assert_code(f"{HEAD}\n{ROW2}\n{ROW}\n", "DRAWS_PERIOD_ORDER")

    def test_period_format(self):
        self.assert_code(f"{HEAD}\n20261,1,2,3,4,5,6,7\n", "DRAWS_PERIOD_FORMAT")

    def test_period_range(self):
        self.assert_code(f"{HEAD}\n1999001,1,2,3,4,5,6,7\n", "DRAWS_PERIOD_RANGE")

    def test_date_format(self):
        text = f"{HEAD_DATE}\n2026001,1,2,3,4,5,6,7,2026/01/01\n"
        self.assert_code(text, "DRAWS_DATE_FORMAT")

    def test_date_mismatch(self):
        text = f"{HEAD_DATE}\n2026001,1,2,3,4,5,6,7,2025-01-01\n"
        self.assert_code(text, "DRAWS_DATE_MISMATCH")

    def test_date_order(self):
        text = (f"{HEAD_DATE}\n2026001,1,2,3,4,5,6,7,2026-01-05\n"
                f"2026002,1,2,3,4,5,6,8,2026-01-01\n")
        self.assert_code(text, "DRAWS_DATE_ORDER")

    def test_bad_header(self):
        self.assert_code("period,red1,red2,red3,red4,red5,red6,blue,foo\n"
                         "2026001,1,2,3,4,5,6,7,x\n", "DRAWS_HEADER")


if __name__ == "__main__":
    unittest.main()
