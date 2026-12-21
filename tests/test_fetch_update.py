# -*- coding: utf-8 -*-
"""fetch_draws.py 增量更新（--update）测试：mock 接口 + 临时 CSV。"""
import argparse
import os
import tempfile
import unittest
from unittest.mock import patch

import fetch_draws as fd

DRAW_HEADER = "period,red1,red2,red3,red4,red5,red6,blue"
PRIZE_HEADER = "period,level,winners,prize"
GRADES = [(1, 3, 10000000), (2, 60, 452034), (3, 881, 3000),
          (4, 54364, 200), (5, 1137827, 10), (6, 11770609, 5)]


def rec(code, reds, blue, grades=None):
    g = GRADES if grades is None else grades
    return {
        "code": str(code),
        "red": ",".join(f"{x:02d}" for x in reds),
        "blue": f"{blue:02d}",
        "prizegrades": [{"type": lv, "typenum": str(w), "typemoney": str(m)}
                        for lv, w, m in g],
    }


def _write(path, lines, eol="\n"):
    with open(path, "wb") as f:
        f.write((eol.join(lines) + eol).encode("utf-8"))


class _TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.draws = os.path.join(self.d, "draws.csv")
        self.prizes = os.path.join(self.d, "prizes.csv")
        self.readme = os.path.join(self.d, "README.md")
        self.guide = os.path.join(self.d, "运行说明.txt")
        _write(self.draws, [DRAW_HEADER,
                            "2026145,4,9,10,14,22,32,10",
                            "2026146,2,11,13,15,25,31,14"], eol="\r\n")
        prize_lines = [PRIZE_HEADER]
        for p in ("2026145", "2026146"):
            for lv, w, m in GRADES:
                prize_lines.append(f"{p},{lv},{w},{m}")
        _write(self.prizes, prize_lines, eol="\r\n")
        _write(self.readme, ["当前 **2104 期（2013001–2026146）**",
                             "`prizes.csv` 同步至 2026146"])
        _write(self.guide, ["draws.csv 共 2104 期（末期为 2026146）",
                            "prizes.csv 同步至 2026146"])

    def tearDown(self):
        self.tmp.cleanup()

    def ns(self, **kw):
        base = dict(out=self.draws, prizes_out=self.prizes, page_size=30,
                    timeout=1.0, retries=1, sleep=0.0, dry_run=False,
                    readme=self.readme, guide=self.guide)
        base.update(kw)
        return argparse.Namespace(**base)


class TestPlanUpdate(_TmpCase):
    def _existing(self):
        return fd.read_existing(self.draws)

    def test_appends_only_new_period(self):
        records = [rec(2026146, (2, 11, 13, 15, 25, 31), 14),
                   rec(2026147, (1, 5, 8, 12, 20, 33), 7)]
        known = {p for p, *_ in fd.read_existing_prizes(self.prizes)}
        new_draws, new_prizes, skipped, errors = fd.plan_update(
            self._existing(), known, records)
        self.assertEqual(errors, [])
        self.assertEqual([p for p, *_ in new_draws], ["2026147"])
        self.assertEqual(len(new_prizes), 6)
        self.assertEqual(skipped, ["2026146"])

    def test_conflict_same_period(self):
        records = [rec(2026146, (1, 2, 3, 4, 5, 6), 9)]
        known = {p for p, *_ in fd.read_existing_prizes(self.prizes)}
        new_draws, new_prizes, _s, errors = fd.plan_update(self._existing(), known, records)
        self.assertEqual(new_draws, [])
        self.assertTrue(errors and "不一致" in errors[0][1])

    def test_missing_grade_rejected(self):
        records = [rec(2026147, (1, 5, 8, 12, 20, 33), 7, grades=GRADES[:5])]
        known = set()
        new_draws, _p, _s, errors = fd.plan_update(self._existing(), known, records)
        self.assertEqual(new_draws, [])
        self.assertTrue(errors and "奖级不全" in errors[0][1])

    def test_missing_prize_number_rejected(self):
        bad = [(1, None, 10000000)] + GRADES[1:]
        records = [rec(2026147, (1, 5, 8, 12, 20, 33), 7, grades=bad)]
        new_draws, _p, _s, errors = fd.plan_update(self._existing(), set(), records)
        self.assertEqual(new_draws, [])
        self.assertTrue(errors and "缺失" in errors[0][1])


class TestAppendFormat(_TmpCase):
    def test_draws_append_keeps_format_and_history(self):
        before = open(self.draws, "rb").read()
        n = fd.append_draws(self.draws, [("2026147", (1, 5, 8, 12, 20, 33), 7)])
        after = open(self.draws, "rb").read()
        self.assertEqual(n, 1)
        self.assertTrue(after.startswith(before), "历史行必须原样保留")
        new_line = after[len(before):]
        self.assertTrue(new_line.endswith(b"\r\n"))
        self.assertEqual(len(new_line.decode().strip().split(",")), 8)
        rows = fd.read_existing(self.draws)
        self.assertEqual(rows[-1][0], "2026147")
        self.assertEqual(len(rows), 3)

    def test_prizes_append_crlf(self):
        rows = [("2026147", lv, w, m) for lv, w, m in GRADES]
        fd.append_prizes(self.prizes, rows)
        raw = open(self.prizes, "rb").read()
        self.assertEqual(raw.count(b"\r\n"), raw.count(b"\n"))
        self.assertEqual(len(fd.read_existing_prizes(self.prizes)), 18)


class TestRunUpdate(_TmpCase):
    def test_normal_update_and_docs_sync(self):
        with patch.object(fd, "fetch_new_records",
                          return_value=[rec(2026147, (1, 5, 8, 12, 20, 33), 7)]):
            self.assertEqual(fd.run_update(self.ns()), 0)
        rows = fd.read_existing(self.draws)
        self.assertEqual(rows[-1][0], "2026147")
        self.assertEqual(len(fd.read_existing_prizes(self.prizes)), 18)
        readme = open(self.readme, encoding="utf-8").read()
        self.assertIn("3 期（2026145–2026147）", readme)
        self.assertIn("同步至 2026147", readme)
        guide = open(self.guide, encoding="utf-8").read()
        self.assertIn("共 3 期（末期为 2026147）", guide)

    def test_idempotent_when_no_new_data(self):
        before = open(self.draws, "rb").read(), open(self.prizes, "rb").read()
        with patch.object(fd, "fetch_new_records",
                          return_value=[rec(2026146, (2, 11, 13, 15, 25, 31), 14)]):
            self.assertEqual(fd.run_update(self.ns()), 0)
        self.assertEqual(before, (open(self.draws, "rb").read(),
                                  open(self.prizes, "rb").read()))

    def test_dry_run_does_not_write(self):
        before = open(self.draws, "rb").read()
        with patch.object(fd, "fetch_new_records",
                          return_value=[rec(2026147, (1, 5, 8, 12, 20, 33), 7)]):
            self.assertEqual(fd.run_update(self.ns(dry_run=True)), 0)
        self.assertEqual(before, open(self.draws, "rb").read())

    def test_network_failure_is_explicit(self):
        with patch.object(fd, "fetch_new_records", side_effect=RuntimeError("boom")):
            with self.assertRaises(fd.UpdateError) as ctx:
                fd.run_update(self.ns())
        self.assertIn("接口抓取失败", str(ctx.exception))


class TestFetchPagination(_TmpCase):
    def test_pagination_and_dedup(self):
        pages = {
            1: {"pageNum": 2, "result": [rec(2026148, (1, 2, 3, 4, 5, 6), 8),
                                         rec(2026147, (7, 8, 9, 10, 11, 12), 9)]},
            2: {"pageNum": 2, "result": [rec(2026147, (7, 8, 9, 10, 11, 12), 9)]},
        }

        def fake(page_no, page_size, timeout, retries, sleep, extra=None, verbose=True):
            return pages[page_no]

        out = fd.fetch_new_records(2026146, fetcher=fake, sleep=0.0)
        self.assertEqual(sorted(r["code"] for r in out), ["2026147", "2026148"])


if __name__ == "__main__":
    unittest.main()
