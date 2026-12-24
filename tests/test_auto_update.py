# -*- coding: utf-8 -*-
"""--auto-update：成功刷新末期、失败回退旧数据、默认关闭、无新数据。"""
import contextlib
import io
import os
import tempfile
import unittest

import ssq_cli
import ssq_last_last as app
from ssq.generator import build_context, generate

NEW_ROW = "2026999,1,2,3,4,5,6,7"


def _temp_draws(rows=5):
    """用现有 draws.csv 的表头 + 末尾若干期造临时文件。"""
    with open(app.DRAWS_FILE, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines()
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join([lines[0]] + lines[-rows:]) + "\n")
    return path


class TestAutoUpdate(unittest.TestCase):
    def tearDown(self):
        app.reload_history()          # 恢复真实数据，避免影响其它测试
        app.DRAWS_FILE = os.environ.get("SSQ_DRAWS") or os.path.join(
            os.path.dirname(os.path.abspath(app.__file__)), "draws.csv")

    def test_disabled_does_not_call_updater(self):
        called = []

        def updater(_d, _p):
            called.append(1)
            return 1

        res = app.auto_update(False, updater=updater)
        self.assertEqual(called, [])
        self.assertEqual(res["message"], "未开启")
        self.assertFalse(res["updated"])

    def test_success_reloads_new_last_period(self):
        tmp = _temp_draws()

        def updater(draws_path, _prizes):
            with open(draws_path, "a", encoding="utf-8", newline="") as f:
                f.write(NEW_ROW + "\n")
            return 1

        try:
            res = app.auto_update(True, updater=updater, draws_file=tmp)
            self.assertTrue(res["updated"])
            self.assertEqual(res["added"], 1)
            app.reload_history(tmp)
            self.assertEqual(app.history_draws[-1][0], (1, 2, 3, 4, 5, 6))
            ctx = build_context(app.history_draws, app.config_from_globals())
            self.assertEqual(ctx.last_red, (1, 2, 3, 4, 5, 6))   # “上期”= 新末期
        finally:
            os.unlink(tmp)

    def test_failure_keeps_old_data_and_generation_continues(self):
        tmp = _temp_draws()
        before = open(tmp, "rb").read()

        def updater(_d, _p):
            raise RuntimeError("network down")

        try:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                res = app.auto_update(True, updater=updater, draws_file=tmp)
            self.assertFalse(res["ok"])
            self.assertFalse(res["updated"])
            self.assertIn("回退", buf.getvalue())
            self.assertEqual(open(tmp, "rb").read(), before)      # 不写半截数据
            cfg = app.config_from_globals()
            out = generate(cfg, build_context(app.history_draws, cfg), k=1)
            self.assertEqual(len(out.tickets), 1)                 # 仍能正常生成
        finally:
            os.unlink(tmp)

    def test_no_new_data(self):
        tmp = _temp_draws()
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = app.auto_update(True, updater=lambda d, p: 0, draws_file=tmp)
            self.assertTrue(res["ok"])
            self.assertFalse(res["updated"])
            self.assertEqual(res["message"], "已是最新")
            self.assertIn("已是最新", buf.getvalue())
        finally:
            os.unlink(tmp)

    def test_cli_flag_default_off(self):
        self.assertFalse(ssq_cli.build_parser().parse_args([]).auto_update)
        self.assertTrue(ssq_cli.build_parser().parse_args(["--auto-update"]).auto_update)

    def test_cli_calls_update_before_generation(self):
        tmp = _temp_draws()
        saved_update, saved_draws = app.auto_update, app.DRAWS_FILE
        app.DRAWS_FILE = tmp
        calls = []

        def fake_update(enabled=True, **_kw):
            calls.append(enabled)
            with open(tmp, "a", encoding="utf-8", newline="") as f:
                f.write(NEW_ROW + "\n")
            return {"ok": True, "updated": True, "added": 1, "message": "新增 1 期"}

        app.auto_update = fake_update
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = ssq_cli.main(["--single-count", "0", "--auto-update", "--seed", "1"])
            self.assertEqual(rc, 0)
            self.assertEqual(calls, [True])
            # 生成用的是更新后的末期（而不是 import 时的旧数据）
            self.assertIn("上期开奖：红 [1, 2, 3, 4, 5, 6]", buf.getvalue())
        finally:
            app.auto_update, app.DRAWS_FILE = saved_update, saved_draws
            os.unlink(tmp)


if __name__ == "__main__":
    unittest.main()
