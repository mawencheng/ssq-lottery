#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""高频阈值 / AC 上限小范围参数扫描。

只变一个参数，其余沿用当前参数区默认值；输出每个设置的实际作用：
  - 高频集合大小（近 43 期）、最近一期合法空间大小；
  - 回测接受率、注数、红球命中、总中奖率；
  - 冷热构成覆盖/熵、唯一组合率、AC 覆盖。

用法：python3 param_sweep.py [--skip-space] [--max-periods N]
"""
import argparse
import csv
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ab_backtest import accumulate, new_acc, summarize  # noqa: E402
from ssq.backtest import run_backtest  # noqa: E402
from ssq.generator import build_context  # noqa: E402
from ssq.sampler import enumerate_space  # noqa: E402


def evaluate(base_cfg, draws, k, start, seed, calc_space):
    rep = run_backtest(draws, base_cfg, k=k, start=start, seed=seed)
    acc = new_acc()
    accumulate(acc, rep)
    s = summarize(acc)
    ctx = build_context(draws, base_cfg)
    s["hf_size"] = (sum(p.high_freq_size for p in rep.per_period) / rep.periods
                    if rep.periods else 0)
    s["valid_space"] = len(enumerate_space(base_cfg, ctx, mode="valid")) if calc_space else None
    s["periods"] = rep.periods
    s["relaxed"] = rep.relaxed_periods
    return s


def row(name, value, s):
    return {
        "scan": name, "value": value, "periods": s["periods"],
        "hf_size": f"{s['hf_size']:.2f}",
        "valid_space": "" if s["valid_space"] is None else s["valid_space"],
        "acceptance": f"{s['acceptance']:.4f}",
        "tickets": s["tickets"], "red_mean": f"{s['red_mean']:.4f}",
        "win_rate": f"{s['win_rate']:.4%}",
        "hwc_coverage": s["hwc_coverage"], "hwc_entropy": f"{s['hwc_entropy']:.3f}",
        "unique_rate": f"{s['unique_rate']:.4%}",
        "ac_coverage": s["ac_coverage"],
    }


def print_table(rows):
    heads = ("扫描", "值", "高频集合", "合法空间", "接受率", "注数", "红均", "中奖率",
             "冷热覆盖", "唯一率", "AC覆盖")
    print(f"{heads[0]:<8}{heads[1]:<6}{heads[2]:<10}{heads[3]:<12}{heads[4]:<10}"
          f"{heads[5]:<8}{heads[6]:<8}{heads[7]:<10}{heads[8]:<10}{heads[9]:<10}{heads[10]}")
    print("-" * 100)
    for r in rows:
        print(f"{r['scan']:<8}{str(r['value']):<6}{r['hf_size']:<10}"
              f"{str(r['valid_space']):<12}{r['acceptance']:<10}{r['tickets']:<8}"
              f"{r['red_mean']:<8}{r['win_rate']:<10}{r['hwc_coverage']:<10}"
              f"{r['unique_rate']:<10}{r['ac_coverage']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20241214)
    ap.add_argument("--max-periods", type=int, default=None)
    ap.add_argument("--skip-space", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_out"))
    a = ap.parse_args()

    import ssq_last_last as app
    cfg = app.config_from_globals()
    draws = app.history_draws
    start = app.window_period
    if a.max_periods:
        draws = draws[:start + a.max_periods]

    print("=" * 100)
    print(f"参数扫描｜seeds={a.seed}｜每期 {a.k} 注｜期数 {len(draws) - start}")
    print(f"基准：高频阈值 {cfg.recent_high_freq_threshold}｜AC 上限 {cfg.ac_max}"
          f"｜冷热区间 {cfg.min_hot}-{cfg.max_hot}/{cfg.min_warm}-{cfg.max_warm}/"
          f"{cfg.min_cold}-{cfg.max_cold}")
    print("=" * 100)

    rows = []
    for v in (7, 8, 9, 10, 11):
        c = replace(cfg, recent_high_freq_threshold=v)
        rows.append(row("HF阈值", v, evaluate(c, draws, a.k, start, a.seed, not a.skip_space)))
    for v in (8, 9, 10):
        c = replace(cfg, ac_max=v)
        rows.append(row("AC上限", v, evaluate(c, draws, a.k, start, a.seed, not a.skip_space)))

    print_table(rows)
    print("\n说明：中奖率差异属随机波动（每档仅 1 个 seed），本表重点看过滤强度"
          "（高频集合/合法空间/接受率）与形态覆盖。")

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "param_sweep.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"CSV 已保存：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
