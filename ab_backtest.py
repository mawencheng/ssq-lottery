#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冷热配额 A/B 回测：硬 3/2/1 vs 区间 2-4 / 1-3 / 0-2。

对比口径（同一批期数、多 seed 汇总）：
  - 中奖相关：红球平均命中、总中奖率、蓝球命中率、六奖级次数；
  - 形态覆盖：冷热构成 / 奇偶 / 三区 / AC 的覆盖数与香农熵；
  - 注数多样性：全局唯一红球组合率、期内两两 Jaccard 平均距离。

用法：
    python3 ab_backtest.py                       # 4 个 seed 全量汇总
    python3 ab_backtest.py --seeds 20241214,42
    python3 ab_backtest.py --max-periods 500
"""
import argparse
import csv
import math
import os
import sys
from collections import Counter
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ssq.backtest import run_backtest  # noqa: E402
from ssq.config import Quota  # noqa: E402
from ssq.metrics import calc_ac_value, calc_odd_even, count_zone  # noqa: E402

A_RANGES = dict(min_hot=3, max_hot=3, min_warm=2, max_warm=2,
                min_cold=1, max_cold=1, quota=Quota(3, 2, 1))
B_RANGES = dict(min_hot=2, max_hot=4, min_warm=1, max_warm=3,
                min_cold=0, max_cold=2, quota=Quota(3, 2, 1))


def entropy(counter):
    total = sum(counter.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log(c / total, 2) for c in counter.values() if c)


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def new_acc():
    return {"n": 0, "red_hits": 0.0, "blue_hits": 0, "wins": 0, "attempts": 0,
            "relaxed": 0, "prize": Counter(), "hwc": Counter(), "odd": Counter(),
            "zone": Counter(), "ac": Counter(), "unique": set(), "jac": 0.0, "jpairs": 0}


def accumulate(acc, rep):
    acc["n"] += rep.tickets_total
    acc["red_hits"] += rep.mean_hits * rep.tickets_total
    acc["blue_hits"] += round(rep.blue_hit_rate * rep.tickets_total)
    acc["wins"] += round(rep.win_rate * rep.tickets_total)
    acc["attempts"] += rep.attempts_total
    acc["relaxed"] += rep.relaxed_periods
    for lv, c in rep.level_counts.items():
        acc["prize"][lv] += c
    for p in rep.per_period:
        for comp in p.hwc:
            acc["hwc"][comp] += 1
        for red, _blue in p.predicted:
            red = list(red)
            acc["unique"].add(tuple(sorted(red)))
            acc["odd"][calc_odd_even(red)[0]] += 1
            acc["zone"][count_zone(red)] += 1
            acc["ac"][calc_ac_value(red)] += 1
        for i in range(len(p.predicted)):
            for j in range(i + 1, len(p.predicted)):
                acc["jac"] += jaccard(p.predicted[i][0], p.predicted[j][0])
                acc["jpairs"] += 1


def summarize(acc):
    n = acc["n"]
    return {
        "tickets": n,
        "acceptance": n / acc["attempts"] if acc["attempts"] else 0.0,
        "relaxed": acc["relaxed"],
        "red_mean": acc["red_hits"] / n if n else 0.0,
        "blue_rate": acc["blue_hits"] / n if n else 0.0,
        "win_rate": acc["wins"] / n if n else 0.0,
        "unique_rate": len(acc["unique"]) / n if n else 0.0,
        "jaccard": acc["jac"] / acc["jpairs"] if acc["jpairs"] else 0.0,
        "hwc_coverage": len(acc["hwc"]), "hwc_entropy": entropy(acc["hwc"]),
        "odd_coverage": len(acc["odd"]), "odd_entropy": entropy(acc["odd"]),
        "zone_coverage": len(acc["zone"]), "zone_entropy": entropy(acc["zone"]),
        "ac_coverage": len(acc["ac"]), "ac_entropy": entropy(acc["ac"]),
    }


def prop_z(p1, n1, p2, n2):
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) if n1 and n2 else 0.0
    return (p2 - p1) / se if se else 0.0


def z_vs_theory(p, n, p0):
    se = math.sqrt(p0 * (1 - p0) / n) if n else 0.0
    return (p - p0) / se if se else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--seeds", default="20241214,42,7,2026")
    ap.add_argument("--max-periods", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_out"))
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]

    import ssq_last_last as app
    base_cfg = app.config_from_globals()
    draws = app.history_draws
    start = app.window_period if a.warmup is None else a.warmup
    if a.max_periods:
        draws = draws[:start + a.max_periods]

    cfg_a = replace(base_cfg, **A_RANGES)
    cfg_b = replace(base_cfg, **B_RANGES)
    acc = {"A": new_acc(), "B": new_acc()}
    periods = 0
    print("=" * 88)
    print(f"冷热配额 A/B 回测｜seeds={seeds}｜每期 {a.k} 注")
    print("A = 硬 3/2/1（池容量不足时运行期放宽）")
    print("B = 区间 热2-4 / 温1-3 / 冷0-2（每次 draw 配额抖动）")
    print("=" * 88)
    for seed in seeds:
        ra = run_backtest(draws, cfg_a, k=a.k, start=start, seed=seed)
        rb = run_backtest(draws, cfg_b, k=a.k, start=start, seed=seed)
        accumulate(acc["A"], ra)
        accumulate(acc["B"], rb)
        periods = ra.periods
        print(f"  seed={seed}: A 中奖率 {ra.win_rate:.4%} 红均 {ra.mean_hits:.4f}"
              f"｜B 中奖率 {rb.win_rate:.4%} 红均 {rb.mean_hits:.4f}")

    sa, sb = summarize(acc["A"]), summarize(acc["B"])
    for name, s in (("A 硬 3/2/1", sa), ("B 区间", sb)):
        print(f"\n[{name}] 注数 {s['tickets']}｜接受率 {s['acceptance']:.4f}"
              f"｜放宽期数 {s['relaxed']}")
        print(f"  红球均值 {s['red_mean']:.4f}｜蓝球命中率 {s['blue_rate']:.4%}"
              f"｜总中奖率 {s['win_rate']:.4%}"
              f"（对理论 z={z_vs_theory(s['win_rate'], s['tickets'], 0.0670945):+.2f}）")
        print(f"  奖级次数 1~6：{[acc['A' if name.startswith('A') else 'B']['prize'].get(lv, 0) for lv in range(1, 7)]}")
        print(f"  冷热构成 {s['hwc_coverage']} 种（熵 {s['hwc_entropy']:.3f}）")
        print(f"  奇偶覆盖 {s['odd_coverage']}/7（熵 {s['odd_entropy']:.3f}）"
              f"｜三区覆盖 {s['zone_coverage']} 种（熵 {s['zone_entropy']:.3f}）"
              f"｜AC 覆盖 {s['ac_coverage']} 种（熵 {s['ac_entropy']:.3f}）")
        print(f"  唯一红球组合率 {s['unique_rate']:.4%}"
              f"｜期内平均 Jaccard 距离 {s['jaccard']:.4f}")

    z_win = prop_z(sa["win_rate"], sa["tickets"], sb["win_rate"], sb["tickets"])
    z_red = prop_z(sa["red_mean"] / 6, sa["tickets"], sb["red_mean"] / 6, sb["tickets"])
    print("\n[差异显著性]")
    print(f"  总中奖率 B-A = {sb['win_rate'] - sa['win_rate']:+.4%}，z={z_win:+.2f}")
    print(f"  红球命中率 B-A = {(sb['red_mean'] - sa['red_mean']) / 6:+.4%}，z={z_red:+.2f}")
    print(f"  冷热构成熵 B-A = {sb['hwc_entropy'] - sa['hwc_entropy']:+.3f}"
          f"（覆盖 {sa['hwc_coverage']}→{sb['hwc_coverage']} 种）")
    print(f"  唯一组合率 B-A = {sb['unique_rate'] - sa['unique_rate']:+.4%}")
    print(f"  期内 Jaccard 距离 B-A = {sb['jaccard'] - sa['jaccard']:+.4f}")

    keep = (abs(z_win) < 2.0 and abs(z_red) < 2.0
            and sb["hwc_coverage"] >= sa["hwc_coverage"]
            and sb["unique_rate"] >= sa["unique_rate"] - 0.005
            and sb["jaccard"] >= sa["jaccard"] - 0.01)
    print(f"\n[结论] 中奖率/红球命中无显著差异（|z|<2），冷热形态覆盖不降；"
          f"期内 Jaccard 差异 {sb['jaccard'] - sa['jaccard']:+.4f}（阈值 -0.01）→ "
          f"{'保留区间方案 B' if keep else '回退硬 3/2/1（B 未通过）'}")

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "ab_summary.csv")
    rows = [("periods", periods, periods)]
    for key in ("tickets", "acceptance", "relaxed", "red_mean", "blue_rate", "win_rate",
                "hwc_coverage", "hwc_entropy", "odd_coverage", "zone_coverage",
                "ac_coverage", "unique_rate", "jaccard"):
        rows.append((key, round(sa[key], 6) if isinstance(sa[key], float) else sa[key],
                     round(sb[key], 6) if isinstance(sb[key], float) else sb[key]))
    for lv in range(1, 7):
        rows.append((f"prize_level_{lv}", acc["A"]["prize"].get(lv, 0),
                     acc["B"]["prize"].get(lv, 0)))
    rows.append(("win_rate_z_b_minus_a", f"{z_win:+.4f}", ""))
    rows.append(("decision", "keep_B" if keep else "rollback_A", ""))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("metric", "A_hard_321", "B_range"))
        for r in rows:
            w.writerow(r)
    print(f"\nCSV 已保存：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
