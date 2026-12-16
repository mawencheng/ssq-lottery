#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方案 C A/B 回测：当前默认 v3 vs 方案 C（放宽和值 / 连号 / 冷热 / 奇偶）。

A = v3 默认：和值 60–130、连号 2 组/最长 2、冷热 2-4/1-3/0-2、奇偶 2–4
B = 方案 C  ：和值 40–150、连号 3 组/最长 3、冷热 1-6/0-4/0-3、奇偶 1–5
其余保持不变：AC 6–10、三区每区 0–4、上期重号 0–2、高频阈值 9 至少 1 个、去重开启。

对比口径（A/B 只用截至 2026143 的 2101 期 draws.csv）：
  - 联合覆盖率：walk-forward 逐期用 draws[:t] 建上下文，看 draws[t] 是否通过全部红球谓词；
  - 合法空间：最新一期上下文下全量枚举 C(33,6)；
  - 形态熵：4 seed 回测生成注的 冷热 / 奇偶 / 三区 / AC / 连号 构成香农熵；
  - 唯一组合率与总中奖率（4 seed 汇总，同注数随机基线对照）。
2026144（红 10 13 27 30 31 32 + 蓝 08）只做 holdout 验证，不参与任何调参。

用法：
    python3 ab_relax.py                          # 4 个 seed 全量汇总
    python3 ab_relax.py --seeds 20241214,42
    python3 ab_relax.py --max-periods 500
"""
import argparse
import csv
import itertools
import math
import os
import sys
from collections import Counter
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ssq.backtest import run_backtest  # noqa: E402
from ssq.constraints import RED_CODES, build_red_predicates, check_red  # noqa: E402
from ssq.metrics import (calc_ac_value, calc_odd_even, count_consecutive_groups,  # noqa: E402
                         count_zone)

V3 = dict(min_sum=60, max_sum=130, max_consec_group=2, max_consec_len=2,
          min_hot=2, max_hot=4, min_warm=1, max_warm=3, min_cold=0, max_cold=2,
          min_odd=2, max_odd=4, min_even=2, max_even=4)

HOLDOUT_PERIOD = "2026144"
HOLDOUT_RED = (10, 13, 27, 30, 31, 32)
HOLDOUT_BLUE = 8


def entropy(counter):
    total = sum(counter.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log(c / total, 2) for c in counter.values() if c)


def new_acc():
    return {"n": 0, "red_hits": 0.0, "blue_hits": 0, "wins": 0, "attempts": 0,
            "hwc": Counter(), "odd": Counter(), "zone": Counter(), "ac": Counter(),
            "consec": Counter(), "unique": set(), "prize": Counter()}


def accumulate(acc, rep):
    acc["n"] += rep.tickets_total
    acc["red_hits"] += rep.mean_hits * rep.tickets_total
    acc["blue_hits"] += round(rep.blue_hit_rate * rep.tickets_total)
    acc["wins"] += round(rep.win_rate * rep.tickets_total)
    acc["attempts"] += rep.attempts_total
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
            acc["consec"][count_consecutive_groups(red)] += 1


def summarize(acc):
    n = acc["n"]
    ents = {k: entropy(acc[k]) for k in ("hwc", "odd", "zone", "ac", "consec")}
    return {
        "tickets": n,
        "acceptance": n / acc["attempts"] if acc["attempts"] else 0.0,
        "red_mean": acc["red_hits"] / n if n else 0.0,
        "blue_rate": acc["blue_hits"] / n if n else 0.0,
        "win_rate": acc["wins"] / n if n else 0.0,
        "unique_rate": len(acc["unique"]) / n if n else 0.0,
        "entropy": ents,
        "entropy_sum": sum(ents.values()),
        "coverage": {k: len(acc[k]) for k in ("hwc", "odd", "zone", "ac", "consec")},
    }


def coverage(draws, cfg, start):
    """walk-forward 覆盖率：draws[t] 是否通过 t 之前数据建的红球谓词。

    返回全部 9 条谓词的联合覆盖率 joint，以及本轮放宽的 4 条
    （奇偶/连号/和值/冷热）的联合覆盖率 joint_relaxed。
    """
    preds = build_red_predicates(cfg)
    relaxed = ("RED_ODD_EVEN", "RED_CONSEC", "RED_SUM", "RED_HWC")
    per = Counter()
    joint = joint_relaxed = 0
    n = 0
    for t in range(start, len(draws)):
        ctx = app.build_context(draws[:t], cfg)
        red = tuple(sorted(draws[t][0]))
        n += 1
        ok_all = ok_relaxed = True
        for code, p in zip(RED_CODES, preds):
            ok = p(red, ctx).ok
            if ok:
                per[code] += 1
            else:
                ok_all = False
                if code in relaxed:
                    ok_relaxed = False
        joint += ok_all
        joint_relaxed += ok_relaxed
    return {"periods": n, "joint": joint / n if n else 0.0,
            "joint_relaxed": joint_relaxed / n if n else 0.0, "per_code": per}


def valid_space_size(cfg, ctx):
    """全量枚举 C(33,6)，统计通过全部硬约束的合法空间大小。"""
    preds = build_red_predicates(cfg)
    return sum(1 for comb in itertools.combinations(range(1, 34), 6)
               if check_red(comb, ctx, preds) is None)


def holdout_check(cfg, name, ctx):
    """holdout 单期逐条判定（只验证，不参与调参）。"""
    preds = build_red_predicates(cfg)
    rows = []
    for code, p in zip(RED_CODES, preds):
        c = p(HOLDOUT_RED, ctx)
        detail = {k: v for k, v in c.detail.items() if k in
                  ("odd", "even", "zone", "repeat", "groups", "len", "max",
                   "sum", "range", "ac", "hot", "warm", "cold", "hit", "need")}
        rows.append((code, c.ok, detail))
    blue_ok = cfg.blue_min <= HOLDOUT_BLUE <= cfg.blue_max
    return {"name": name, "rows": rows, "blue_ok": blue_ok,
            "all_ok": all(ok for _c, ok, _d in rows) and blue_ok}


def prop_z(p1, n1, p2, n2):
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) if n1 and n2 else 0.0
    return (p2 - p1) / se if se else 0.0


def z_vs_theory(p, n, p0=0.0670945):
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

    global app
    import ssq_last_last as app
    base_cfg = app.config_from_globals()
    draws = app.history_draws
    start = app.window_period if a.warmup is None else a.warmup
    if a.max_periods:
        draws = draws[:start + a.max_periods]

    cfg_a = replace(base_cfg, **V3).resolve()
    cfg_b = base_cfg

    ctx_now_a = app.build_context(draws, cfg_a)
    ctx_now_b = app.build_context(draws, cfg_b)
    cov_a = coverage(draws, cfg_a, start)
    cov_b = coverage(draws, cfg_b, start)
    space_a = valid_space_size(cfg_a, ctx_now_a)
    space_b = valid_space_size(cfg_b, ctx_now_b)

    acc = {"A": new_acc(), "B": new_acc()}
    periods = 0
    print("=" * 92)
    print(f"方案 C A/B 回测｜seeds={seeds}｜每期 {a.k} 注｜预热 {start} 期")
    print("A = v3 默认（和值60–130 / 连号2组最长2 / 冷热2-4/1-3/0-2 / 奇偶2–4）")
    print("B = 方案 C （和值40–150 / 连号3组最长3 / 冷热1-6/0-4/0-3 / 奇偶1–5）")
    print("=" * 92)
    for seed in seeds:
        ra = run_backtest(draws, cfg_a, k=a.k, start=start, seed=seed)
        rb = run_backtest(draws, cfg_b, k=a.k, start=start, seed=seed)
        accumulate(acc["A"], ra)
        accumulate(acc["B"], rb)
        periods = ra.periods
        print(f"  seed={seed}: A 中奖率 {ra.win_rate:.4%} 红均 {ra.mean_hits:.4f}"
              f"｜B 中奖率 {rb.win_rate:.4%} 红均 {rb.mean_hits:.4f}")

    sa, sb = summarize(acc["A"]), summarize(acc["B"])
    labels = {"A": "A v3 默认", "B": "B 方案 C"}
    for key, s, cov, space in (("A", sa, cov_a, space_a), ("B", sb, cov_b, space_b)):
        print(f"\n[{labels[key]}] 注数 {s['tickets']}｜接受率 {s['acceptance']:.4f}"
              f"｜联合覆盖率 {cov['joint']:.2%}（9条全约束）"
              f"｜放宽4条联合 {cov['joint_relaxed']:.2%}")
        print(f"  单项覆盖：" + "｜".join(
            f"{c.replace('RED_', '')} {cov['per_code'][c] / cov['periods']:.2%}"
            for c in RED_CODES))
        print(f"  合法空间 {space:,}｜唯一组合率 {s['unique_rate']:.4%}"
              f"｜总中奖率 {s['win_rate']:.4%}"
              f"（对理论 z={z_vs_theory(s['win_rate'], s['tickets']):+.2f}）")
        print(f"  形态熵 合计 {s['entropy_sum']:.3f}｜" + "｜".join(
            f"{k} {v:.3f}({s['coverage'][k]}种)" for k, v in s["entropy"].items()))
        print(f"  红球平均命中 {s['red_mean']:.4f}｜蓝球命中率 {s['blue_rate']:.4%}"
              f"｜奖级次数 {[acc[key]['prize'].get(lv, 0) for lv in range(1, 7)]}")

    z_win = prop_z(sa["win_rate"], sa["tickets"], sb["win_rate"], sb["tickets"])
    z_red = prop_z(sa["red_mean"] / 6, sa["tickets"], sb["red_mean"] / 6, sb["tickets"])
    print("\n[差异（B 方案 C − A v3）]")
    print(f"  联合覆盖率 {cov_b['joint'] - cov_a['joint']:+.2%}"
          f"（9条全约束 {cov_a['joint']:.2%} → {cov_b['joint']:.2%}）"
          f"｜放宽4条 {cov_a['joint_relaxed']:.2%} → {cov_b['joint_relaxed']:.2%}")
    print(f"  合法空间 {space_a:,} → {space_b:,}（{space_b / space_a - 1:+.2%}）")
    print(f"  形态熵 {sa['entropy_sum']:.3f} → {sb['entropy_sum']:.3f}"
          f"（{sb['entropy_sum'] - sa['entropy_sum']:+.3f}）")
    print(f"  唯一组合率 {sb['unique_rate'] - sa['unique_rate']:+.4%}")
    print(f"  总中奖率 {sb['win_rate'] - sa['win_rate']:+.4%}，z={z_win:+.2f}"
          f"｜红球命中 {sb['red_mean'] - sa['red_mean']:+.4f}，z={z_red:+.2f}")

    # holdout：2026144 只做验证
    print("\n[holdout 验证] 2026144 红 10 13 27 30 31 32 + 蓝 08（不参与调参）")
    hold = {}
    for key, cfg in (("A", cfg_a), ("B", cfg_b)):
        h = holdout_check(cfg, labels[key], app.build_context(draws, cfg))
        hold[key] = h
        bad = [c for c, ok, _d in h["rows"] if not ok]
        print(f"  {labels[key]}：{'全部通过' if h['all_ok'] else '被挡：' + ','.join(bad)}"
              f"（蓝球{'通过' if h['blue_ok'] else '不通过'}）")
        for code, ok, detail in h["rows"]:
            if not ok:
                print(f"    - {code} 不通过 {detail}")

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "ab_relax_summary.csv")
    rows = [("periods", periods, periods),
            ("joint_coverage", round(cov_a["joint"], 6), round(cov_b["joint"], 6)),
            ("joint_coverage_relaxed4",
             round(cov_a["joint_relaxed"], 6), round(cov_b["joint_relaxed"], 6)),
            ("valid_space", space_a, space_b),
            ("entropy_sum", round(sa["entropy_sum"], 6), round(sb["entropy_sum"], 6)),
            ("hwc_entropy", round(sa["entropy"]["hwc"], 6), round(sb["entropy"]["hwc"], 6)),
            ("odd_entropy", round(sa["entropy"]["odd"], 6), round(sb["entropy"]["odd"], 6)),
            ("zone_entropy", round(sa["entropy"]["zone"], 6), round(sb["entropy"]["zone"], 6)),
            ("ac_entropy", round(sa["entropy"]["ac"], 6), round(sb["entropy"]["ac"], 6)),
            ("consec_entropy", round(sa["entropy"]["consec"], 6), round(sb["entropy"]["consec"], 6)),
            ("tickets", sa["tickets"], sb["tickets"]),
            ("acceptance", round(sa["acceptance"], 6), round(sb["acceptance"], 6)),
            ("red_mean", round(sa["red_mean"], 6), round(sb["red_mean"], 6)),
            ("blue_rate", round(sa["blue_rate"], 6), round(sb["blue_rate"], 6)),
            ("win_rate", round(sa["win_rate"], 6), round(sb["win_rate"], 6)),
            ("unique_rate", round(sa["unique_rate"], 6), round(sb["unique_rate"], 6)),
            ("win_rate_z_b_minus_a", f"{z_win:+.4f}", ""),
            ("holdout_2026144_all_pass", hold["A"]["all_ok"], hold["B"]["all_ok"])]
    for code in RED_CODES:
        rows.append((f"coverage_{code}",
                     round(cov_a["per_code"][code] / cov_a["periods"], 6),
                     round(cov_b["per_code"][code] / cov_b["periods"], 6)))
    for lv in range(1, 7):
        rows.append((f"prize_level_{lv}", acc["A"]["prize"].get(lv, 0),
                     acc["B"]["prize"].get(lv, 0)))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("metric", "A_v3_default", "B_plan_c"))
        for r in rows:
            w.writerow(r)
    print(f"\nCSV 已保存：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
