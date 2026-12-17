#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""注间分散度 A/B：默认（关闭） vs ticket_overlap_max=1 + unique_blue。

只回测，不改默认参数；口径与 backtest.py 一致：第 t 期只用 draws[:t] 生成 k 注。
输出：总中奖率、唯一组合率、注间平均重合/Jaccard、接受率、0 注期数、红球命中 z。
"""
import argparse
import csv
import os
import statistics
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ssq_last_last as app  # noqa: E402
from ssq.backtest import run_backtest  # noqa: E402
from ssq.config import Config  # noqa: E402


def _overlap_stats(per_period):
    ov, jac = [], []
    for p in per_period:
        reds = [set(r) for r, _b in p.predicted]
        for i in range(len(reds)):
            for j in range(i + 1, len(reds)):
                inter = len(reds[i] & reds[j])
                union = len(reds[i] | reds[j])
                ov.append(inter)
                jac.append(inter / union if union else 0.0)
    return (statistics.mean(ov) if ov else 0.0, statistics.mean(jac) if jac else 0.0)


def _metrics(cfg, draws, k, start, seed):
    rep = run_backtest(draws, cfg, k=k, start=start, seed=seed)
    reds = [r for p in rep.per_period for r, _b in p.predicted]
    mean_ov, mean_jac = _overlap_stats(rep.per_period)
    zero = sum(1 for p in rep.per_period if len(p.predicted) < k)
    return {
        "tickets": rep.tickets_total,
        "win_rate": rep.win_rate,
        "unique_rate": len(set(reds)) / len(reds) if reds else 0.0,
        "overlap": mean_ov,
        "jaccard": mean_jac,
        "acceptance": rep.acceptance_rate,
        "zero_periods": zero,
        "periods": rep.periods,
        "mean_hits": rep.mean_hits,
        "z": rep.z,
        "blue_rate": rep.blue_hit_rate,
        "levels": rep.level_counts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="注间分散度 A/B（只回测）")
    ap.add_argument("--draws", default=os.environ.get("SSQ_DRAWS") or os.path.join(HERE, "draws.csv"))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--start", type=int, default=43)
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_out"))
    args = ap.parse_args()

    draws = app.history_draws
    base = app.config_from_globals()
    on = replace(base, ticket_overlap_max=1, unique_blue=True)
    arms = [("A 默认(关闭)", base), ("B 分散(重合≤1+蓝唯一)", on)]

    print("=" * 92)
    print(f"注间分散度 A/B｜{len(draws)} 期，回测区间第 {args.start + 1}~{len(draws)} 期，"
          f"每期 {args.k} 注，{args.seeds} seed")
    print("口径：第 t 期只用 draws[:t] 生成；两臂仅差 ticket_overlap_max / unique_blue")
    print("=" * 92)

    rows, agg = [], {}
    for name, cfg in arms:
        for seed in range(args.seeds):
            m = _metrics(cfg, draws, args.k, args.start, seed)
            rows.append((name, seed, m))
            agg.setdefault(name, []).append(m)

    header = f"{'方案':<22}{'seed':>5}{'中奖率':>9}{'唯一率':>8}{'重合':>7}{'Jaccard':>9}" \
             f"{'接受率':>8}{'0注期':>7}{'红球z':>7}"
    print("\n" + header)
    for name, seed, m in rows:
        print(f"{name:<22}{seed:>5}{m['win_rate'] * 100:>8.3f}%{m['unique_rate'] * 100:>7.2f}%"
              f"{m['overlap']:>7.2f}{m['jaccard']:>9.3f}{m['acceptance']:>8.3f}"
              f"{m['zero_periods']:>7}{m['z']:>+7.2f}")

    print(f"\n{'方案':<22}{'中奖率(均值)':>13}{'唯一率':>9}{'重合':>7}{'Jaccard':>9}"
          f"{'接受率':>8}{'0注期':>7}")
    for name, _cfg in arms:
        ms = agg[name]
        print(f"{name:<22}{statistics.mean(m['win_rate'] for m in ms) * 100:>12.3f}%"
              f"{statistics.mean(m['unique_rate'] for m in ms) * 100:>8.2f}%"
              f"{statistics.mean(m['overlap'] for m in ms):>7.2f}"
              f"{statistics.mean(m['jaccard'] for m in ms):>9.3f}"
              f"{statistics.mean(m['acceptance'] for m in ms):>8.3f}"
              f"{statistics.mean(m['zero_periods'] for m in ms):>7.1f}")

    # 逐 seed 配对：中奖率差（B − A）与显著性
    print("\n【配对差：B − A（同 seed）】")
    diffs = []
    for seed in range(args.seeds):
        a = next(m for n, s, m in rows if n.startswith("A") and s == seed)
        b = next(m for n, s, m in rows if n.startswith("B") and s == seed)
        d = b["win_rate"] - a["win_rate"]
        se = (a["win_rate"] * (1 - a["win_rate"]) / a["tickets"]
              + b["win_rate"] * (1 - b["win_rate"]) / b["tickets"]) ** 0.5
        z = d / se if se else 0.0
        diffs.append((d, z))
        print(f"  seed={seed}: Δ中奖率={d * 100:+.3f}pp  z={z:+.2f}")
    md = statistics.mean(d for d, _ in diffs)
    print(f"  4 seed 平均 Δ中奖率 = {md * 100:+.3f}pp；"
          f"重合 {statistics.mean(m['overlap'] for m in agg['A 默认(关闭)']):.2f} → "
          f"{statistics.mean(m['overlap'] for m in agg['B 分散(重合≤1+蓝唯一)']):.2f}，"
          f"Jaccard "
          f"{statistics.mean(m['jaccard'] for m in agg['A 默认(关闭)']):.3f} → "
          f"{statistics.mean(m['jaccard'] for m in agg['B 分散(重合≤1+蓝唯一)']):.3f}")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "ab_dispersion_summary.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "tickets", "win_rate", "unique_rate", "mean_overlap",
                    "mean_jaccard", "acceptance", "zero_ticket_periods", "periods",
                    "mean_hits", "z", "blue_hit_rate"])
        for name, seed, m in rows:
            w.writerow([name, seed, m["tickets"], round(m["win_rate"], 6),
                        round(m["unique_rate"], 6), round(m["overlap"], 4),
                        round(m["jaccard"], 4), round(m["acceptance"], 6),
                        m["zero_periods"], m["periods"], round(m["mean_hits"], 4),
                        round(m["z"], 4), round(m["blue_rate"], 6)])
    print(f"\n明细已写入 {path}")
    print("注：分散约束只改变注间相关性，不改变单注命中分布；中奖率差异应在 0 附近。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
