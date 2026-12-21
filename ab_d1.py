#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D1 覆盖口径 A/B：C（v4 默认） vs D1（AC 5–10 / 重号 0–3 / 三区 0–5）。

只回测，不改默认参数。口径与 ab_relax.py 一致：
逐期 walk-forward 覆盖率、最新一期全量枚举合法空间、4 seed 生成器回测。
"""
import argparse
import csv
import itertools
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ssq_last_last as app  # noqa: E402
import ab_relax  # noqa: E402
from ab_relax import (accumulate, coverage, new_acc, prop_z,  # noqa: E402
                      summarize, valid_space_size)

ab_relax.app = app          # ab_relax 的 coverage() 通过模块级 app 取 build_context
from ssq.backtest import run_backtest  # noqa: E402
from ssq.config import Config  # noqa: E402
from ssq.constraints import RED_CODES  # noqa: E402

UNIVERSE = 1107568          # C(33,6)
SEEDS = [20241214, 42, 7, 2026]
CHANGED = ("RED_AC", "RED_REPEAT", "RED_ZONE")


def holdout(draws, cfg, taps=2):
    """最近 taps 期的 holdout 判定：只用该期之前的数据构建上下文。"""
    from ssq.constraints import build_red_predicates
    labels = [r[0] for r in csv.reader(open(os.path.join(HERE, "draws.csv"),
                                            encoding="utf-8"))][1:]
    print(f"\n【holdout：最近 {taps} 期逐条判定（仅用该期之前的数据，D1 口径）】")
    for t in range(len(draws) - taps, len(draws)):
        ctx = app.build_context(draws[:t], cfg)
        red = tuple(int(v) for v in draws[t][0])
        blue = int(draws[t][1])
        checks = [(p(red, ctx).code, p(red, ctx).ok) for p in build_red_predicates(cfg)]
        bad = [c for c, ok in checks if not ok]
        print(f"  {labels[t]}  红 {red} 蓝 {blue:02d}｜{len(checks) - len(bad)}/{len(checks)} 条通过"
              f"｜{'✅ 全部通过' if not bad else '❌ 未通过：' + ', '.join(bad)}")
        print("     " + " ".join(f"{c.replace('RED_', '')}={'✓' if ok else '✗'}"
                                   for c, ok in checks))


def main() -> int:
    ap = argparse.ArgumentParser(description="D1 覆盖口径 A/B（只回测）")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--start", type=int, default=43)
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_out"))
    args = ap.parse_args()

    draws = app.history_draws
    d1 = app.config_from_globals()
    c = replace(d1, ac_min=6, max_zone_cnt=4, max_repeat=2)
    arms = [("C (v4)", c), ("D1", d1)]

    print("=" * 96)
    print(f"D1 覆盖口径 A/B｜{len(draws)} 期，回测区间第 {args.start + 1}~{len(draws)} 期"
          f"（{len(draws) - args.start} 期），{len(SEEDS)} seed，每期 {args.k} 注")
    print("=" * 96)

    rows, summary = [], {}
    for name, cfg in arms:
        cov = coverage(draws, cfg, args.start)
        ctx = app.build_context(draws, cfg)
        space = valid_space_size(cfg, ctx)
        acc = new_acc()
        win = 0
        zero = 0
        for seed in SEEDS:
            rep = run_backtest(draws, cfg, k=args.k, start=args.start, seed=seed)
            accumulate(acc, rep)
            win += rep.win_rate * rep.tickets_total
            zero += sum(1 for p in rep.per_period if len(p.predicted) < args.k)
        s = summarize(acc)
        s["win_rate"] = win / s["tickets"]
        s["zero"] = zero
        s["coverage"] = cov
        s["space"] = space
        summary[name] = s
        m = {
            "arm": name,
            "periods": cov["periods"],
            "joint9": cov["joint"],
            "joint_relaxed4": cov["joint_relaxed"],
            "space": space,
            "space_pct": space / UNIVERSE,
            "acceptance": s["acceptance"],
            "win_rate": s["win_rate"],
            "unique_rate": s["unique_rate"],
            "entropy": s["entropy_sum"],
            "zero_periods": zero,
            "red_mean": s["red_mean"],
            "blue_rate": s["blue_rate"],
            "tickets": s["tickets"],
        }
        for code in CHANGED:
            m[code] = cov["per_code"].get(code, 0) / cov["periods"]
        rows.append(m)

    hdr = (f"{'方案':<8}{'联合覆盖9':>10}{'放宽4条':>9}{'合法空间':>10}{'占全空间':>9}"
           f"{'形态熵':>8}{'接受率':>8}{'中奖率':>9}{'唯一率':>8}{'0注期':>7}")
    print("\n" + hdr)
    for m in rows:
        print(f"{m['arm']:<8}{m['joint9'] * 100:>9.2f}%{m['joint_relaxed4'] * 100:>8.2f}%"
              f"{m['space']:>10,}{m['space_pct'] * 100:>8.2f}%{m['entropy']:>8.3f}"
              f"{m['acceptance']:>8.3f}{m['win_rate'] * 100:>8.3f}%"
              f"{m['unique_rate'] * 100:>7.2f}%{m['zero_periods']:>7}")

    a, b = rows[0], rows[1]
    z = prop_z(a["win_rate"], a["tickets"], b["win_rate"], b["tickets"])
    print(f"\n【对比】联合覆盖率 {a['joint9'] * 100:.2f}% → {b['joint9'] * 100:.2f}%"
          f"（+{(b['joint9'] - a['joint9']) * 100:.2f}pp）")
    print(f"  合法空间 {a['space']:,} → {b['space']:,}"
          f"（+{(b['space'] / a['space'] - 1) * 100:.2f}%）")
    print(f"  接受率 {a['acceptance']:.4f} → {b['acceptance']:.4f}｜形态熵 "
          f"{a['entropy']:.3f} → {b['entropy']:.3f}")
    print(f"  中奖率 {a['win_rate'] * 100:.3f}% → {b['win_rate'] * 100:.3f}%"
          f"（Δ={(b['win_rate'] - a['win_rate']) * 100:+.3f}pp，z={z:+.2f}，"
          f"p={2 * (1 - 0.5 * (1 + __import__('math').erf(abs(z) / 2 ** 0.5))):.3f}）")
    print(f"  单条覆盖：AC {a['RED_AC'] * 100:.2f}%→{b['RED_AC'] * 100:.2f}%｜"
          f"重号 {a['RED_REPEAT'] * 100:.2f}%→{b['RED_REPEAT'] * 100:.2f}%｜"
          f"三区 {a['RED_ZONE'] * 100:.2f}%→{b['RED_ZONE'] * 100:.2f}%")
    print("  注：覆盖率是“历史期是否落在约束内”的口径指标，不是中奖率提升。")

    holdout(draws, d1, taps=2)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "ab_d1_summary.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for m in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()})
    print(f"\n明细已写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
