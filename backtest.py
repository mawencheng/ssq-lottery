#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双色球 walk-forward 回测（P0）。

口径：
  1. 对每个目标期 t，只用 draws[:t]（第 t 期之前的数据）重建遗漏/冷热/高频特征；
  2. 复用主程序同一套生成/校验逻辑（ssq.generator.generate + 参数区配置）产出 k 注；
  3. 与 draws[t] 真实开奖比对，统计红球命中数分布、蓝球命中率、六奖级次数；
  4. 同注数均匀随机基线（6 红 1..33 + 1 蓝 1..16）并排对比；
  5. 逐期明细与汇总结果落 CSV（默认 backtest_out/）。

用法：
    python3 backtest.py                       # 默认 3 注/期，预热 43 期
    python3 backtest.py --k 5 --seed 42
    python3 backtest.py --draws draws.csv --out backtest_out

注意：开奖完全随机，单注命中数恒为超几何分布。回测用于验证实现无泄漏、无偏，
不能证明选号策略优于随机。
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def load_periods(path):
    """读取 draws.csv 的期号列（与 load_draws_csv 的行序一一对应）。"""
    out = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for cells in reader:
            if cells and cells[0].strip():
                out.append(int(cells[0]))
    return out


def parse_args():
    ap = argparse.ArgumentParser(description="双色球 walk-forward 回测")
    ap.add_argument("--draws", default=os.path.join(HERE, "draws.csv"),
                    help="历史数据 CSV（默认 draws.csv）")
    ap.add_argument("--k", type=int, default=None,
                    help="每期生成注数（默认取参数区 generate_count）")
    ap.add_argument("--warmup", type=int, default=None,
                    help="预热期数：前 N 期只作历史，从第 N+1 期开始回测（默认遗漏窗口 43）")
    ap.add_argument("--seed", type=int, default=20241214,
                    help="随机种子（生成器与基线同源，默认 20241214）")
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_out"),
                    help="CSV 输出目录（默认 backtest_out/）")
    return ap.parse_args()


def main():
    a = parse_args()
    if not os.path.exists(a.draws):
        print(f"❌ 找不到历史数据文件：{a.draws}")
        return 2
    os.environ["SSQ_DRAWS"] = os.path.abspath(a.draws)

    import ssq_last_last as app
    from ssq.backtest import (run_backtest, run_random_baseline, write_periods_csv,
                              write_summary_csv)
    from ssq.probability import LEVEL_NAMES, TOTAL, total_win_fraction

    draws = app.history_draws
    periods = load_periods(a.draws)
    if len(periods) != len(draws):
        print(f"❌ 期号列与数据行数不一致：{len(periods)} vs {len(draws)}")
        return 2

    k = app.generate_count if a.k is None else int(a.k)
    warmup = app.window_period if a.warmup is None else int(a.warmup)
    start = max(1, warmup)
    if start >= len(draws):
        print(f"❌ 预热期数 {warmup} 不小于总期数 {len(draws)}，无法回测")
        return 2

    cfg = app.config_from_globals()
    print("=" * 96)
    print("双色球 walk-forward 回测（严格只用当期之前的数据）")
    print(f"每期注数 k={k}｜预热 {start} 期｜seed={a.seed}｜"
          f"AC过滤:{'开启' if cfg.enable_ac_filter else '关闭'}｜"
          f"高频硬校验:{'开启' if cfg.enable_recent_high_freq else '关闭'}｜"
          f"去重:{'开启' if cfg.dedupe else '关闭'}")
    print(f"回测区间：第 {start + 1} 期 ~ 第 {len(draws)} 期"
          f"（期号 {periods[start]} ~ {periods[-1]}）")
    print("=" * 96)

    gen = run_backtest(draws, cfg, k=k, start=start, seed=a.seed)
    base = run_random_baseline(draws, k=k, start=start, seed=a.seed,
                               counts=[len(p.hits) for p in gen.per_period])

    for w in gen.warnings[:5]:
        print(f"⚠️ {w}")
    if len(gen.warnings) > 5:
        print(f"⚠️ ……另有 {len(gen.warnings) - 5} 条生成不足告警")

    print(f"\n期数 {gen.periods}｜生成注数 {gen.tickets_total}｜"
          f"随机基线注数 {base.tickets_total}｜接受率 {gen.acceptance_rate:.4f}"
          f"｜运行期放宽 {gen.relaxed_periods} 期")

    print("\n【红球命中数分布】（每注与当期真实红球的交集个数）")
    head = f"{'命中':<6}{'生成':<12}{'生成占比':<12}{'基线占比':<12}{'理论占比':<12}"
    print(head)
    print("-" * 60)
    for h in range(0, 7):
        gc = sum(1 for p in gen.per_period for v in p.hits if v == h)
        bc = sum(1 for p in base.per_period for v in p.hits if v == h)
        print(f"{h:<6}{gc:<12}{gen.hit_dist.get(h, 0.0):<12.4%}"
              f"{base.hit_dist.get(h, 0.0):<12.4%}{gen.expected.get(h, 0.0):<12.4%}")

    print("\n【命中与蓝球】")
    print(f"{'指标':<14}{'生成器':<16}{'随机基线':<16}{'理论':<16}")
    print("-" * 62)
    e_mean = sum(h * p for h, p in gen.expected.items())
    print(f"{'红球平均命中':<14}{gen.mean_hits:<16.4f}{base.mean_hits:<16.4f}{e_mean:<16.4f}")
    print(f"{'红球 z':<14}{gen.z:<+16.2f}{base.z:<+16.2f}{0.0:<+16.2f}")
    print(f"{'蓝球命中率':<14}{gen.blue_hit_rate:<16.4%}{base.blue_hit_rate:<16.4%}"
          f"{gen.blue_expected_rate:<16.4%}")
    print(f"{'蓝球 z':<14}{gen.blue_z:<+16.2f}{base.blue_z:<+16.2f}{0.0:<+16.2f}")
    print(f"{'总中奖率':<14}{gen.win_rate:<16.4%}{base.win_rate:<16.4%}"
          f"{gen.expected_win_rate:<16.4%}")

    print("\n【奖级次数】（生成器 / 随机基线 / 理论期望）")
    print(f"{'奖级':<8}{'规则':<22}{'生成器':<10}{'基线':<10}{'理论期望':<12}")
    print("-" * 66)
    from ssq.probability import LEVEL_RULES
    for lv in range(1, 7):
        print(f"{LEVEL_NAMES[lv]:<8}{LEVEL_RULES[lv]:<22}"
              f"{gen.level_counts.get(lv, 0):<10}{base.level_counts.get(lv, 0):<10}"
              f"{gen.expected_level_counts.get(lv, 0.0):<12.4f}")

    print("\n【结论】")
    print(f"  - 生成器红球平均命中 {gen.mean_hits:.4f}，理论 {e_mean:.4f}，z={gen.z:+.2f}；"
          f"基线 {base.mean_hits:.4f}（z={base.z:+.2f}）。")
    print(f"  - 蓝球命中率 {gen.blue_hit_rate:.4%}，理论 {gen.blue_expected_rate:.4%}，"
          f"z={gen.blue_z:+.2f}；基线 {base.blue_hit_rate:.4%}。")
    print(f"  - 总中奖率 {gen.win_rate:.4%}，理论 {float(total_win_fraction()):.4%}；"
          f"基线 {base.win_rate:.4%}。")
    print(f"  - 一/二等奖理论期望仅 {gen.expected_level_counts[1]:.4f}/"
          f"{gen.expected_level_counts[2]:.4f} 次，回测期数不足以观测；"
          f"低奖级（五/六等奖）次数才具参考性。")
    print("  - 单注命中数恒为超几何分布（样本空间 17,721,088），与选号策略无关；"
          "回测只验证无泄漏、无偏，不能证明策略优于随机。")

    os.makedirs(a.out, exist_ok=True)
    p1 = write_periods_csv(gen, os.path.join(a.out, "backtest_periods.csv"), periods)
    p2 = write_summary_csv(gen, os.path.join(a.out, "backtest_summary.csv"), base)
    print(f"\nCSV 已保存：\n  - {p1}\n  - {p2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
