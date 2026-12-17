#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""号码级在线学习 CLI（只做分析/回测，不改动默认生成逻辑）。

用法：
    python3 online_learning.py                      # 全量 walk-forward
    python3 online_learning.py --warmup 200         # 预热 200 期
    python3 online_learning.py --no-tickets         # 跳过 3 注模拟
    python3 online_learning.py --draws draws.csv --seed 0

口径：第 t 期只用 draws[:t]（最多回看 100 期）造特征并预测，预测后才用 draws[t]
更新权重；预热期之前的样本只用于初始化标准化统计。
"""
import argparse
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ssq.data import DataError, load_draws_csv  # noqa: E402
from ssq.learning import (FEATURE_NAMES, run_walk_forward,  # noqa: E402
                          simulate_tickets)


def main() -> int:
    ap = argparse.ArgumentParser(description="号码级在线学习（walk-forward，仅分析）")
    ap.add_argument("--draws", default=os.environ.get("SSQ_DRAWS")
                    or os.path.join(_HERE, "draws.csv"))
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tickets", type=int, default=3)
    ap.add_argument("--no-tickets", action="store_true")
    args = ap.parse_args()

    try:
        draws = load_draws_csv(args.draws)
    except DataError as exc:
        print(f"❌ 历史数据错误：{exc}")
        return 2

    print("=" * 74)
    print("号码级在线学习（逻辑回归 + L2，逐期 walk-forward；仅分析，不参与生成）")
    print("=" * 74)
    print(f"数据：{len(draws)} 期｜预热：{args.warmup} 期｜lr={args.lr}｜L2={args.l2}｜seed={args.seed}")
    print(f"特征 {len(FEATURE_NAMES)} 个：{' '.join(FEATURE_NAMES)}")
    print("防泄漏：第 t 期特征只取 draws[:t]（最多回看 100 期），预测后才用 draws[t] 更新权重")

    res = run_walk_forward(draws, warmup=args.warmup, lr=args.lr, l2=args.l2, seed=args.seed)
    s = res.summary()
    if not s.get("n_periods"):
        print("❌ 数据量不足预热期，无法评估")
        return 1

    print("-" * 74)
    print(f"评估区间：第 {res.periods[0] + 1}~{res.periods[-1] + 1} 期，共 {s['n_periods']} 期"
          f"（每期 33 个二分类样本，合计 {s['n_periods'] * 33} 个）")
    print(f"AUC（逐期均值）：{s['auc_mean']:.4f}  95%CI[{s['auc_ci'][0]:.4f}, {s['auc_ci'][1]:.4f}]"
          f"  z={s['auc_z']:+.2f}  p={s['auc_p']:.3f}（基准 0.5）")
    p0 = 6.0 / 33.0
    const_ll = -(p0 * math.log(p0) + (1 - p0) * math.log(1 - p0))
    print(f"Log loss：{s['logloss']:.5f}（常数基准 {const_ll:.5f}＝始终预测 6/33；越接近越无信息）")
    print(f"top6 命中：均值 {s['hits_mean']:.4f}  z={s['hits_z']:+.2f}  p={s['hits_p']:.3f}"
          f"（随机期望 {s['hits_base']:.4f}）")

    print("\n【top6 命中分布】")
    print("  命中数  期数    占比     随机期望占比")
    from math import comb
    total = comb(33, 6)
    for k in range(7):
        cnt = s["hits_dist"][k]
        exp = comb(6, k) * comb(27, 6 - k) / total
        print(f"    {k}    {cnt:5d}  {cnt / s['n_periods'] * 100:6.2f}%   {exp * 100:6.2f}%")

    if res.model is not None:
        print("\n【学到的权重】（标准化特征，正=更可能命中）")
        pairs = sorted(zip(FEATURE_NAMES, res.model.w), key=lambda x: -abs(x[1]))
        print("  " + "  ".join(f"{n}={w:+.3f}" for n, w in pairs)
              + f"  bias={res.model.b:+.3f}")

    if not args.no_tickets:
        t = simulate_tickets(res, draws, tickets=args.tickets, seed=args.seed + 1)
        print(f"\n【{args.tickets} 注/期模拟】共 {t['tickets']} 注（第 1 注=模型 top6，其余按概率加权，蓝球均匀随机）")
        print("  奖级   实际次数   随机期望")
        for lv in range(1, 7):
            print(f"    {lv}     {t['counts'].get(lv, 0):6d}   {t['expected'][lv]:8.2f}")
        print(f"  未中奖   {t['counts'].get(None, 0):6d}")
        print(f"  总中奖率 {t['win_rate'] * 100:.3f}%（随机 {t['expected_win_rate'] * 100:.3f}%）")

    print("\n【结论】")
    if s["auc_p"] < 0.05 and s["auc_z"] > 0:
        print("  AUC 显著高于 0.5：存在可复现的弱信号，建议先扩大样本/换时间窗复验，再谈接入生成器。")
    else:
        print("  没有可用信号：AUC 与 0.5 无显著差异，top6 命中与随机期望一致；")
        print("  按约定不调参硬凑，学习模块保持「分析工具」定位，不接入默认生成器。")
    print("\n⚠️ 开奖完全随机；本工具只检验历史统计是否存在可利用结构，不构成预测。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
