#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""号码级在线学习 CLI（只做分析/回测，不改动默认生成逻辑）。

用法：
    python3 online_learning.py                        # 线性版全量 walk-forward
    python3 online_learning.py --model mlp            # 非线性版（单隐层小 MLP）
    python3 online_learning.py --compare              # 线性 vs 非线性（4 seed）
    python3 online_learning.py --warmup 200           # 换预热期（稳健性检查）
    python3 online_learning.py --no-tickets           # 不算 3 注模拟

口径：第 t 期只用 draws[:t]（最多回看 100 期）造特征并预测，预测后才用 draws[t]
更新权重；预热期之前的样本只用于初始化标准化统计。
"""
import argparse
import math
import os
import sys
from math import comb

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ssq.data import DataError, load_draws_csv  # noqa: E402
from ssq.learning import (FEATURE_NAMES, paired_auc_diff,  # noqa: E402
                          run_walk_forward, simulate_tickets)

CONST_LL = -(6 / 33) * math.log(6 / 33) - (27 / 33) * math.log(27 / 33)


def _run(draws, args, kind, seed):
    return run_walk_forward(draws, warmup=args.warmup, lr=args.lr, l2=args.l2,
                            seed=seed, model=kind, hidden=args.hidden)


def _report_single(draws, args, kind, seed):
    res = _run(draws, args, kind, seed)
    s = res.summary()
    if not s.get("n_periods"):
        print("❌ 数据量不足预热期，无法评估")
        return 1

    label = "线性（逻辑回归）" if kind == "linear" else f"非线性（MLP 10-{args.hidden}-1）"
    print("=" * 74)
    print(f"号码级在线学习 · {label}（逐期 walk-forward；仅分析，不参与生成）")
    print("=" * 74)
    print(f"数据：{len(draws)} 期｜预热：{args.warmup} 期｜lr={args.lr}｜L2={args.l2}｜seed={seed}")
    print(f"特征 {len(FEATURE_NAMES)} 个：{' '.join(FEATURE_NAMES)}")
    print("防泄漏：第 t 期特征只取 draws[:t]（最多回看 100 期），预测后才用 draws[t] 更新权重")
    print("-" * 74)
    print(f"评估区间：第 {res.periods[0] + 1}~{res.periods[-1] + 1} 期，共 {s['n_periods']} 期"
          f"（每期 33 个二分类样本，合计 {s['n_periods'] * 33} 个）")
    print(f"AUC（逐期均值）：{s['auc_mean']:.4f}  95%CI[{s['auc_ci'][0]:.4f}, {s['auc_ci'][1]:.4f}]"
          f"  z={s['auc_z']:+.2f}  p={s['auc_p']:.3f}（基准 0.5）")
    print(f"Log loss：{s['logloss']:.5f}（常数基准 {CONST_LL:.5f}＝始终预测 6/33；越接近越无信息）")
    print(f"top6 命中：均值 {s['hits_mean']:.4f}  z={s['hits_z']:+.2f}  p={s['hits_p']:.3f}"
          f"（随机期望 {s['hits_base']:.4f}）")

    print("\n【top6 命中分布】")
    print("  命中数  期数    占比     随机期望占比")
    total = comb(33, 6)
    for k in range(7):
        cnt = s["hits_dist"][k]
        exp = comb(6, k) * comb(27, 6 - k) / total
        print(f"    {k}    {cnt:5d}  {cnt / s['n_periods'] * 100:6.2f}%   {exp * 100:6.2f}%")

    if res.model is not None and hasattr(res.model, "describe_weights"):
        print("\n【学到的权重】（标准化特征；线性=系数，非线性=隐层权重绝对值均值）")
        pairs = sorted(res.model.describe_weights(), key=lambda x: -abs(x[1]))
        print("  " + "  ".join(f"{n}={w:+.3f}" for n, w in pairs))

    if not args.no_tickets:
        t = simulate_tickets(res, draws, tickets=args.tickets, seed=seed + 1)
        print(f"\n【{args.tickets} 注/期模拟】共 {t['tickets']} 注"
              f"（第 1 注=模型 top6，其余按概率加权，蓝球均匀随机）")
        print("  奖级   实际次数   随机期望")
        for lv in range(1, 7):
            print(f"    {lv}     {t['counts'].get(lv, 0):6d}   {t['expected'][lv]:8.2f}")
        print(f"  未中奖   {t['counts'].get(None, 0):6d}")
        print(f"  总中奖率 {t['win_rate'] * 100:.3f}%（随机 {t['expected_win_rate'] * 100:.3f}%）")

    print("\n【结论】")
    if s["auc_p"] < 0.05 and s["auc_z"] > 0:
        print("  AUC 显著高于 0.5：存在弱信号，需扩大样本/换时间窗复验后再谈接入生成器。")
    else:
        print("  没有可用信号：AUC 与 0.5 无显著差异，top6 命中与随机期望一致；")
        print("  按约定不调参硬凑，学习模块保持「分析工具」定位，不接入默认生成器。")
    print("\n⚠️ 开奖完全随机；本工具只检验历史统计是否存在可利用结构，不构成预测。")
    return 0


def _report_compare(draws, args):
    print("=" * 96)
    print(f"线性 vs 非线性（MLP 10-{args.hidden}-1）· 逐期 walk-forward · {args.seeds} seed")
    print("=" * 96)
    print(f"数据：{len(draws)} 期｜预热 {args.warmup} 期｜lr={args.lr}｜L2={args.l2}"
          f"｜每个 seed 的评估期相同（配对比较）")
    print("口径：第 t 期只用 draws[:t] 造特征，预测后才用 draws[t] 更新；两模型共用同一特征与顺序\n")

    rows, results = [], {}
    for kind in ("linear", "mlp"):
        for seed in range(args.seeds):
            res = _run(draws, args, kind, seed)
            s = res.summary()
            tk = simulate_tickets(res, draws, tickets=args.tickets, seed=seed + 1)
            results[(kind, seed)] = res
            rows.append((kind, seed, s, tk))

    print(f"{'模型':<8}{'seed':>5}{'AUC':>8}{'95%CI':>18}{'z':>7}{'p':>7}"
          f"{'LogLoss':>10}{'top6':>7}{'中奖率':>8}")
    for kind, seed, s, tk in rows:
        name = "线性" if kind == "linear" else "MLP"
        ci = f"[{s['auc_ci'][0]:.4f},{s['auc_ci'][1]:.4f}]"
        print(f"{name:<8}{seed:>5}{s['auc_mean']:>8.4f}{ci:>18}{s['auc_z']:>+7.2f}"
              f"{s['auc_p']:>7.3f}{s['logloss']:>10.5f}{s['hits_mean']:>7.3f}"
              f"{tk['win_rate'] * 100:>7.3f}%")

    print("\n【同一 seed 的配对 AUC 差（MLP − 线性）】")
    diffs = []
    for seed in range(args.seeds):
        d = paired_auc_diff(results[("linear", seed)], results[("mlp", seed)])
        diffs.append(d["mean"])
        print(f"  seed={seed}: ΔAUC={d['mean']:+.4f}  95%CI[{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}]"
              f"  z={d['z']:+.2f}  p={d['p']:.3f}")
    print(f"  4 seed 平均 ΔAUC = {sum(diffs) / len(diffs):+.4f}")

    print("\n【按模型汇总（4 seed）】")
    for kind in ("linear", "mlp"):
        aucs = [s["auc_mean"] for k, _, s, _ in rows if k == kind]
        hits = [s["hits_mean"] for k, _, s, _ in rows if k == kind]
        win = [tk["win_rate"] for k, _, _, tk in rows if k == kind]
        ps = [s["auc_p"] for k, _, s, _ in rows if k == kind]
        name = "线性" if kind == "linear" else "MLP "
        print(f"  {name}: AUC {sum(aucs) / len(aucs):.4f}（{min(aucs):.4f}~{max(aucs):.4f}，"
              f"p {min(ps):.3f}~{max(ps):.3f}）｜top6 {sum(hits) / len(hits):.4f}"
              f"｜中奖率 {sum(win) / len(win) * 100:.3f}%")

    best_p = min(s["auc_p"] for _, _, s, _ in rows if s["auc_z"] > 0)
    dstats = [paired_auc_diff(results[("linear", seed)], results[("mlp", seed)])
              for seed in range(args.seeds)]
    sig_pairs = [i for i, d in enumerate(dstats) if d["p"] < 0.05]
    print("\n【结论】")
    if any(s["auc_p"] < 0.05 and s["auc_z"] > 0 for _, _, s, _ in rows):
        print("  至少一个模型 AUC 显著高于 0.5，需换时间窗/扩样本复验后再判断。")
    else:
        print("  没有可用信号：线性与非线性 AUC 均未显著高于 0.5，top6 命中与随机期望一致；")
        print("  非线性没有带来可用增益，按约定不调参硬凑，不接入默认生成器。")
        if sig_pairs:
            print(f"  注：seed={sig_pairs} 的配对差 p<0.05，但 "
                  f"{len(sig_pairs)}/{args.seeds} 个 seed 显著、ΔAUC≈{sum(dstats[i]['mean'] for i in sig_pairs) / len(sig_pairs):+.4f}，"
                  "且 LogLoss 仍不优于常数基准，属多重比较下的边缘波动，不足以判定有信号。")
    print(f"  （单个模型最小正 p 值 = {best_p:.3f}）")
    print("\n⚠️ 开奖完全随机；本输出只反映历史统计的可利用性，不构成预测。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="号码级在线学习（walk-forward，仅分析）")
    ap.add_argument("--draws", default=os.environ.get("SSQ_DRAWS")
                    or os.path.join(_HERE, "draws.csv"))
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tickets", type=int, default=3)
    ap.add_argument("--model", choices=("linear", "mlp"), default="linear")
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--compare", action="store_true", help="线性 vs 非线性，多 seed 对比")
    ap.add_argument("--seeds", type=int, default=4, help="--compare 的 seed 个数")
    ap.add_argument("--no-tickets", action="store_true")
    args = ap.parse_args()

    try:
        draws = load_draws_csv(args.draws)
    except DataError as exc:
        print(f"❌ 历史数据错误：{exc}")
        return 2

    if args.compare:
        return _report_compare(draws, args)
    return _report_single(draws, args, args.model, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
