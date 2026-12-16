#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二阶段（大众度模块）独立验收口径。

不复用第一步的分布基线，只看三件事：
  1. 合法空间约束仍全部满足（生成注逐注通过全部硬约束，蓝球合法）；
  2. 大众度分布显著低于“均匀随机合法注”对照（z < -3）；
  3. 固定 seed 可复现（同 seed 输出一致，异 seed 不同）。

用法：python3 verify_mass_acceptance.py [--n 1000] [--pool 5000] [--seed 42]
"""
import argparse
import importlib.util
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    spec = importlib.util.spec_from_file_location("ssq_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=os.path.join(HERE, "ssq_last_last.py"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--pool", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baseline-n", type=int, default=20000)
    ap.add_argument("--z", type=float, default=-3.0)
    args = ap.parse_args()

    m = load(args.module)
    cfg = m.config_from_globals()
    ctx = m.build_context(m.history_draws, cfg)
    rm, bm = ctx.profile.red, ctx.profile.blue
    last = list(m.history_draws[-1][0])
    hf = set(ctx.profile.high_freq)
    preds = m.build_red_predicates(cfg)

    m.generate_count = args.n
    m.mass_candidate_pool = args.pool
    a = m.generate_tickets_scored(rm, bm, last, hf, seed=args.seed)
    b = m.generate_tickets_scored(rm, bm, last, hf, seed=args.seed)
    c = m.generate_tickets_scored(rm, bm, last, hf, seed=args.seed + 1)

    ok = True

    def check(cond, label, detail):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {label}  {detail}")

    mode = getattr(m, "PATTERN_MODE", "builtin")
    detail = (f"mode=skill（{getattr(m.PATTERN_SKILL, '__file__', '已加载')}）"
              if m.PATTERN_SKILL is not None
              else "mode=builtin（技能未加载，使用内置形态判定）")
    check(mode in ("skill", "builtin"), "形态判定可用", detail)
    check(len(a) == args.n, "产出规模", f"n={len(a)}")
    bad = [x for x in a if m.check_red(x[0], ctx, preds) is not None]
    check(not bad, "红球硬约束", f"违规 {len(bad)} 注")
    check(all(m.check_blue(x[1], bm) for x in a), "蓝球合法", "全部通过")

    bmean, bsd, bn = m.mass_baseline(cfg, ctx, n=args.baseline_n, seed=20241214)
    gm = statistics.mean(x[2] for x in a)
    z = (gm - bmean) / (bsd / math.sqrt(len(a))) if bsd > 0 else 0.0
    check(z <= args.z, "大众度显著更低",
          f"生成均值 {gm:.4f} vs 均匀基线 {bmean:.4f}±{bsd:.4f}（n={bn}），z={z:+.2f}")

    same = [x[0] for x in a] == [x[0] for x in b]
    diff = [x[0] for x in a] != [x[0] for x in c]
    check(same, "同 seed 复现", f"seed={args.seed} 两次输出一致")
    check(diff, "异 seed 差异", f"seed={args.seed} 与 {args.seed + 1} 不同")

    print("-" * 68)
    print("结论：", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
