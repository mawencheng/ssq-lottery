#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成基线快照：当前默认值快照 + 两个空间的精确期望。

v3 = 冷热区间 2-4/1-3/0-2、和值 60–130、连号 2 组/最长 2、奇偶 2–4；
v4 = 方案 C（和值 40–150、连号 3 组/最长 3、冷热 1-6/0-4/0-3、奇偶 1–5）。
v5 = D1（AC 5–10、重号 0–3、三区每区 0–5），数据快照到 2026144。
v6 = 与 v5 同参数（D1），数据快照更新到 2026146（2104 期）。
v7 = 与 v6 同参数（D1），默认改为 generate_count=2、exclude_history_full=True（数据仍到 2026146）。
与旧基线 schema 兼容（新增 hwc_allowed），供 check_baseline.py --baseline 使用。
旧基线 v1/v2/v3 不覆盖。

用法：python3 baseline/build_baseline.py [--out ...] [--seed 20241214] [--n 50000]
"""
import argparse
import itertools
import json
import math
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_baseline import ORDER, regen_legacy  # noqa: E402


def load_module(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ssq_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    i = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, i))]


def space_stats(m, cfg, ctx, space):
    red = Counter()
    ac = Counter()
    zo = Counter()
    rp = Counter()
    cs = Counter()
    od = Counter()
    hwc = Counter()
    hi = Counter()
    sums = []
    hf = ctx.high_freq
    for x in space:
        for v in x:
            red[v] += 1
        ac[m.calc_ac_value(x)] += 1
        zo[m.count_zone(x)] += 1
        rp[m.count_repeat(x, ctx.last_red)] += 1
        cs[m.count_consecutive_groups(x)] += 1
        od[sum(1 for v in x if v % 2)] += 1
        hwc[m.count_hot_warm_cold(x, ctx.miss)] += 1
        hi[sum(1 for v in x if v in hf)] += 1
        sums.append(sum(x))
    sums.sort()
    n = len(space)
    mean = sum(sums) / n
    sd = (sum((s - mean) ** 2 for s in sums) / n) ** 0.5
    return {
        "n": n,
        "red_counts": {str(v): red[v] for v in range(1, 34)},
        "sum_mean": round(mean, 6), "sum_sd": round(sd, 6),
        "sum_p05": pct(sums, 0.05), "sum_p50": pct(sums, 0.50), "sum_p95": pct(sums, 0.95),
        "sum_min": sums[0], "sum_max": sums[-1],
        "ac_dist": {str(k): v for k, v in sorted(ac.items())},
        "zone_dist": {"%d-%d-%d" % k: v for k, v in sorted(zo.items())},
        "repeat_dist": {str(k): v for k, v in sorted(rp.items())},
        "consec_dist": {"%d-%d" % k: v for k, v in sorted(cs.items())},
        "odd_dist": {str(k): v for k, v in sorted(od.items())},
        "hwc_dist": {"%d-%d-%d" % k: v for k, v in sorted(hwc.items())},
        "highfreq_hit_dist": {str(k): v for k, v in sorted(hi.items())},
    }


def build(module_path, out_path, seed, n_tickets):
    m = load_module(module_path)
    cfg = m.config_from_globals()
    ctx = m.build_context(m.history_draws, cfg)
    preds = m.build_red_predicates(cfg)

    quota_space = m.enumerate_space(cfg, ctx, mode="quota")
    pool_part = space_stats(m, cfg, ctx, quota_space)
    # 定向采样空间内各谓词单独通过数
    pool_part["gate_pass_single"] = {
        code: sum(1 for x in quota_space if p(x, ctx).ok)
        for code, p in zip(ORDER, preds)
    }

    # 全空间一次遍历：有效空间 + 各谓词单独通过数
    gate_full = {c: 0 for c in ORDER}
    valid = []
    for comb in itertools.combinations(range(1, 34), 6):
        allok = True
        for code, p in zip(ORDER, preds):
            ok = p(comb, ctx).ok
            if ok:
                gate_full[code] += 1
            else:
                allok = False
        if allok:
            valid.append(comb)
    valid_space = sorted(valid)
    valid_part = space_stats(m, cfg, ctx, valid_space)
    valid_part["gate_pass_single"] = gate_full

    snap = regen_legacy(module_path, seed, n_tickets)

    N = valid_part["n"]
    M = n_tickets

    red_th = {}
    for k in range(1, 34):
        p = valid_part["red_counts"][str(k)] / N
        e = M * p
        sigma = math.sqrt(M * p * (1 - p))
        red_th[str(k)] = {
            "p": round(p, 6), "e": round(e, 2), "sigma": round(sigma, 2),
            "lo3": round(e - 3 * sigma, 1), "hi3": round(e + 3 * sigma, 1),
            "lo4": round(e - 4 * sigma, 1), "hi4": round(e + 4 * sigma, 1),
        }
    pb = 1 / 16
    eb = M * pb
    sb = math.sqrt(M * pb * (1 - pb))
    blue_th = {"p": round(pb, 6), "e": round(eb, 2), "sigma": round(sb, 2),
               "lo3": round(eb - 3 * sb, 1), "hi3": round(eb + 3 * sb, 1),
               "lo4": round(eb - 4 * sb, 1), "hi4": round(eb + 4 * sb, 1)}

    ar = snap["acceptance_rate"]
    attempts = max(1, snap["attempts"])
    se = math.sqrt(max(1e-12, ar * (1 - ar)) / attempts)
    sum_sd = valid_part["sum_sd"]
    tol = round(4 * sum_sd / math.sqrt(M), 3)

    p_unique = 1 - (1 - 1 / N) ** M
    exp_unique = N * p_unique
    sd_unique = math.sqrt(max(1e-9, N * p_unique * (1 - p_unique)))

    # 冷热允许构成：区间锁死时只有一个；区间放宽时列出全部可行组合
    allowed_hwc = sorted(f"{h}-{w}-{6 - h - w}"
                         for h in range(cfg.min_hot, cfg.max_hot + 1)
                         for w in range(cfg.min_warm, cfg.max_warm + 1)
                         if cfg.min_cold <= 6 - h - w <= cfg.max_cold)
    structural = {
        "hwc_allowed": allowed_hwc,
        "hwc_must_equal": allowed_hwc[0] if len(allowed_hwc) == 1 else None,
        "duplicates_expected_when_dedupe_off": {
            "expected_unique_red": round(exp_unique, 1),
            "sd": round(sd_unique, 1),
            "tol4": round(4 * sd_unique, 1),
        },
        "max_tickets_when_dedupe_on": N,
    }

    meta = {
        "source_sha256": __import__("hashlib").sha256(open(module_path, "rb").read()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "rng": "random.Random (Mersenne Twister MT19937), CPython stdlib",
        "seed": seed,
        "timezone": "Asia/Shanghai",
        "built_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "v7 默认值（D1，2 注/次、历史完整 6+1 排除开启，数据到 2026146/2104 期：和值 40–150、连号 3 组/最长 3、冷热 1-6/0-4/0-3、"
                "奇偶 1–5；高频阈值9 / AC 5–10 / 重号 0–3 / 三区 0–5 / 去重开启）下的新基线；"
                "v1~v6 保留不覆盖（v5/v6 为历史快照）",
    }
    out = {
        "meta": meta,
        "part1_snapshot": snap,
        "part2_pool_space": pool_part,
        "part2_valid_space": valid_part,
        "thresholds": {
            "n_tickets": M,
            "seed": seed,
            "red_per_number": red_th,
            "blue_per_number": blue_th,
            "chi_square": {
                "red": {"df": 32, "crit_alpha_0.001": 62.487, "crit_alpha_0.0001": 70.571},
                "blue": {"df": 15, "crit_alpha_0.001": 37.697, "crit_alpha_0.0001": 44.263},
                "categorical": {"alpha": 0.0001,
                                "rule": "期望<10 的类别先并入 other 再算卡方，df=类别数-1"},
            },
            "per_number_rule": {"warn_sigma": 3, "fail_sigma": 4,
                                "note": "33 个号同时检验，4σ 的族错误率≈0.002"},
            "acceptance_rate": {"observed": ar,
                                "lo3": round(ar - 3 * se, 6), "hi3": round(ar + 3 * se, 6)},
            "sum_mean": {"expected": valid_part["sum_mean"], "tolerance": tol},
            "structural": structural,
            "equivalence_note": "v7 基线（D1 + 2 注 + 历史排除，2104 期）：和值40–150、连号3组/最长3、冷热1-6/0-4/0-3、"
                                "奇偶1–5、高频阈值9、AC 5–10、重号0–3、三区0–5、去重开启；"
                                "v1~v6 保留用于历史对照",
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=os.path.join(os.path.dirname(HERE), "ssq_last_last.py"))
    ap.add_argument("--out", default=os.path.join(HERE, "ssq_baseline_seed20241214_v7.json"))
    ap.add_argument("--seed", type=int, default=20241214)
    ap.add_argument("--n", type=int, default=50000)
    a = ap.parse_args()
    out = build(a.module, a.out, a.seed, a.n)
    print(f"已写出 {a.out}")
    print(f"  合法空间 {out['part2_valid_space']['n']}｜定向空间 {out['part2_pool_space']['n']}")
    print(f"  快照 n={out['part1_snapshot']['generated']} 唯一={out['part1_snapshot']['unique_red']}"
          f" 接受率={out['part1_snapshot']['acceptance_rate']}")


if __name__ == "__main__":
    main()
