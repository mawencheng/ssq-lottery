#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重构前后行为对照检查器。

用法：
    python3 check_baseline.py                      # 用 --regen-legacy 重现基线并自检
    python3 check_baseline.py --snapshot new.json  # 检查新实现产出的快照
    python3 check_baseline.py --regen-legacy /path/to/new_impl.py   # 新实现仍保留旧入口时

退出码：0 = 通过，1 = 失败，2 = 参数/文件错误。
仅用标准库，Python >= 3.8。
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import io
import json
import math
import os
import random
import sys
import contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASELINE = os.path.join(HERE, "ssq_baseline_seed20241214.json")
DEFAULT_SOURCE = os.path.join(os.path.dirname(HERE), "ssq_last_last_orig.py")
ORDER = ["RED_ODD_EVEN", "RED_ZONE", "RED_REPEAT", "RED_CONSEC", "RED_SUM",
         "RED_AC", "RED_SINGLE_MISS", "RED_HWC", "RED_HIGH_FREQ"]


# ---------------- 卡方工具（stdlib 实现，避免 numpy/scipy） ----------------
def _gser(a, x):
    ap, s, d = a, 1.0 / a, 1.0 / a
    for _ in range(10000):
        ap += 1.0
        d *= x / ap
        s += d
        if abs(d) < abs(s) * 1e-16:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gcf(a, x):
    tiny, b, c, d, h = 1e-300, x + 1 - a, 1e300, 1.0 / (x + 1 - a), 1.0 / (x + 1 - a)
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x, k):
    """P(X > x), X ~ chi2(k)"""
    if x <= 0:
        return 1.0
    a, x2 = k / 2.0, x / 2.0
    return 1.0 - _gser(a, x2) if x2 < a + 1 else _gcf(a, x2)


# ---------------- 旧实现重跑（Monkeypatch 只加计数，不改判定与 RNG） ----------------
def regen_legacy(path, seed, n):
    spec = importlib.util.spec_from_file_location("ssq_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    rm = m.build_red_miss_map(m.history_draws, m.window_period, m.miss_cap)
    bm = m.build_blue_miss_map(m.history_draws, m.window_period, m.miss_cap)
    last = list(m.history_draws[-1][0])
    hf = m.get_recent_high_freq_set(m.history_draws, m.show_recent_cnt,
                                    m.recent_high_freq_threshold,
                                    mode=m.high_freq_mode, top_k=m.recent_high_freq_top_k)

    state = {"attempts": 0}
    fail_single = collections.Counter()
    fail_first = collections.Counter()
    orig = m.check_one_ticket_red

    def gates(red):
        x = sorted(red)
        odd, even = m.calc_odd_even(x)
        z = m.count_zone(x)
        cg, cl = m.count_consecutive_groups(x)
        h, w, c = m.count_hot_warm_cold(x, rm)
        hits = sum(1 for v in x if v in hf)
        return {
            "RED_ODD_EVEN": m.min_odd <= odd <= m.max_odd and m.min_even <= even <= m.max_even,
            "RED_ZONE": all(m.min_zone_cnt <= t <= m.max_zone_cnt for t in z),
            "RED_REPEAT": m.min_repeat <= m.count_repeat(x, last) <= m.max_repeat,
            "RED_CONSEC": (m.allow_consecutive or cg == 0) and cg <= m.max_consec_group and cl <= m.max_consec_len,
            "RED_SUM": m.min_sum <= sum(x) <= m.max_sum,
            "RED_AC": (not m.enable_ac_filter) or (m.ac_min <= m.calc_ac_value(x) <= m.ac_max),
            "RED_SINGLE_MISS": all(m.min_single_miss <= rm[v] <= m.max_single_miss for v in x),
            "RED_HWC": m.min_hot <= h <= m.max_hot and m.min_warm <= w <= m.max_warm and m.min_cold <= c <= m.max_cold,
            "RED_HIGH_FREQ": (not m.enable_recent_high_freq) or hits >= m.min_need_high_freq_num,
        }

    def wrapped(red, miss, last_red, hfs):
        state["attempts"] += 1
        g = gates(red)
        for code in ORDER:
            if not g[code]:
                fail_single[code] += 1
        for code in ORDER:
            if not g[code]:
                fail_first[code] += 1
                break
        return orig(red, miss, last_red, hfs)

    m.check_one_ticket_red = wrapped
    m.generate_count = n
    m.max_try_times = 5_000_000
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        tickets = m.generate_tickets(rm, bm, last, hf)

    red_cnt = collections.Counter()
    blue_cnt = collections.Counter()
    hwc = collections.Counter()
    ac = collections.Counter()
    zo = collections.Counter()
    rp = collections.Counter()
    cs = collections.Counter()
    od = collections.Counter()
    hi = collections.Counter()
    sums = []
    for red, blue in tickets:
        for v in red:
            red_cnt[v] += 1
        blue_cnt[blue] += 1
        hwc[m.count_hot_warm_cold(red, rm)] += 1
        ac[m.calc_ac_value(red)] += 1
        zo[m.count_zone(red)] += 1
        rp[m.count_repeat(red, last)] += 1
        cs[m.count_consecutive_groups(red)] += 1
        od[sum(1 for v in red if v % 2)] += 1
        hi[sum(1 for v in red if v in hf)] += 1
        sums.append(sum(red))

    return {
        "seed": seed, "requested": n, "generated": len(tickets),
        "attempts": state["attempts"],
        "acceptance_rate": round(len(tickets) / state["attempts"], 8),
        "unique_red": len({tuple(r) for r, _ in tickets}),
        "unique_full": len({(tuple(r), b) for r, b in tickets}),
        "duplicate_red": len(tickets) - len({tuple(r) for r, _ in tickets}),
        "dedupe": bool(getattr(m, "enable_dedupe", False)),
        "red_counts": {str(v): red_cnt[v] for v in range(1, 34)},
        "blue_counts": {str(v): blue_cnt[v] for v in range(1, 17)},
        "hwc_dist": {"%d-%d-%d" % k: v for k, v in sorted(hwc.items())},
        "ac_dist": {str(k): v for k, v in sorted(ac.items())},
        "zone_dist": {"%d-%d-%d" % k: v for k, v in sorted(zo.items())},
        "repeat_dist": {str(k): v for k, v in sorted(rp.items())},
        "consec_dist": {"%d-%d" % k: v for k, v in sorted(cs.items())},
        "odd_dist": {str(k): v for k, v in sorted(od.items())},
        "highfreq_hit_dist": {str(k): v for k, v in sorted(hi.items())},
        "gate_first_fail": {c: fail_first[c] for c in ORDER},
        "gate_fail_single": {c: fail_single[c] for c in ORDER},
        "sum_mean": round(sum(sums) / len(sums), 6),
    }


# ---------------- 检查 ----------------
class Report:
    def __init__(self):
        self.rows = []
        self.failed = 0
        self.warned = 0

    def add(self, level, name, detail):
        self.rows.append((level, name, detail))
        if level == "FAIL":
            self.failed += 1
        elif level == "WARN":
            self.warned += 1

    def dump(self):
        width = max(len(r[1]) for r in self.rows) if self.rows else 10
        for lv, name, detail in self.rows:
            print(f"[{lv:4s}] {name.ljust(width)}  {detail}")
        print("-" * 78)
        print(f"结论：{'PASS' if self.failed == 0 else 'FAIL'}"
              f"（fail={self.failed}, warn={self.warned}）")


def check(baseline, snap, verbose=True):
    r = Report()
    th = baseline["thresholds"]
    valid = baseline["part2_valid_space"]
    M = th["n_tickets"]
    n = snap["generated"]

    # 0. 规模
    if snap.get("dedupe"):
        if n > th["structural"]["max_tickets_when_dedupe_on"]:
            r.add("FAIL", "规模", f"dedupe 模式下 n={n} > 空间上限 {th['structural']['max_tickets_when_dedupe_on']}")
        else:
            r.add("PASS", "规模", f"n={n}（dedupe 模式）")
    elif n != M:
        r.add("FAIL", "规模", f"应生成 {M} 注，实际 {n}")
    else:
        r.add("PASS", "规模", f"n={n}")

    # 1. 结构性：冷热构成必须落在允许集合（v1/v2 为单一 3-2-1；v3 为区间内全部组合）
    allowed = th["structural"].get("hwc_allowed")
    want = th["structural"].get("hwc_must_equal")
    if allowed:
        bad = {k: v for k, v in snap["hwc_dist"].items() if k not in allowed}
        if bad:
            r.add("FAIL", "冷热构成", f"出现不允许的构成：{bad}（允许 {allowed}）")
        else:
            r.add("PASS", "冷热构成", f"全部落在允许集合 {allowed}")
    else:
        bad = {k: v for k, v in snap["hwc_dist"].items() if k != want}
        if bad:
            r.add("FAIL", "冷热构成", f"出现非 {want} 的注：{bad}（应恒为 {want}）")
        else:
            r.add("PASS", "冷热构成", f"100% 为 {want}")

    # 2. 红球逐号 3σ/4σ
    zb = th["red_per_number"]
    hard = [k for k, b in zb.items()
            if not (b["lo4"] <= snap["red_counts"][k] <= b["hi4"])]
    soft = [k for k, b in zb.items()
            if k not in hard and not (b["lo3"] <= snap["red_counts"][k] <= b["hi3"])]
    detail = "33 个号全部落在 4σ 带内" if not hard else f"越界号 {hard}"
    if soft:
        detail += f"；3σ 外告警 {soft}"
    r.add("FAIL" if hard else ("WARN" if soft else "PASS"), "红球逐号 4σ", detail)

    # 3. 红球整体卡方
    chi = 0.0
    for k in range(1, 34):
        e = n * valid["red_counts"][str(k)] / valid["n"]
        chi += (snap["red_counts"][str(k)] - e) ** 2 / e
    crit = th["chi_square"]["red"]["crit_alpha_0.0001"]
    v = math.sqrt(chi / (n * 32))  # Cramér's V
    r.add("FAIL" if chi > crit else "PASS", "红球卡方",
          f"chi2={chi:.2f} (df=32, 临界 {crit}, V={v:.4f})")

    # 4. 蓝球
    bb = th["blue_per_number"]
    hard = [k for k, c in snap["blue_counts"].items()
            if not (bb["lo4"] <= c <= bb["hi4"])]
    e = n / 16.0
    chi_b = sum((snap["blue_counts"][str(k)] - e) ** 2 / e for k in range(1, 17))
    crit_b = th["chi_square"]["blue"]["crit_alpha_0.0001"]
    if hard:
        r.add("FAIL", "蓝球逐号", f"越界 {hard}")
    elif chi_b > crit_b:
        r.add("FAIL", "蓝球卡方", f"chi2={chi_b:.2f} (df=15, 临界 {crit_b})")
    else:
        r.add("PASS", "蓝球", f"chi2={chi_b:.2f} (df=15, 临界 {crit_b})")

    # 5. 分类分布卡方（期望<10 的类别并入 other）
    alpha = th["chi_square"]["categorical"]["alpha"]
    for key, label in [("ac_dist", "AC"), ("zone_dist", "三区"),
                       ("repeat_dist", "重号"), ("consec_dist", "连号"),
                       ("odd_dist", "奇偶"), ("highfreq_hit_dist", "高频命中数")]:
        exp_raw = valid[key]
        keys = set(exp_raw) | set(snap[key])
        exp = {k: n * exp_raw.get(k, 0) / valid["n"] for k in keys}
        obs = {k: snap[key].get(k, 0) for k in keys}
        small = [k for k in keys if exp[k] < 10]
        if small:
            exp["__other__"] = sum(exp[k] for k in small)
            obs["__other__"] = sum(obs[k] for k in small)
            for k in small:
                exp.pop(k)
                obs.pop(k)
        stat = sum((obs[k] - exp[k]) ** 2 / exp[k] for k in exp if exp[k] > 0)
        df = len([k for k in exp if exp[k] > 0]) - 1
        p = chi2_sf(stat, df)
        if df < 1:
            continue
        lv = "FAIL" if p < alpha else "PASS"
        r.add(lv, f"{label}分布", f"chi2={stat:.1f} df={df} p={p:.3g}")

    # 6. 接受率（仅在未去重、采样参数未变时有意义）
    if not snap.get("dedupe"):
        ar = th["acceptance_rate"]
        ok = ar["lo3"] <= snap["acceptance_rate"] <= ar["hi3"]
        r.add("PASS" if ok else "FAIL", "接受率",
              f"{snap['acceptance_rate']:.5f} 应在 [{ar['lo3']:.5f}, {ar['hi3']:.5f}]")

    # 7. 和值均值
    sm = th["sum_mean"]
    ok = abs(snap["sum_mean"] - sm["expected"]) <= sm["tolerance"]
    r.add("PASS" if ok else "FAIL", "和值均值",
          f"{snap['sum_mean']:.3f} vs {sm['expected']:.3f} ±{sm['tolerance']:.3f}")

    # 8. 重复注（与 dedupe 开关一致）
    st = th["structural"]["duplicates_expected_when_dedupe_off"]
    if snap.get("dedupe"):
        ok = snap.get("duplicate_red", 0) == 0
        r.add("PASS" if ok else "FAIL", "去重", f"duplicate_red={snap.get('duplicate_red')}（应为 0）")
    else:
        u = snap["unique_red"]
        ok = abs(u - st["expected_unique_red"]) <= st["tol4"]
        r.add("PASS" if ok else "WARN", "唯一注数",
              f"{u} vs 期望 {st['expected_unique_red']}±{st['tol4']}（去重关闭）")

    # 9. 死条件复核：这两条在任何实现下都不该拒绝
    if "gate_fail_single" in snap:
        dead = snap["gate_fail_single"]
        if dead.get("RED_SINGLE_MISS", 0) != 0 or dead.get("RED_HWC", 0) != 0:
            r.add("WARN", "死条件", "RED_SINGLE_MISS / RED_HWC 出现拒绝，与基线不符")
        else:
            r.add("PASS", "死条件", "RED_SINGLE_MISS=0, RED_HWC=0，与基线一致")

    if verbose:
        r.dump()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--snapshot", help="新实现的快照 JSON（schema 同基线 part1_snapshot）")
    ap.add_argument("--regen-legacy", nargs="?", const=DEFAULT_SOURCE, default=None,
                    help="重跑指定 py 文件的旧入口生成快照后比对")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()

    if not os.path.exists(args.baseline):
        print(f"找不到基线：{args.baseline}", file=sys.stderr)
        return 2
    baseline = json.load(open(args.baseline, encoding="utf-8"))
    seed = args.seed if args.seed is not None else baseline["meta"]["seed"]
    n = args.n if args.n is not None else baseline["thresholds"]["n_tickets"]

    if args.snapshot:
        snap = json.load(open(args.snapshot, encoding="utf-8"))
        snap = snap.get("part1_snapshot", snap)
    elif args.regen_legacy:
        print(f"重跑 {args.regen_legacy}（seed={seed}, n={n}）…")
        snap = regen_legacy(args.regen_legacy, seed, n)
    else:
        print("未指定 --snapshot 或 --regen-legacy；仅回显基线阈值：")
        print(json.dumps(baseline["thresholds"], ensure_ascii=False, indent=1)[:1200])
        return 0

    rep = check(baseline, snap)
    return 0 if rep.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
