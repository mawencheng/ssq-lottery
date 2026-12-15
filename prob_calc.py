#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双色球概率与期望计算器。

功能：
  1. 精确概率：用组合数学给出六个奖级的概率（分数 + 小数）与总中奖率；
     任意两注的六个奖级概率完全相同（见 tests/test_probability.py）。
  2. 期望回报：三~六等奖按固定奖金精确计算；一、二等奖用历史真实单注奖金均值
     估算（取不到时退回明确假设值，并标注“估算/假设”）。
  3. 中文表格：每注概率、总中奖率、固定奖返还、期望回报、每注期望亏损；批量给汇总。

用法：
    python3 prob_calc.py --tickets "01 02 03 04 05 06 + 07"
    python3 prob_calc.py --tickets "1,2,3,4,5,6,7" --tickets "3,8,12,19,25,31,9"
    python3 prob_calc.py --file tickets.txt
    python3 prob_calc.py --from-generator --count 5 --seed 42
    python3 prob_calc.py --from-generator --count 5 --log run.log   # 保存生成结果

仅用标准库。
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ssq.probability import (FIXED_PRIZES, LEVEL_NAMES, LEVEL_RULES, LEVEL_WAYS,  # noqa: E402
                             PRIZE_PROB, TOTAL, fixed_return_fraction, fmt_decimal,
                             fmt_fraction, total_win_fraction, validate_ticket)
from ssq.ev import (TICKET_COST, breakdown, compute_ev, floating_estimates,  # noqa: E402
                    load_prize_stats)


def parse_ticket(text):
    """解析一行：支持生成结果行「红球 [...] + 蓝球 NN」或「6 个红球 + 蓝球」。"""
    text = text.strip()
    if not text or text.startswith("#"):
        raise ValueError("空行")
    m = re.search(r"红球\s*\[([^\]]+)\].*?蓝球\s*(\d+)", text)
    if m:
        reds = [int(x) for x in re.findall(r"\d+", m.group(1))]
        blue = int(m.group(2))
    else:
        s = (text.replace("+", " ").replace(",", " ").replace("，", " ")
             .replace("|", " ").replace("\t", " "))
        nums = [int(x) for x in re.findall(r"\d+", s)]
        if len(nums) != 7:
            raise ValueError(f"无法解析为 6 红 + 1 蓝：{text!r}")
        reds, blue = nums[:6], nums[6]
    return validate_ticket(reds, blue)


def load_file(path):
    out = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            try:
                out.append(parse_ticket(line))
            except ValueError as e:
                if line.strip() and not line.strip().startswith("#"):
                    print(f"  第{i}行跳过：{e}", file=sys.stderr)
    return out


def from_generator(count, seed=None):
    import ssq_last_last as m
    rm = m.build_red_miss_map(m.history_draws, m.window_period, m.miss_cap)
    bm = m.build_blue_miss_map(m.history_draws, m.window_period, m.miss_cap)
    last = list(m.history_draws[-1][0])
    hf = m.get_recent_high_freq_set(m.history_draws, m.show_recent_cnt,
                                    m.recent_high_freq_threshold,
                                    mode=m.high_freq_mode, top_k=m.recent_high_freq_top_k)
    m.generate_count = count
    if getattr(m, "enable_mass_module", False):
        res = m.generate_tickets_scored(rm, bm, last, hf,
                                        pool_size=max(m.mass_candidate_pool, count * 20),
                                        seed=seed)
        return [(tuple(r), b) for r, b, _s, _rs in res][:count]
    res = m.generate_tickets(rm, bm, last, hf)
    return [(tuple(sorted(r)), b) for r, b in res][:count]


def fmt_money(x):
    return f"{x:,.4f}"


def print_probability_table():
    print("=" * 104)
    print(f"双色球概率与期望计算器（每注 {TICKET_COST:.0f} 元）")
    print(f"样本空间：C(33,6) × 16 = {TOTAL:,} 种等可能结果")
    print("=" * 104)
    print(f"{'奖级':<8}{'中奖条件':<26}{'概率(分数)':<26}{'概率(小数)':<16}{'单注奖金(元)':<16}")
    for lv in range(1, 7):
        p = PRIZE_PROB[lv]
        amt = f"{FIXED_PRIZES[lv]:,}" if lv in FIXED_PRIZES else "浮动（见下）"
        print(f"{LEVEL_NAMES[lv]:<8}{LEVEL_RULES[lv]:<26}{fmt_fraction(p):<26}"
              f"{fmt_decimal(p):<16}{amt:<16}")
    tw = total_win_fraction()
    print("-" * 104)
    print(f"{'合计中奖':<8}{'—':<26}{fmt_fraction(tw):<26}{fmt_decimal(tw):<16}"
          f"{'—':<16}")
    print(f"说明：中奖组合数 {sum(LEVEL_WAYS.values()):,} / {TOTAL:,}；六个奖级互斥且穷尽所有中奖情形。")


def print_money_table(floating, ev):
    print("=" * 104)
    print(f"{'奖级':<8}{'概率':<16}{'单注奖金(元)':<18}{'期望贡献(元)':<16}{'金额来源':<30}")
    for row in breakdown(floating):
        print(f"{LEVEL_NAMES[row['level']]:<8}{fmt_decimal(row['prob'], 8):<16}"
              f"{row['amount']:>14,.1f}  {row['contrib']:>14.6f}  {row['label']:<30}")
    print("-" * 104)
    print(f"固定奖返还（三~六等奖）  : {fmt_money(ev['fixed_return'])} 元/注"
          f"  （精确值 {fmt_fraction(ev['fixed_return_fraction'])}）")
    print(f"浮动奖期望（一、二等奖）  : {fmt_money(ev['floating_return'])} 元/注（估算）")
    print(f"期望回报                  : {fmt_money(ev['ev'])} 元/注")
    print(f"总中奖率                  : {float(total_win_fraction()):.6%}")
    print(f"返还率                    : {ev['return_rate']:.2%}")
    print(f"每注期望亏损              : {fmt_money(ev['loss'])} 元/注（= {TICKET_COST:.0f} - 期望回报）")


def main():
    ap = argparse.ArgumentParser(description="双色球概率与期望计算器")
    ap.add_argument("--tickets", action="append", default=[],
                    help='一注，如 "01 02 03 04 05 06 + 07" 或 "1,2,3,4,5,6,7"；可重复')
    ap.add_argument("--file", help="批量文件：每行一注，也兼容生成结果行")
    ap.add_argument("--from-generator", action="store_true", help="直接计算生成器产出的注")
    ap.add_argument("--count", type=int, default=5, help="--from-generator 时生成注数")
    ap.add_argument("--seed", type=int, default=None, help="--from-generator 随机种子")
    ap.add_argument("--log", help="把 --from-generator 的结果存成文件，便于复用")
    ap.add_argument("--prizes", default=os.path.join(HERE, "prizes.csv"),
                    help="奖级历史数据（period,level,winners,prize）")
    a = ap.parse_args()

    tickets = []
    for t in a.tickets:
        try:
            tickets.append(parse_ticket(t))
        except ValueError as e:
            print(f"❌ 号码非法：{e}", file=sys.stderr)
            return 2
    if a.file:
        tickets.extend(load_file(a.file))
    if a.from_generator:
        got = from_generator(a.count, a.seed)
        tickets.extend(got)
        if a.log:
            with open(a.log, "w", encoding="utf-8") as f:
                for reds, blue in got:
                    f.write(" ".join(f"{n:02d}" for n in reds) + f" + {blue:02d}\n")
            print(f"生成结果已保存：{a.log}")
    if not tickets:
        print("❌ 没有输入。用法示例：")
        print('   python3 prob_calc.py --tickets "01 02 03 04 05 06 + 07"')
        print("   python3 prob_calc.py --file tickets.txt")
        print("   python3 prob_calc.py --from-generator --count 5")
        return 2

    stats = load_prize_stats(a.prizes)
    floating = floating_estimates(stats) if stats else floating_estimates({})
    ev = compute_ev(floating)

    print_probability_table()
    print()
    print_money_table(floating, ev)
    print()
    print("=" * 104)
    print(f"{'注号':<6}{'红球':<28}{'蓝球':<6}{'总中奖率':<12}{'固定奖返还':<14}{'期望回报':<12}{'期望亏损':<12}")
    for i, (reds, blue) in enumerate(tickets, 1):
        print(f"{i:<6}{' '.join(f'{n:02d}' for n in reds):<28}{blue:02d}    "
              f"{float(total_win_fraction()):<12.6%}{ev['fixed_return']:<14.4f}"
              f"{ev['ev']:<12.4f}{ev['loss']:<12.4f}")
    if len(tickets) > 1:
        print("-" * 104)
        print(f"【汇总】共 {len(tickets)} 注；六奖级概率与期望回报只由规则决定，"
              f"每注完全相同：")
        print(f"  总中奖率 {float(total_win_fraction()):.6%}｜固定奖返还 {ev['fixed_return']:.4f} 元/注"
              f"｜期望回报 {ev['ev']:.4f} 元/注｜返还率 {ev['return_rate']:.2%}"
              f"｜期望亏损 {ev['loss']:.4f} 元/注")
        print(f"  合计投入 {len(tickets) * TICKET_COST:.0f} 元，理论期望回收 {len(tickets) * ev['ev']:.4f} 元，"
              f"理论期望亏损 {len(tickets) * ev['loss']:.4f} 元")
    print("=" * 104)
    print("说明：")
    print("  - 一、二等奖为浮动奖，金额来源已在上表标注为「估算」或「假设」，不是事实值。")
    print("  - 三~六等奖按规则 3000/200/10/5 元精确计算。")
    print("  - 概率只与规则有关，与选号无关；本工具不提高中奖率。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
