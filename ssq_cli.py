#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单式 + 复式生成 CLI（参数可命令行或交互输入）。

用法：
    python3 ssq_cli.py                                   # 默认 3 注单式，与主程序一致
    python3 ssq_cli.py --single-count 5
    python3 ssq_cli.py --compound-red 7 --compound-blue 1
    python3 ssq_cli.py --compound-red 8 --compound-blue 2 --compound-count 2 --compound-d1 strict
    python3 ssq_cli.py --interactive
    python3 ssq_cli.py --compound-red 7 --expand-compound

说明：复式只是把多注打包成一张票，不改变任何一注的中奖概率。
"""
import argparse
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ssq_last_last as app  # noqa: E402
from ssq.compound import (CompoundError, cost_of, expand_count,  # noqa: E402
                          generate_compounds, is_compound, render_plan,
                          validate)
from ssq.report import mass_level  # noqa: E402
from ssq.scoring import mass_score  # noqa: E402
from ssq.metrics import (calc_ac_value, calc_odd_even,  # noqa: E402
                         count_consecutive_groups, count_hot_warm_cold,
                         count_repeat, count_zone)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="双色球单式/复式生成（不改默认参数）")
    ap.add_argument("--single-count", type=int, default=app.generate_count,
                    help=f"单式注数（默认 {app.generate_count}）")
    ap.add_argument("--compound-red", type=int, default=None,
                    help="复式红球个数 6–20；不传则不生成复式")
    ap.add_argument("--compound-blue", type=int, default=None,
                    help="复式蓝球个数 1–16；不传则不生成复式")
    ap.add_argument("--compound-count", type=int, default=app.compound_count,
                    help=f"复式张数（默认 {app.compound_count}）")
    ap.add_argument("--compound-d1", choices=("best", "strict"), default=app.compound_mode,
                    help="复式 D1 口径：best=通过率最高；strict=底层每注都必须过（默认 best）")
    ap.add_argument("--interactive", action="store_true", help="交互输入参数")
    ap.add_argument("--expand-compound", action="store_true", help="列出复式底层每一注")
    ap.add_argument("--auto-update", action="store_true",
                    help="生成前自动增量更新 draws.csv/prizes.csv（失败回退旧数据继续）")
    ap.add_argument("--seed", type=int, default=None, help="随机种子（便于复现）")
    return ap


def _ask(prompt, default, cast, checker, input_fn):
    while True:
        raw = input_fn(f"{prompt}（默认 {default}）：").strip()
        if raw == "":
            return default
        try:
            val = cast(raw)
        except ValueError:
            print(f"  ✗ 需要{cast.__name__}类型，请重新输入")
            continue
        err = checker(val)
        if err:
            print(f"  ✗ {err}")
            continue
        return val


def resolve_params(args, input_fn=input) -> dict:
    """把 CLI / 交互输入解析成参数；非法输入抛 ValueError（不静默降级）。"""
    params = {
        "single_count": args.single_count,
        "compound_red": args.compound_red,
        "compound_blue": args.compound_blue,
        "compound_count": args.compound_count,
        "mode": args.compound_d1,
        "expand": args.expand_compound,
    }
    if args.interactive:
        def chk_single(v):
            return None if v >= 0 else "单式注数不能为负"

        def chk_red(v):
            if v == 0:
                return None
            return None if 6 <= v <= 20 else "复式红球需在 6–20（0=不复式）"

        def chk_blue(v):
            if v == 0:
                return None
            return None if 1 <= v <= 16 else "复式蓝球需在 1–16（0=不复式）"

        params["single_count"] = _ask("单式注数", args.single_count, int, chk_single, input_fn)
        red = _ask("复式红球个数(6–20，0=不复式)", 0, int, chk_red, input_fn)
        blue = _ask("复式蓝球个数(1–16，0=不复式)", 0, int, chk_blue, input_fn)
        if red or blue:
            params["compound_red"] = red
            params["compound_blue"] = blue
            params["compound_count"] = _ask(
                "复式张数", args.compound_count, int,
                lambda v: None if v >= 1 else "张数必须 ≥1", input_fn)
            mode = _ask("D1 口径(best/strict)", args.compound_d1, str,
                        lambda v: None if v in ("best", "strict") else "只能是 best 或 strict",
                        input_fn)
            params["mode"] = mode
        else:
            params["compound_red"] = None
            params["compound_blue"] = None

    if params["single_count"] < 0:
        raise ValueError("单式注数不能为负")
    if params["compound_red"] is not None or params["compound_blue"] is not None:
        red = params["compound_red"] or 0
        blue = params["compound_blue"] or 0
        if not is_compound(red, blue):
            raise ValueError("6+1 属于单式，请用 --single-count，而不是复式参数")
        params["expanded"] = validate(red, blue, params["compound_count"], params["mode"])
    else:
        params["expanded"] = 0
    return params


def _prepare():
    red_miss = app.build_red_miss_map(app.history_draws, app.window_period, app.miss_cap)
    blue_miss = app.build_blue_miss_map(app.history_draws, app.window_period, app.miss_cap)
    last_red = list(app.history_draws[-1][0])
    last_blue = app.history_draws[-1][1]
    high_freq = app.get_recent_high_freq_set(
        app.history_draws, app.show_recent_cnt, app.recent_high_freq_threshold,
        mode=app.high_freq_mode, top_k=app.recent_high_freq_top_k)
    pools = app.split_hot_warm_cold_pool(red_miss)
    return red_miss, blue_miss, last_red, last_blue, high_freq, pools


def _singles(n, red_miss, blue_miss, last_red, high_freq):
    """复用旧入口生成单式（临时覆盖 generate_count，行为与原逻辑一致）。"""
    saved = app.generate_count
    app.generate_count = n
    try:
        if app.enable_mass_module:
            scored = app.generate_tickets_scored(red_miss, blue_miss, last_red, high_freq)
            return [(r, b) for r, b, _s, _rs in scored], scored
        return app.generate_tickets(red_miss, blue_miss, last_red, high_freq), None
    finally:
        app.generate_count = saved


def _make_red_sampler(red_n, pools):
    hot, warm, cold = pools
    weight = {n: 3 for n in hot}
    weight.update({n: 2 for n in warm})
    weight.update({n: 1 for n in cold})

    def sample(rng):
        try:
            base = list(app.try_sample_from_pool(hot, warm, cold))
        except Exception:  # noqa: BLE001  池子不足时退回全局随机（与主程序一致的降级）
            base = rng.sample(range(1, 34), 6)
        chosen = list(dict.fromkeys(base))
        while len(chosen) < red_n:
            remain = [n for n in range(1, 34) if n not in chosen]
            total = sum(weight.get(n, 1) for n in remain)
            r = rng.random() * total
            acc = 0.0
            for n in remain:
                acc += weight.get(n, 1)
                if acc >= r:
                    chosen.append(n)
                    break
        return chosen

    return sample


def _print_singles(tickets, scored, red_miss, blue_miss, last_red):
    for idx, (red, blue) in enumerate(tickets, 1):
        o, e = calc_odd_even(red)
        z1, z2, z3 = count_zone(red)
        rep_cnt = count_repeat(red, last_red)
        cg, cl = count_consecutive_groups(red)
        h, w, c = count_hot_warm_cold(red, red_miss)
        print(f"\n第{idx}组：红球 {red}  + 蓝球 {blue:02d}")
        print(f"  指标：奇偶{o}/{e}｜三区{z1}-{z2}-{z3}｜重号{rep_cnt}｜连号{cg}组(最长{cl})｜"
              f"和值{sum(red)}｜AC:{calc_ac_value(red)}")
        print(f"  冷热：热{h} 温{w} 冷{c}｜蓝球遗漏{blue_miss[blue]}")
        if scored is not None:
            _s, _rs = scored[idx - 1][2], scored[idx - 1][3]
            print(f"  大众度：{_s:.3f}｜{'；'.join(_rs)}")


def _history_set():
    if not app.exclude_history_full:
        return frozenset()
    return frozenset((tuple(sorted(int(v) for v in r)), int(b)) for r, b in app.history_draws)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        p = resolve_params(args)
    except (ValueError, CompoundError) as e:
        print(f"❌ 参数错误：{e}", file=sys.stderr)
        return 2

    if args.seed is not None:
        random.seed(args.seed)

    if args.auto_update:                       # 必须先于读取/构建历史
        res = app.auto_update(True)
        if res["updated"]:
            app.reload_history()               # 保证“上期”是新末期

    red_miss, blue_miss, last_red, last_blue, high_freq, pools = _prepare()
    print("=" * 92)
    print(f"双色球 CLI｜单式 {p['single_count']} 注｜"
          f"复式 {'开启' if p['compound_red'] else '关闭'}｜D1 口径 {p['mode']}")
    last_mass = mass_score(last_red, last_blue)[0]
    print(f"上期开奖：红 {sorted(last_red)} 蓝 {last_blue:02d}"
          f"｜大众度：{last_mass:.3f}({mass_level(last_mass)})")

    tickets, scored = _singles(p["single_count"], red_miss, blue_miss, last_red, high_freq)
    _print_singles(tickets, scored, red_miss, blue_miss, last_red)

    if not p["compound_red"]:
        print("\n（未启用复式；如需复式请传 --compound-red/--compound-blue 或 --interactive）")
        print("\n⚠️ 复式只是多注打包，不改变任何一注的中奖概率。")
        return 0

    red_n, blue_n = p["compound_red"], p["compound_blue"]
    blues_pool = [b for b in range(app.blue_min, app.blue_max + 1)
                  if app.check_blue(b, blue_miss)]

    def check(red6, blue):
        return (app.check_one_ticket_red(list(red6), red_miss, last_red, high_freq)
                and app.check_blue(blue, blue_miss))

    rng = random.Random(args.seed if args.seed is not None else None)
    try:
        plans = generate_compounds(
            red_n, blue_n, p["compound_count"], p["mode"],
            sample_reds=_make_red_sampler(red_n, pools), blues_pool=blues_pool,
            check=check, history=_history_set(),
            singles=[t[0] for t in tickets], rng=rng)
    except (CompoundError, ValueError) as e:
        print(f"\n❌ 复式生成失败：{e}", file=sys.stderr)
        return 2

    print(f"\n【复式结果】展开注数/张 {expand_count(red_n, blue_n)}｜单张成本 {cost_of(red_n, blue_n)} 元"
          f"｜合计 {sum(pl.cost for pl in plans)} 元")
    for i, plan in enumerate(plans, 1):
        for line in render_plan(plan, i, expand=args.expand_compound):
            print(line)

    print("\n⚠️ 提醒：开奖完全随机，复式与单式都不提高中奖概率，只是购买更多组合；理性小额娱乐。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
