# -*- coding: utf-8 -*-
"""复式（红>6 或 蓝>1）生成：展开计数、D1 通过率评估、best/strict 选号。

设计约束：
    - 展开注数 = C(红,6) × 蓝；成本 2 元/注；展开 >100 注直接拒绝；strict 只允许 ≤50 注；
    - best：采一批候选，取 D1 通过率最高者（同率时优先重合少、覆盖号码多）；
    - strict：只接受「底层每一注都过 D1」的复式，预算内找不到直接报错，绝不静默降级；
    - 历史完整 6+1 排除开启时，只要某个底层单注命中历史，整个候选直接拒绝；
    - 复式不改变任何一注的中奖概率，只是把多注打包成一张票。
"""
import random
from dataclasses import dataclass, field
from itertools import combinations
from math import comb
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

COST_PER_TICKET = 2
MAX_EXPANDED = 100          # 超过直接报错
STRICT_MAX_EXPANDED = 50    # strict 只允许 ≤50 注
MIN_RED, MAX_RED = 6, 20
MIN_BLUE, MAX_BLUE = 1, 16
MODES = ("best", "strict")
BEST_BUDGET = 200           # best：候选组数
STRICT_BUDGET = 2000        # strict：候选组数上限（找不到即报错）


class CompoundError(ValueError):
    """复式参数或采样失败（必须显式报错，禁止静默降级）。"""


def expand_count(red_n: int, blue_n: int) -> int:
    """展开注数 = C(红,6) × 蓝。"""
    if red_n < 6:
        raise CompoundError(f"红球个数 {red_n} < 6，无法组成一注")
    return comb(red_n, 6) * blue_n


def cost_of(red_n: int, blue_n: int) -> int:
    return expand_count(red_n, blue_n) * COST_PER_TICKET


def is_compound(red_n: int, blue_n: int) -> bool:
    """6+1 视为单式；红>6 或 蓝>1 才是复式。"""
    return red_n > 6 or blue_n > 1


def validate(red_n: int, blue_n: int, count: int, mode: str) -> int:
    """校验复式参数，返回展开注数；不合法抛 CompoundError。"""
    if mode not in MODES:
        raise CompoundError(f"未知 D1 口径 {mode!r}，只支持 {MODES}")
    if count < 1:
        raise CompoundError(f"复式张数 {count} 必须 ≥1")
    if not (MIN_RED <= red_n <= MAX_RED):
        raise CompoundError(f"复式红球个数 {red_n} 超出范围 {MIN_RED}–{MAX_RED}")
    if not (MIN_BLUE <= blue_n <= MAX_BLUE):
        raise CompoundError(f"复式蓝球个数 {blue_n} 超出范围 {MIN_BLUE}–{MAX_BLUE}")
    if not is_compound(red_n, blue_n):
        raise CompoundError("6+1 属于单式，不是复式；请用单式注数参数")
    expanded = expand_count(red_n, blue_n)
    if expanded > MAX_EXPANDED:
        raise CompoundError(f"展开 {expanded} 注 > {MAX_EXPANDED} 注上限（成本 {expanded * 2} 元），请减少红/蓝个数")
    if mode == "strict" and expanded > STRICT_MAX_EXPANDED:
        raise CompoundError(f"strict 口径只允许 ≤{STRICT_MAX_EXPANDED} 注，当前展开 {expanded} 注")
    return expanded


@dataclass
class CompoundPlan:
    reds: Tuple[int, ...]
    blues: Tuple[int, ...]
    expanded: int
    cost: int
    passed: int
    total: int
    history_hits: int
    max_overlap_singles: int = 0
    overlap_prev: int = 0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def coverage(self) -> int:
        return len(set(self.reds)) + len(set(self.blues))


def evaluate(reds: Sequence[int], blues: Sequence[int],
             check: Callable[[Tuple[int, ...], int], bool],
             history: FrozenSet[Tuple[Tuple[int, ...], int]] = frozenset()
             ) -> Tuple[int, int, int]:
    """逐个底层单注判定：返回 (通过数, 总数, 命中历史数)。

    check(红6, 蓝) 为 True 表示该底层单注满足 D1；命中历史的单注不计入通过。
    """
    reds = tuple(sorted(reds))
    passed = total = hits = 0
    for sub in combinations(reds, 6):
        for blue in blues:
            total += 1
            if history and (sub, int(blue)) in history:
                hits += 1
                continue
            if check(sub, int(blue)):
                passed += 1
    return passed, total, hits


def _max_overlap(reds: Sequence[int], others: Sequence[Sequence[int]]) -> int:
    s = set(reds)
    return max((len(s & set(o)) for o in others), default=0)


def generate_compounds(red_n: int, blue_n: int, count: int, mode: str, *,
                       sample_reds: Callable[[random.Random], Sequence[int]],
                       blues_pool: Sequence[int],
                       check: Callable[[Tuple[int, ...], int], bool],
                       history: FrozenSet[Tuple[Tuple[int, ...], int]],
                       singles: Sequence[Sequence[int]], rng: random.Random,
                       budget: Optional[int] = None) -> List[CompoundPlan]:
    """生成 count 张互不相同的复式；找不到合格候选时抛 CompoundError。"""
    expanded = validate(red_n, blue_n, count, mode)
    budget = budget if budget is not None else (BEST_BUDGET if mode == "best" else STRICT_BUDGET)
    plans: List[CompoundPlan] = []
    used = set()
    blues_pool = list(blues_pool)
    if len(blues_pool) < blue_n:
        raise CompoundError(f"可选蓝球只有 {len(blues_pool)} 个，不足 {blue_n} 个")

    for _idx in range(count):
        best: Optional[CompoundPlan] = None
        for _ in range(budget):
            reds = tuple(sorted(set(sample_reds(rng))))
            if len(reds) != red_n:
                continue
            blues = tuple(sorted(rng.sample(blues_pool, blue_n)))
            key = (reds, blues)
            if key in used:
                continue
            passed, total, hits = evaluate(reds, blues, check, history)
            if hits:
                continue                       # 命中历史完整 6+1：整张候选直接拒绝
            if mode == "strict" and passed != total:
                continue
            plan = CompoundPlan(
                reds=reds, blues=blues, expanded=expanded, cost=expanded * COST_PER_TICKET,
                passed=passed, total=total, history_hits=hits,
                max_overlap_singles=_max_overlap(reds, singles),
                overlap_prev=_max_overlap(reds, [p.reds for p in plans]),
            )
            if best is None:
                best = plan
            else:
                # 同率时：覆盖号码多优先，其次与单式/已选复式重合少
                k_new = (plan.pass_rate, plan.coverage, -max(plan.max_overlap_singles, plan.overlap_prev))
                k_old = (best.pass_rate, best.coverage, -max(best.max_overlap_singles, best.overlap_prev))
                if k_new > k_old:
                    best = plan
            if mode == "strict" and passed == total:
                break
        if best is None:
            reason = ("未找到全部底层单注都通过 D1 的复式" if mode == "strict"
                      else "未找到满足条件的复式（可能全部候选都命中历史）")
            raise CompoundError(f"{reason}（预算 {budget} 组，第 {len(plans) + 1} 张）")
        used.add((best.reds, best.blues))
        plans.append(best)
    return plans


def render_plan(plan: CompoundPlan, index: int, expand: bool = False) -> List[str]:
    """把一张复式渲染成文本行（输出格式与主程序风格一致）。"""
    reds = " ".join(f"{x:02d}" for x in plan.reds)
    blues = " ".join(f"{x:02d}" for x in plan.blues)
    lines = [f"\n复式{index}：红球[{len(plan.reds)}个] {reds}  + 蓝球[{len(plan.blues)}个] {blues}",
             f"  展开 {plan.expanded} 注｜成本 {plan.cost} 元｜"
             f"D1 通过 {plan.passed}/{plan.total}（{plan.pass_rate * 100:.1f}%）｜"
             f"历史重复 {plan.history_hits}",
             f"  与单式最大重合 {plan.max_overlap_singles} 个红球"
             + (f"｜与已有复式最大重合 {plan.overlap_prev} 个" if plan.overlap_prev else "")]
    if expand:
        lines.append("  底层单注：")
        for sub in combinations(plan.reds, 6):
            for b in plan.blues:
                lines.append(f"    {' '.join(f'{x:02d}' for x in sub)} + {b:02d}")
    return lines
