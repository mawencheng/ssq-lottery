"""精确概率层：双色球 6 个奖级的组合数学概率（Fraction，无浮点误差）。

单注固定 6 红 + 1 蓝；开奖结果等概率取自 C(33,6)×16 = 17,721,088 种。
对任意一注，命中各奖级的概率只取决于「自身与固定开奖结果的匹配模式」，
因此**任意两注的六个奖级概率完全相同**（见 tests/test_probability.py）。
"""
from fractions import Fraction
from math import comb
from typing import Dict, Optional, Sequence, Tuple

RED_N, RED_K, BLUE_N = 33, 6, 16
TOTAL = comb(RED_N, RED_K) * BLUE_N          # 17,721,088

LEVEL_NAMES = {1: "一等奖", 2: "二等奖", 3: "三等奖",
               4: "四等奖", 5: "五等奖", 6: "六等奖"}
LEVEL_RULES = {
    1: "6红+1蓝",
    2: "6红+0蓝",
    3: "5红+1蓝",
    4: "5红+0蓝 或 4红+1蓝",
    5: "4红+0蓝 或 3红+1蓝",
    6: "2红+1蓝 或 1红+1蓝 或 0红+1蓝",
}
FIXED_PRIZES = {3: 3000, 4: 200, 5: 10, 6: 5}   # 三~六等奖固定奖金（元）


def _ways(red_hit: int, blue_hit: bool) -> int:
    """恰好命中 red_hit 个红球、蓝球命中/不命中的组合数。"""
    blue_ways = 1 if blue_hit else (BLUE_N - 1)
    return comb(RED_K, red_hit) * comb(RED_N - RED_K, RED_K - red_hit) * blue_ways


LEVEL_WAYS = {
    1: _ways(6, True),
    2: _ways(6, False),
    3: _ways(5, True),
    4: _ways(5, False) + _ways(4, True),
    5: _ways(4, False) + _ways(3, True),
    6: _ways(2, True) + _ways(1, True) + _ways(0, True),
}
PRIZE_PROB: Dict[int, Fraction] = {lv: Fraction(w, TOTAL) for lv, w in LEVEL_WAYS.items()}


def total_win_ways() -> int:
    return sum(LEVEL_WAYS.values())


def total_win_fraction() -> Fraction:
    return Fraction(total_win_ways(), TOTAL)


def fixed_return_fraction() -> Fraction:
    """三~六等奖的精确期望返还（元/注）。"""
    return sum(PRIZE_PROB[lv] * FIXED_PRIZES[lv] for lv in FIXED_PRIZES)


def validate_ticket(red: Sequence[int], blue: int) -> Tuple[Tuple[int, ...], int]:
    """校验一注合法性，返回 (升序红球元组, 蓝球)。"""
    try:
        reds = tuple(int(x) for x in red)
        b = int(blue)
    except (TypeError, ValueError):
        raise ValueError("号码必须是整数")
    if len(reds) != 6:
        raise ValueError(f"红球必须是 6 个，当前 {len(reds)} 个")
    if len(set(reds)) != 6:
        raise ValueError(f"红球不能重复：{list(reds)}")
    if any(not (1 <= x <= 33) for x in reds):
        raise ValueError(f"红球必须在 1..33：{list(reds)}")
    if not (1 <= b <= 16):
        raise ValueError(f"蓝球必须在 1..16：{b}")
    return tuple(sorted(reds)), b


def ticket_probabilities(red: Sequence[int], blue: int) -> Dict[int, Fraction]:
    """返回该注六个奖级的精确概率。任意合法两注结果完全相同。"""
    validate_ticket(red, blue)
    return dict(PRIZE_PROB)


def prize_level(ticket_red: Sequence[int], ticket_blue: int,
                win_red: Sequence[int], win_blue: int) -> int:
    """给定开奖号码，返回该注中奖等级（0=未中奖）。用于核对规则。"""
    r = len(set(ticket_red) & set(win_red))
    b = int(ticket_blue) == int(win_blue)
    if r == 6:
        return 1 if b else 2
    if r == 5:
        return 3 if b else 4
    if r == 4:
        return 4 if b else 5
    if r == 3:
        return 5 if b else 0
    if r <= 2 and b:
        return 6
    return 0


def fmt_fraction(fr: Fraction) -> str:
    """优先用统一分母（样本空间）表示，便于对照；否则用约分形式。"""
    if TOTAL % fr.denominator == 0:
        return f"{fr.numerator * (TOTAL // fr.denominator):,}/{TOTAL:,}"
    return f"{fr.numerator:,}/{fr.denominator:,}"


def fmt_decimal(fr: Fraction, digits: int = 10) -> str:
    return f"{float(fr):.{digits}f}"
