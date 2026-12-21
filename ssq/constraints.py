"""约束层：谓词（Predicate）+ 拒绝计数。纯函数、无 RNG、无 I/O。"""
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from .config import Config
from .metrics import (calc_ac_value, calc_odd_even, count_consecutive_groups,
                      count_repeat, count_zone)

RED_CODES = ("RED_ODD_EVEN", "RED_ZONE", "RED_REPEAT", "RED_CONSEC", "RED_SUM",
             "RED_AC", "RED_SINGLE_MISS", "RED_HWC", "RED_HIGH_FREQ")
BLUE_CODES = ("BLUE_MISS", "BLUE_PARITY", "BLUE_SIZE")


@dataclass(frozen=True)
class ConstraintContext:
    """单次生成/校验所需的一切外部状态（不可变）。"""
    miss: Mapping[int, int]
    last_red: Tuple[int, ...]
    cfg: Config
    high_freq: FrozenSet[int] = frozenset()
    draws_len: int = 0
    profile: object = None
    blue_miss: Optional[Mapping[int, int]] = None
    # 历史完整 6+1 组合集合（仅当 cfg.exclude_history_full=True 时非空）
    history_full: FrozenSet[Tuple[Tuple[int, ...], int]] = frozenset()


@dataclass(frozen=True)
class Check:
    ok: bool
    code: str
    detail: dict = field(default_factory=dict)


Predicate = Callable[[Tuple[int, ...], ConstraintContext], Check]


def _p_odd_even(cfg: Config) -> Predicate:
    def fn(x, ctx):
        odd, even = calc_odd_even(list(x))
        ok = (cfg.min_odd <= odd <= cfg.max_odd) and (cfg.min_even <= even <= cfg.max_even)
        return Check(ok, "RED_ODD_EVEN",
                     {"odd": odd, "even": even,
                      "odd_range": (cfg.min_odd, cfg.max_odd),
                      "even_range": (cfg.min_even, cfg.max_even)})
    return fn


def _p_zone(cfg: Config) -> Predicate:
    def fn(x, ctx):
        z = count_zone(list(x), cfg.zone_ranges)
        ok = all(cfg.min_zone_cnt <= t <= cfg.max_zone_cnt for t in z)
        return Check(ok, "RED_ZONE", {"zone": z, "range": (cfg.min_zone_cnt, cfg.max_zone_cnt)})
    return fn


def _p_repeat(cfg: Config) -> Predicate:
    def fn(x, ctx):
        r = count_repeat(list(x), list(ctx.last_red))
        ok = cfg.min_repeat <= r <= cfg.max_repeat
        return Check(ok, "RED_REPEAT", {"repeat": r, "range": (cfg.min_repeat, cfg.max_repeat)})
    return fn


def _p_consec(cfg: Config) -> Predicate:
    def fn(x, ctx):
        cg, cl = count_consecutive_groups(list(x))
        ok = True
        if not cfg.allow_consecutive and cg > 0:
            ok = False
        if cg > cfg.max_consec_group or cl > cfg.max_consec_len:
            ok = False
        return Check(ok, "RED_CONSEC",
                     {"groups": cg, "max_len": cl, "allow": cfg.allow_consecutive,
                      "max_group": cfg.max_consec_group, "max_len_limit": cfg.max_consec_len})
    return fn


def _p_sum(cfg: Config) -> Predicate:
    def fn(x, ctx):
        s = sum(x)
        return Check(cfg.min_sum <= s <= cfg.max_sum, "RED_SUM",
                     {"sum": s, "range": (cfg.min_sum, cfg.max_sum)})
    return fn


def _p_ac(cfg: Config) -> Predicate:
    def fn(x, ctx):
        if not cfg.enable_ac_filter:
            return Check(True, "RED_AC", {"enabled": False})
        ac = calc_ac_value(list(x))
        return Check(cfg.ac_min <= ac <= cfg.ac_max, "RED_AC",
                     {"ac": ac, "range": (cfg.ac_min, cfg.ac_max)})
    return fn


def _p_single_miss(cfg: Config) -> Predicate:
    def fn(x, ctx):
        lo = cfg.min_single_miss
        hi = cfg.max_single_miss
        bad = [(n, ctx.miss[n]) for n in x
               if ctx.miss[n] < lo or (hi is not None and ctx.miss[n] > hi)]
        return Check(not bad, "RED_SINGLE_MISS", {"violations": bad[:3], "range": (lo, hi)})
    return fn


def _p_hwc(cfg: Config) -> Predicate:
    def fn(x, ctx):
        h = w = c = 0
        for n in x:
            m = ctx.miss[n]
            if m <= cfg.hot_threshold:
                h += 1
            elif m <= cfg.warm_threshold:
                w += 1
            else:
                c += 1
        ok = (cfg.min_hot <= h <= cfg.max_hot
              and cfg.min_warm <= w <= cfg.max_warm
              and cfg.min_cold <= c <= cfg.max_cold)
        return Check(ok, "RED_HWC", {"hwc": (h, w, c),
                                     "range": ((cfg.min_hot, cfg.max_hot),
                                               (cfg.min_warm, cfg.max_warm),
                                               (cfg.min_cold, cfg.max_cold))})
    return fn


def _p_high_freq(cfg: Config) -> Predicate:
    def fn(x, ctx):
        need = cfg.min_need_high_freq_num
        if (not cfg.enable_recent_high_freq) or need <= 0 or not ctx.high_freq:
            return Check(True, "RED_HIGH_FREQ",
                         {"enabled": cfg.enable_recent_high_freq, "need": need, "hit": None})
        hit = sum(1 for v in x if v in ctx.high_freq)
        return Check(hit >= need, "RED_HIGH_FREQ",
                     {"hit": hit, "need": need, "set_size": len(ctx.high_freq)})
    return fn


def build_red_predicates(cfg: Config) -> Tuple[Predicate, ...]:
    """顺序固定：奇偶→三区→重号→连号→和值→AC→单号遗漏→冷热→高频。"""
    return (_p_odd_even(cfg), _p_zone(cfg), _p_repeat(cfg), _p_consec(cfg),
            _p_sum(cfg), _p_ac(cfg), _p_single_miss(cfg), _p_hwc(cfg), _p_high_freq(cfg))


def build_blue_predicates(cfg: Config):
    def p_miss(b, ctx):
        m = (ctx.blue_miss or {}).get(b, 0)
        hi = cfg.blue_miss_max
        ok = m >= cfg.blue_miss_min and (hi is None or m <= hi)
        return Check(ok, "BLUE_MISS", {"blue": b, "miss": m, "range": (cfg.blue_miss_min, hi)})

    def p_parity(b, ctx):
        ok = not ((cfg.blue_parity_rule == "奇" and b % 2 == 0)
                  or (cfg.blue_parity_rule == "偶" and b % 2 == 1))
        return Check(ok, "BLUE_PARITY", {"blue": b, "rule": cfg.blue_parity_rule})

    def p_size(b, ctx):
        ok = not ((cfg.blue_size_rule == "小" and not (1 <= b <= 8))
                  or (cfg.blue_size_rule == "大" and not (9 <= b <= 16)))
        return Check(ok, "BLUE_SIZE", {"blue": b, "rule": cfg.blue_size_rule})

    return (p_miss, p_parity, p_size)


def valid_blues(cfg: Config) -> List[int]:
    """一次性算出全部合法蓝球。"""
    preds = build_blue_predicates(cfg)
    dummy = ConstraintContext(miss={}, last_red=(), cfg=cfg)
    return [b for b in range(cfg.blue_min, cfg.blue_max + 1)
            if all(p(b, dummy).ok for p in preds)]


def check_red(red: Sequence[int], ctx: ConstraintContext,
              preds: Sequence[Predicate]) -> Optional[Check]:
    """返回第一个失败的 Check；全通过返回 None。内部先 sorted(red)。"""
    x = tuple(sorted(int(v) for v in red))
    for p in preds:
        c = p(x, ctx)
        if not c.ok:
            return c
    return None


def explain_red(red: Sequence[int], ctx: ConstraintContext,
                preds: Sequence[Predicate]) -> List[Check]:
    x = tuple(sorted(int(v) for v in red))
    return [p(x, ctx) for p in preds]


class RejectCounter:
    """按 code 归因的拒绝计数器。"""

    def __init__(self, codes: Sequence[str]):
        self.codes = tuple(codes)
        self._cnt = {c: 0 for c in self.codes}
        self.passed = 0

    def record(self, code: str) -> None:
        self._cnt[code] = self._cnt.get(code, 0) + 1

    def record_pass(self) -> None:
        self.passed += 1

    def snapshot(self) -> Dict[str, int]:
        out = dict(self._cnt)
        out["__pass__"] = self.passed
        return out

    def pass_rate(self) -> Dict[str, float]:
        total = self.passed + sum(self._cnt.values())
        if total == 0:
            return {c: 1.0 for c in self.codes}
        return {c: 1.0 - self._cnt[c] / total for c in self.codes}
