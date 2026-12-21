"""生成层：上下文构建、通用生成、软排序生成。"""
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .config import Config
from .constraints import (RED_CODES, ConstraintContext, RejectCounter,
                          build_red_predicates, check_red, valid_blues)
from .data import Draw
from .features import build_profile
from .sampler import (EnumerativeSampler, Exhausted, GlobalSampler,
                      JitterQuotaSampler, PoolShortage, QuotaSampler,
                      effective_hwc_config)
from .scoring import weighted_sample


class NoValidBlue(Exception):
    """蓝球过滤条件过严：1~16 没有一个满足。"""


class _Dispersion:
    """注间分散度约束：任意两注红球重合上限 + 蓝球唯一。

    默认关闭（limit=None 且 unique=False）时不产生任何额外拒绝。
    连续失败达到预算后自动降级为不限制，保证不会 0 注或死循环。
    """

    def __init__(self, cfg: Config, k: int, blues: Sequence[int],
                 res: "GenerationResult"):
        self.limit = cfg.ticket_overlap_max
        self.unique = bool(cfg.unique_blue)
        self.k = k
        self.budget = max(20, 10 * max(1, k))
        self.rejects = 0
        if self.unique and len(blues) < k:
            res.warnings.append(f"可选蓝球仅 {len(blues)} 个 < {k} 注，蓝球唯一约束不可行，已自动关闭")
            res.dispersion_relaxed = True
            self.unique = False
        if self.limit == 0 and 6 * k > 33:
            res.warnings.append(f"ticket_overlap_max=0 与 {k} 注（需 {6 * k} 个不同红球）不可行，已自动关闭")
            res.dispersion_relaxed = True
            self.limit = None

    @property
    def active(self) -> bool:
        return self.limit is not None or self.unique

    def ok(self, tickets: Sequence[Tuple[int, ...]], blues: Sequence[int],
           red: Tuple[int, ...], blue: int) -> bool:
        if not self.active:
            return True
        if self.limit is not None:
            s = set(red)
            for t in tickets:
                if len(s & set(t)) > self.limit:
                    return False
        if self.unique and blue in blues:
            return False
        return True

    def note_reject(self, res: "GenerationResult") -> None:
        self.rejects += 1
        res.dispersion_rejected += 1
        if self.active and self.rejects >= self.budget:
            res.warnings.append(
                f"注间分散约束连续失败 {self.rejects} 次（预算 {self.budget}），"
                f"已降级为不限制，避免凑不满 {self.k} 注")
            res.dispersion_relaxed = True
            res.fallbacks += 1
            self.limit, self.unique = None, False


class _HistoryGuard:
    """历史完整 6+1 排除：只比对 (红球组合, 蓝球) 完全相同的注。

    默认关闭（cfg.exclude_history_full=False）时不产生任何拒绝。
    历史集合来自生成上下文；walk-forward 场景由调用方只传目标期之前的数据。
    连续失败达预算后自动降级，保证不会 0 注或死循环。
    """

    def __init__(self, cfg: Config, ctx: "ConstraintContext", res: "GenerationResult"):
        self.enabled = bool(cfg.exclude_history_full)
        self.history = ctx.history_full if self.enabled else frozenset()
        self.budget = max(50, 20 * max(1, cfg.generate_count))
        self.rejects = 0
        self.res = res

    @property
    def active(self) -> bool:
        return self.enabled

    def hit(self, red: Tuple[int, ...], blue: int) -> bool:
        return self.active and (tuple(red), int(blue)) in self.history

    def note_reject(self) -> None:
        self.rejects += 1
        self.res.history_excluded += 1
        if self.active and self.rejects >= self.budget:
            self.res.warnings.append(
                f"历史完整组合排除连续失败 {self.rejects} 次（预算 {self.budget}），"
                f"已降级为不排除，避免凑不满注数")
            self.res.history_relaxed = True
            self.res.fallbacks += 1
            self.enabled = False


@dataclass
class GenerationResult:
    tickets: List[Tuple[int, ...]]
    attempts: int = 0
    rejects: Dict[str, int] = field(default_factory=dict)
    duplicates_removed: int = 0
    fallbacks: int = 0
    exhausted: bool = False
    seed: Optional[int] = None
    warnings: List[str] = field(default_factory=list)
    blues: List[int] = field(default_factory=list)
    hwc_relaxed: bool = False
    dispersion_rejected: int = 0
    dispersion_relaxed: bool = False
    history_excluded: int = 0
    history_relaxed: bool = False


def build_context(draws: Sequence[Draw], cfg: Config) -> ConstraintContext:
    cfg = cfg.resolve()
    prof = build_profile(draws, cfg)
    last = tuple(sorted(int(v) for v in draws[-1][0])) if draws else ()
    hist = frozenset(
        (tuple(sorted(int(v) for v in reds)), int(blue)) for reds, blue in draws
    ) if cfg.exclude_history_full else frozenset()
    return ConstraintContext(miss=prof.red, last_red=last, cfg=cfg,
                             high_freq=prof.high_freq, draws_len=len(draws),
                             profile=prof, blue_miss=prof.blue,
                             history_full=hist)


def generate(cfg: Config, ctx: ConstraintContext, *, k: Optional[int] = None,
             sampler=None, scorer=None) -> GenerationResult:
    """新生成入口：配额采样 + 谓词校验（+ 可选打分软排序）。"""
    cfg = cfg.resolve()
    cfg.validate()
    k = cfg.generate_count if k is None else k
    rng = random.Random(cfg.seed)
    res = GenerationResult(tickets=[], seed=cfg.seed)
    counter = RejectCounter(RED_CODES)

    pools = (ctx.profile.hot, ctx.profile.warm, ctx.profile.cold)
    eff_cfg, relax_reason = effective_hwc_config(cfg, pools)
    if relax_reason:
        res.hwc_relaxed = True
        res.warnings.append(relax_reason)
    preds = build_red_predicates(eff_cfg)
    blues = valid_blues(cfg)
    if not blues:
        raise NoValidBlue("蓝球过滤条件过严：1~16 没有一个蓝球符合，请放宽 blue_* 参数")

    if sampler is None:
        q = eff_cfg.quota
        locked = (eff_cfg.min_hot == eff_cfg.max_hot == q.hot
                  and eff_cfg.min_warm == eff_cfg.max_warm == q.warm
                  and eff_cfg.min_cold == eff_cfg.max_cold == q.cold)
        if locked:
            try:
                sampler = QuotaSampler(pools, q, rng)
            except PoolShortage as e:
                res.fallbacks += 1
                res.warnings.append(f"冷热池容量不足（{e}），已降级为全局随机采样")
                sampler = GlobalSampler(range(1, 34), 6, rng)
        else:
            sampler = JitterQuotaSampler(pools, eff_cfg, rng)

    if scorer is not None:
        return _generate_scored(cfg, ctx, k, rng, res, counter, preds, sampler, scorer, blues)

    disp = _Dispersion(eff_cfg, k, blues, res)
    hist = _HistoryGuard(cfg, ctx, res)
    seen = set()
    while len(res.tickets) < k and res.attempts < cfg.max_try_times:
        try:
            red = tuple(sorted(sampler.draw()))
        except Exhausted:
            res.exhausted = True
            res.warnings.append("候选组合已耗尽（enumerate 模式），不是预算不足")
            break
        except PoolShortage as e:
            res.fallbacks += 1
            res.warnings.append(f"冷热池容量不足（{e}），已降级为全局随机采样")
            sampler = GlobalSampler(range(1, 34), 6, rng)
            continue
        res.attempts += 1
        chk = check_red(red, ctx, preds)
        if chk is not None:
            counter.record(chk.code)
            continue
        counter.record_pass()
        if cfg.dedupe:
            if red in seen:
                res.duplicates_removed += 1
                continue
            seen.add(red)
        blue = rng.choice(blues)
        if hist.hit(red, blue):
            hist.note_reject()
            continue
        if not disp.ok(res.tickets, res.blues, red, blue):
            disp.note_reject(res)
            continue
        res.tickets.append(red)
        res.blues.append(blue)

    res.rejects = counter.snapshot()
    if res.attempts >= cfg.max_try_times and len(res.tickets) < k:
        res.exhausted = True
        res.warnings.append(
            f"尝试预算(max_try_times={cfg.max_try_times})已耗尽，产出 {len(res.tickets)}/{k}；"
            f"这是预算不足，不是组合空间不足")
    return res


def _generate_scored(cfg, ctx, k, rng, res, counter, preds, sampler, scorer, blues):
    pool_size = max(k, int(cfg.candidate_pool_size))
    cands: List[Tuple[int, ...]] = []
    seen = set()
    while len(cands) < pool_size and res.attempts < cfg.max_try_times:
        try:
            red = tuple(sorted(sampler.draw()))
        except Exhausted:
            res.exhausted = True
            res.warnings.append("候选组合已耗尽（enumerate 模式）")
            break
        except PoolShortage as e:
            res.fallbacks += 1
            res.warnings.append(f"冷热池容量不足（{e}），已降级为全局随机采样")
            sampler = GlobalSampler(range(1, 34), 6, rng)
            continue
        res.attempts += 1
        chk = check_red(red, ctx, preds)
        if chk is not None:
            counter.record(chk.code)
            continue
        counter.record_pass()
        if red in seen:
            continue
        seen.add(red)
        cands.append(red)

    if cands:
        scored = [(float(scorer.score(r)[0]), r) for r in cands]
        mu = sum(v for v, _ in scored) / len(scored)
        sd = (sum((v - mu) ** 2 for v, _ in scored) / len(scored)) ** 0.5
        norm = [(((v - mu) / sd) if sd > 0 else 0.0, r) for v, r in scored]
        lam = -1.0 / max(1e-9, float(cfg.score_temperature))
        disp = _Dispersion(cfg, k, blues, res)
        hist = _HistoryGuard(cfg, ctx, res)
        want = min(len(norm), k * 3 if (disp.active or hist.active) else k)
        pending: List[Tuple[int, ...]] = []
        for _z, red in weighted_sample(norm, want, rng, lam):
            blue = rng.choice(list(blues))
            if hist.hit(red, blue):
                hist.note_reject()
                pending.append(red)
                continue
            if disp.ok(res.tickets, res.blues, red, blue):
                res.tickets.append(red)
                res.blues.append(blue)
            else:
                disp.note_reject(res)
                pending.append(red)
            if len(res.tickets) >= k:
                break
        for red in pending:                  # 降级补齐：候选不够时放宽约束，保证注数
            if len(res.tickets) >= k:
                break
            if red in res.tickets:
                continue
            blue = rng.choice(list(blues))
            if hist.hit(red, blue):
                alt = [b for b in blues if not hist.hit(red, b)]
                if alt:
                    blue = rng.choice(alt)
                else:
                    res.history_relaxed = True
                    res.warnings.append("该注所有可选蓝球都会命中历史完整组合，已放宽")
            res.tickets.append(red)
            res.blues.append(blue)
            res.dispersion_relaxed = True
        if res.dispersion_relaxed and disp.active:
            res.warnings.append("候选池内可用注不足，已放宽注间分散约束补齐注数")

    res.rejects = counter.snapshot()
    if len(res.tickets) < k and res.attempts >= cfg.max_try_times and not res.exhausted:
        res.exhausted = True
        res.warnings.append(f"尝试预算(max_try_times={cfg.max_try_times})已耗尽，"
                            f"产出 {len(res.tickets)}/{k}；这是预算不足，不是组合空间不足")
    return res


def generate_scored(rng, draw_red: Callable[[], Tuple[int, ...]], blues: Sequence[int], *,
                    k: int, pool_size: int, lam: float,
                    accept: Callable[[Tuple[int, ...]], bool],
                    mass_fn: Callable[[Sequence[int], int], Tuple[float, List[str]]],
                    blue_picker: Callable[[random.Random, Sequence[int]], int],
                    max_attempts: int = 20000):
    """候选池 + 软加权无放回抽样。返回 [(red_list, blue, score, reasons), ...]。"""
    cands: List[Tuple[int, ...]] = []
    seen = set()
    while len(cands) < pool_size and max_attempts > 0:
        max_attempts -= 1
        red = tuple(sorted(draw_red()))
        if red in seen or not accept(red):
            continue
        seen.add(red)
        cands.append(red)
    if not cands:
        return []
    scored = []
    for red in cands:
        blue = blue_picker(rng, blues)
        sc, reasons = mass_fn(red, blue)
        scored.append((float(sc), red, blue, reasons))
    vals = [s for s, _r, _b, _rs in scored]
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
    norm = [(((s - mu) / sd) if sd > 0 else 0.0, r, b, s, rs) for s, r, b, rs in scored]
    picked = weighted_sample(norm, min(k, len(norm)), rng, lam)
    return [(list(r), b, s, rs) for _z, r, b, s, rs in picked]
