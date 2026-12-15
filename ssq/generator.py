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


def build_context(draws: Sequence[Draw], cfg: Config) -> ConstraintContext:
    cfg = cfg.resolve()
    prof = build_profile(draws, cfg)
    last = tuple(sorted(int(v) for v in draws[-1][0])) if draws else ()
    return ConstraintContext(miss=prof.red, last_red=last, cfg=cfg,
                             high_freq=prof.high_freq, draws_len=len(draws),
                             profile=prof, blue_miss=prof.blue)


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
        res.tickets.append(red)
        res.blues.append(rng.choice(blues))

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
        for _z, red in weighted_sample(norm, min(k, len(norm)), rng, lam):
            res.tickets.append(red)
            res.blues.append(rng.choice(list(blues)))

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
