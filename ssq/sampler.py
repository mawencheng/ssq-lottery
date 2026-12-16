"""采样层：配额采样 / 配额抖动（区间）/ 全局采样 / 枚举采样。"""
import itertools
import random
from dataclasses import replace
from math import comb
from typing import List, Optional, Sequence, Tuple

from .config import Config, ConfigError, Quota
from .constraints import ConstraintContext, Predicate, build_red_predicates, check_red
from .features import split_pools


class PoolShortage(Exception):
    """运行期池容量不足（数据状态，不是配置错误）。"""

    def __init__(self, pool: str, need: int, have: int):
        self.pool, self.need, self.have = pool, need, have
        super().__init__(f"{pool} 池需要 {need} 个，实际只有 {have} 个")


class QuotaInfeasible(Exception):
    """在给定池容量下，配置的冷热区间凑不出总数=6 的配额。"""

    def __init__(self, bounds: dict, caps: Sequence[int]):
        self.bounds = dict(bounds)
        self.caps = tuple(caps)
        super().__init__(f"冷热区间 {bounds} 在池容量 {tuple(caps)} 下不可行")


class Exhausted(Exception):
    """候选空间已耗尽。"""


def resolve_quota(cfg: Config, rng: Optional[random.Random] = None,
                  pool_sizes: Optional[Sequence[int]] = None) -> Tuple[int, int, int]:
    """按 min_/max_ 区间抽一个 (热,温,冷) 配额；区间锁死时直接返回 nominal。

    pool_sizes 给定时额外约束 q_i <= 池容量；找不到可行配额抛 QuotaInfeasible，
    由调用方决定是否放宽（保证不会静默产出 0 注）。
    """
    rand = rng if rng is not None else random
    base = (int(cfg.quota.hot), int(cfg.quota.warm), int(cfg.quota.cold))
    if sum(base) != 6:
        raise ConfigError("QUOTA_SUM",
                          {"hot": base[0], "warm": base[1], "cold": base[2], "total": sum(base)},
                          f"sample_take_* 之和必须=6，当前 {base[0]}+{base[1]}+{base[2]}={sum(base)}")
    for pool, qv, lo, hi in (("hot", base[0], cfg.min_hot, cfg.max_hot),
                             ("warm", base[1], cfg.min_warm, cfg.max_warm),
                             ("cold", base[2], cfg.min_cold, cfg.max_cold)):
        if not (lo <= qv <= hi):
            raise ConfigError("QUOTA_MISMATCH",
                              {"pool": pool, "quota": qv, "min": lo, "max": hi},
                              f"采样配额 {pool}={qv} 不在校验区间 [{lo},{hi}] 内")
    locked = (cfg.min_hot == cfg.max_hot == base[0]
              and cfg.min_warm == cfg.max_warm == base[1]
              and cfg.min_cold == cfg.max_cold == base[2])
    caps = None if pool_sizes is None else tuple(int(v) for v in pool_sizes)
    if locked:
        if caps is None or all(q <= c for q, c in zip(base, caps)):
            return base
        raise QuotaInfeasible({"hot": (cfg.min_hot, cfg.max_hot),
                               "warm": (cfg.min_warm, cfg.max_warm),
                               "cold": (cfg.min_cold, cfg.max_cold)}, caps)
    # 在区间内枚举全部可行配额；有权重时按组合数加权，保证“合法空间内均匀”。
    cap_h = 6 if caps is None else caps[0]
    cap_w = 6 if caps is None else caps[1]
    cap_c = 6 if caps is None else caps[2]
    cands = []
    for h in range(max(0, cfg.min_hot), min(6, cfg.max_hot, cap_h) + 1):
        for w in range(max(0, cfg.min_warm), min(6 - h, cfg.max_warm, cap_w) + 1):
            c = 6 - h - w
            if not (cfg.min_cold <= c <= min(cfg.max_cold, cap_c)):
                continue
            weight = comb(cap_h, h) * comb(cap_w, w) * comb(cap_c, c) if caps else 1
            if weight > 0:
                cands.append((weight, (h, w, c)))
    if not cands:
        if caps is not None:
            raise QuotaInfeasible({"hot": (cfg.min_hot, cfg.max_hot),
                                   "warm": (cfg.min_warm, cfg.max_warm),
                                   "cold": (cfg.min_cold, cfg.max_cold)}, caps)
        raise ConfigError("QUOTA_INFEASIBLE",
                          {"hot": (cfg.min_hot, cfg.max_hot), "warm": (cfg.min_warm, cfg.max_warm),
                           "cold": (cfg.min_cold, cfg.max_cold)},
                          "冷热校验区间无法凑出总数=6 的配额，请调整 min_/max_ 区间")
    return rand.choices([q for _w, q in cands], weights=[w for w, _q in cands], k=1)[0]


def _quota_feasible(cfg: Config, caps: Sequence[int]) -> bool:
    for h in range(max(0, cfg.min_hot), min(6, cfg.max_hot, caps[0]) + 1):
        for w in range(max(0, cfg.min_warm), min(6 - h, cfg.max_warm, caps[1]) + 1):
            c = 6 - h - w
            if cfg.min_cold <= c <= min(cfg.max_cold, caps[2]):
                return True
    return False


def _nearest_feasible_quota(cfg: Config, caps: Sequence[int]) -> Tuple[int, int, int]:
    """池容量固定时，找与 nominal 最接近的可行配额（用于运行期降级）。"""
    nominal = (int(cfg.quota.hot), int(cfg.quota.warm), int(cfg.quota.cold))
    best = None
    for h in range(0, min(6, caps[0]) + 1):
        for w in range(0, min(6 - h, caps[1]) + 1):
            c = 6 - h - w
            if c < 0 or c > caps[2]:
                continue
            dist = abs(h - nominal[0]) + abs(w - nominal[1]) + abs(c - nominal[2])
            key = (dist, abs(h - nominal[0]) + abs(w - nominal[1]))
            if best is None or key < best[0]:
                best = (key, (h, w, c))
    if best is None:
        raise ConfigError("POOL_CAPACITY",
                          {"caps": tuple(caps)},
                          f"三个冷热池总容量 {sum(caps)} < 6，无法生成 6 个红球")
    return best[1]


def effective_hwc_config(cfg: Config, pools: Sequence[Sequence[int]]) -> Tuple[Config, str]:
    """返回 (有效配置, 降级说明)。池容量足够时原样返回。

    区间仍可行 → 不动；区间不可行（如冷池为空）→ 把冷热配额放宽到最接近
    nominal 的可行值，并同步收紧 HWC 谓词边界，避免“采样到了但校验永远不过”的 0 注。
    """
    caps = tuple(len(p) for p in pools)
    if _quota_feasible(cfg, caps):
        return cfg, ""
    q = _nearest_feasible_quota(cfg, caps)
    eff = replace(cfg, min_hot=q[0], max_hot=q[0], min_warm=q[1], max_warm=q[1],
                  min_cold=q[2], max_cold=q[2], quota=Quota(*q))
    return eff, (f"冷热池容量不足（热/温/冷={caps[0]}/{caps[1]}/{caps[2]}），"
                 f"配额由 {cfg.quota.hot}/{cfg.quota.warm}/{cfg.quota.cold} "
                 f"放宽为 {q[0]}/{q[1]}/{q[2]}")


class QuotaSampler:
    """互斥池按配额采样；容量不足抛 PoolShortage。"""

    def __init__(self, pools: Sequence[Sequence[int]], quota: Quota, rng: random.Random):
        quota.validate()
        self.pools = tuple(tuple(p) for p in pools)
        self.quota = quota
        self.rng = rng

    def draw(self) -> Tuple[int, ...]:
        need = (self.quota.hot, self.quota.warm, self.quota.cold)
        for name, q, pool in zip(("hot", "warm", "cold"), need, self.pools):
            if len(pool) < q:
                raise PoolShortage(name, q, len(pool))
        out: List[int] = []
        for q, pool in zip(need, self.pools):
            out.extend(self.rng.sample(list(pool), q))
        return tuple(sorted(out))

    def describe(self) -> dict:
        return {"sampler": "quota",
                "quota": (self.quota.hot, self.quota.warm, self.quota.cold),
                "pools": tuple(len(p) for p in self.pools)}


class JitterQuotaSampler:
    """每次 draw 在冷热区间内按池容量抽一个可行配额（配额抖动）。"""

    def __init__(self, pools: Sequence[Sequence[int]], cfg: Config, rng: random.Random):
        self.pools = tuple(tuple(p) for p in pools)
        self.cfg = cfg
        self.rng = rng
        self.caps = tuple(len(p) for p in self.pools)

    def draw(self) -> Tuple[int, ...]:
        qh, qw, qc = resolve_quota(self.cfg, self.rng, self.caps)
        out: List[int] = []
        for q, pool in zip((qh, qw, qc), self.pools):
            out.extend(self.rng.sample(list(pool), q))
        return tuple(sorted(out))

    def describe(self) -> dict:
        return {"sampler": "quota_jitter",
                "bounds": ((self.cfg.min_hot, self.cfg.max_hot),
                           (self.cfg.min_warm, self.cfg.max_warm),
                           (self.cfg.min_cold, self.cfg.max_cold)),
                "pools": self.caps}


class GlobalSampler:
    """1..33 全局均匀抽 6 个。"""

    def __init__(self, universe: Sequence[int], k: int, rng: random.Random):
        self.universe = tuple(universe)
        self.k = k
        self.rng = rng

    def draw(self) -> Tuple[int, ...]:
        return tuple(sorted(self.rng.sample(list(self.universe), self.k)))

    def describe(self) -> dict:
        return {"sampler": "global", "universe": len(self.universe), "k": self.k}


class EnumerativeSampler:
    """预枚举空间无放回抽取。"""

    def __init__(self, space: Sequence[Tuple[int, ...]], rng: random.Random):
        self._space = list(space)
        self._idx = list(range(len(self._space)))
        rng.shuffle(self._idx)
        self._ptr = 0
        self.rng = rng

    def draw(self) -> Tuple[int, ...]:
        if self._ptr >= len(self._idx):
            raise Exhausted("候选空间已耗尽")
        v = self._space[self._idx[self._ptr]]
        self._ptr += 1
        return tuple(v)

    def describe(self) -> dict:
        return {"sampler": "enumerate", "space": len(self._space)}


def enumerate_space(cfg: Config, ctx: ConstraintContext, *, mode: str = "quota",
                    preds: Optional[Sequence[Predicate]] = None) -> List[Tuple[int, ...]]:
    """mode='quota' 遍历冷热区间内全部可行配额的组合；mode='valid' 遍历 C(33,6) 全过滤。"""
    cfg = cfg.resolve()
    if mode == "valid":
        ps = preds if preds is not None else build_red_predicates(cfg)
        out: List[Tuple[int, ...]] = []
        for comb in itertools.combinations(range(1, 34), 6):
            if check_red(comb, ctx, ps) is None:
                out.append(comb)
        return out
    hot, warm, cold = split_pools(ctx.miss, hot_threshold=cfg.hot_threshold,
                                  warm_threshold=cfg.warm_threshold)
    pools = (hot, warm, cold)
    caps = tuple(len(p) for p in pools)
    out = []
    for qh, qw, qc in feasible_quotas(cfg, caps):
        for ch in itertools.combinations(hot, qh):
            for cw in itertools.combinations(warm, qw):
                for cc in itertools.combinations(cold, qc):
                    out.append(tuple(sorted(ch + cw + cc)))
    out.sort()
    return out


def feasible_quotas(cfg: Config, caps: Sequence[int]):
    """枚举区间与池容量都允许的全部 (热,温,冷) 配额。"""
    for h in range(max(0, cfg.min_hot), min(6, cfg.max_hot, caps[0]) + 1):
        for w in range(max(0, cfg.min_warm), min(6 - h, cfg.max_warm, caps[1]) + 1):
            c = 6 - h - w
            if cfg.min_cold <= c <= min(cfg.max_cold, caps[2]):
                yield (h, w, c)
