"""采样层：配额采样 / 全局采样 / 枚举采样。"""
import itertools
import random
from typing import List, Optional, Sequence, Tuple

from .config import Config, Quota
from .constraints import ConstraintContext, Predicate, build_red_predicates, check_red
from .features import split_pools


class PoolShortage(Exception):
    """运行期池容量不足（数据状态，不是配置错误）。"""

    def __init__(self, pool: str, need: int, have: int):
        self.pool, self.need, self.have = pool, need, have
        super().__init__(f"{pool} 池需要 {need} 个，实际只有 {have} 个")


class Exhausted(Exception):
    """候选空间已耗尽。"""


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
    """mode='quota' 遍历 热×配额×温×配额×冷×配额；mode='valid' 遍历 C(33,6) 全过滤。"""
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
    q = cfg.quota
    out = []
    for ch in itertools.combinations(hot, q.hot):
        for cw in itertools.combinations(warm, q.warm):
            for cc in itertools.combinations(cold, q.cold):
                out.append(tuple(sorted(ch + cw + cc)))
    out.sort()
    return out
