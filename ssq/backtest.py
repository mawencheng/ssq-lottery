"""回测层：超几何基线 + 滚动窗口回测（严格只用当期之前的数据）。"""
import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

from .config import Config
from .data import Draw
from .generator import build_context, generate


def hypergeom_pmf(m: int = 6, n: int = 6, N: int = 33) -> Dict[int, float]:
    """{命中个数: 概率}，单注红球命中数在“目标期均匀独立”下服从超几何。"""
    total = math.comb(N, n)
    out = {}
    for h in range(0, m + 1):
        if h <= n and (n - h) <= (N - m):
            out[h] = math.comb(m, h) * math.comb(N - m, n - h) / total
    return out


@dataclass(frozen=True)
class PeriodResult:
    index: int
    predicted: List[tuple]
    hits: List[int]


@dataclass(frozen=True)
class BacktestReport:
    periods: int
    per_period: List[PeriodResult]
    hit_dist: Dict[int, float]
    expected: Dict[int, float]
    z: float
    warnings: List[str] = field(default_factory=list)


def run_backtest(draws: Sequence[Draw], cfg: Config, *, k: int = 3,
                 scorer=None, start: Optional[int] = None,
                 seed: Optional[int] = None) -> BacktestReport:
    """对每个 t in [start, len(draws))：只用 draws[:t] 生成 k 注，统计与 draws[t] 的交集。

    任何特征都不得看到 draws[t] 及之后的数据。
    """
    draw_list = list(draws)
    start = 1 if start is None else int(start)
    per: List[PeriodResult] = []
    all_hits: List[int] = []
    warnings: List[str] = []
    for t in range(max(1, start), len(draw_list)):
        ctx = build_context(draw_list[:t], cfg)
        c = replace(cfg, generate_count=k, seed=seed if seed is None else seed + t)
        res = generate(c, ctx, k=k, scorer=scorer)
        target = set(draw_list[t][0])
        hits = [len(set(red) & target) for red in res.tickets]
        per.append(PeriodResult(t, list(zip(res.tickets, res.blues)), hits))
        all_hits.extend(hits)
        if res.exhausted:
            warnings.append(f"第{t}期生成不足：{len(res.tickets)}/{k}")
    exp = hypergeom_pmf()
    if not all_hits:
        return BacktestReport(0, per, {}, exp, 0.0, warnings or ["没有可回测的期数"])
    dist: Dict[int, int] = {}
    for h in all_hits:
        dist[h] = dist.get(h, 0) + 1
    hit_dist = {h: c / len(all_hits) for h, c in sorted(dist.items())}
    mean = sum(all_hits) / len(all_hits)
    e_mean = sum(h * p for h, p in exp.items())
    e_var = sum((h - e_mean) ** 2 * p for h, p in exp.items())
    z = (mean - e_mean) / (math.sqrt(e_var) / math.sqrt(len(all_hits))) if e_var > 0 else 0.0
    return BacktestReport(len(per), per, hit_dist, exp, z, warnings)
