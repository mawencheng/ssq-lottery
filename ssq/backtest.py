"""回测层：超几何基线 + walk-forward 滚动回测 + 同注数随机基线 + CSV 落盘。

核心口径（P0）：
    对每个目标期 t，只用 draws[:t]（第 t 期之前的数据）重建遗漏/冷热/高频特征，
    再调用与主程序相同的生成入口 generate() 产出 k 注，与 draws[t] 真实开奖比对，
    统计红球命中数、蓝球命中、奖级次数。

重要结论：单注命中数在“目标期均匀独立”下恒为超几何分布，与选号策略无关。
回测只能验证实现无泄漏、无偏，**不能**证明任何策略优于随机。
"""
import csv
import math
import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config
from .data import Draw
from .generator import build_context, generate
from .probability import PRIZE_PROB, prize_level, total_win_fraction

RED_N, RED_K, BLUE_N = 33, 6, 16
DEFAULT_SEED = 20241214
PRIZE_LEVELS = tuple(range(1, 7))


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
    """单期回测结果。hits / blue_hits / levels 与 predicted 逐注一一对应。"""
    index: int
    predicted: List[Tuple[Tuple[int, ...], int]]
    hits: List[int]
    blue_hits: List[bool] = field(default_factory=list)
    levels: List[int] = field(default_factory=list)
    attempts: int = 0
    hwc: List[Tuple[int, int, int]] = field(default_factory=list)
    high_freq_size: int = 0
    hwc_relaxed: bool = False


@dataclass(frozen=True)
class BacktestReport:
    periods: int
    per_period: List[PeriodResult]
    hit_dist: Dict[int, float]          # 实测红球命中数分布（概率）
    expected: Dict[int, float]          # 超几何理论分布
    z: float                            # 红球平均命中数相对理论的 z 值
    warnings: List[str] = field(default_factory=list)
    seed: Optional[int] = None
    tickets_total: int = 0
    mean_hits: float = 0.0
    blue_hit_rate: float = 0.0
    blue_expected_rate: float = 1.0 / BLUE_N
    blue_z: float = 0.0
    level_counts: Dict[int, int] = field(default_factory=dict)
    expected_level_counts: Dict[int, float] = field(default_factory=dict)
    win_rate: float = 0.0
    expected_win_rate: float = 0.0
    attempts_total: int = 0
    acceptance_rate: float = 0.0
    relaxed_periods: int = 0


def _judge(predicted: Sequence[Tuple[Sequence[int], int]],
           target: Draw) -> Tuple[List[int], List[bool], List[int]]:
    """逐注与真实开奖比对：红球命中数、蓝球是否命中、奖级（0=未中奖）。"""
    win_red, win_blue = target
    hits: List[int] = []
    blue_hits: List[bool] = []
    levels: List[int] = []
    for red, blue in predicted:
        h = len(set(int(x) for x in red) & set(int(x) for x in win_red))
        b = int(blue) == int(win_blue)
        hits.append(h)
        blue_hits.append(b)
        levels.append(prize_level(red, blue, win_red, win_blue))
    return hits, blue_hits, levels


def _summarize(per: List[PeriodResult], expected: Dict[int, float],
               seed: Optional[int], warnings: List[str]) -> BacktestReport:
    all_hits = [h for p in per for h in p.hits]
    blue_hits = [b for p in per for b in p.blue_hits]
    levels = [lv for p in per for lv in p.levels]
    n = len(all_hits)
    if n == 0:
        return BacktestReport(len(per), per, {}, expected, 0.0,
                              warnings or ["没有可回测的期数"], seed)

    counts: Dict[int, int] = {}
    for h in all_hits:
        counts[h] = counts.get(h, 0) + 1
    hit_dist = {h: c / n for h, c in sorted(counts.items())}

    mean = sum(all_hits) / n
    e_mean = sum(h * p for h, p in expected.items())
    e_var = sum((h - e_mean) ** 2 * p for h, p in expected.items())
    z = (mean - e_mean) / (math.sqrt(e_var) / math.sqrt(n)) if e_var > 0 else 0.0

    p0 = 1.0 / BLUE_N
    b_rate = sum(1 for b in blue_hits if b) / n
    b_se = math.sqrt(p0 * (1 - p0) / n)
    b_z = (b_rate - p0) / b_se if b_se > 0 else 0.0

    level_counts = {lv: 0 for lv in PRIZE_LEVELS}
    for lv in levels:
        if lv in level_counts:
            level_counts[lv] += 1
    exp_levels = {lv: n * float(PRIZE_PROB[lv]) for lv in PRIZE_LEVELS}
    win_rate = sum(1 for lv in levels if lv > 0) / n
    attempts = sum(p.attempts for p in per)
    acceptance = n / attempts if attempts else 0.0
    relaxed = sum(1 for p in per if p.hwc_relaxed)

    return BacktestReport(len(per), per, hit_dist, expected, z, warnings, seed, n,
                          mean, b_rate, p0, b_z, level_counts, exp_levels,
                          win_rate, float(total_win_fraction()), attempts,
                          acceptance, relaxed)


def run_backtest(draws: Sequence[Draw], cfg: Config, *, k: int = 3,
                 scorer=None, start: Optional[int] = None,
                 seed: Optional[int] = None) -> BacktestReport:
    """对每个 t in [start, len(draws))：只用 draws[:t] 生成 k 注，与 draws[t] 比对。

    任何特征都不得看到 draws[t] 及之后的数据；每期重建一份特征快照。
    """
    draw_list = list(draws)
    cfg = cfg.resolve()
    start = 1 if start is None else int(start)
    per: List[PeriodResult] = []
    warnings: List[str] = []
    for t in range(max(1, start), len(draw_list)):
        ctx = build_context(draw_list[:t], cfg)
        c = replace(cfg, generate_count=k,
                    seed=None if seed is None else seed + t)
        res = generate(c, ctx, k=k, scorer=scorer)
        predicted = list(zip(res.tickets, res.blues))
        hits, blue_hits, levels = _judge(predicted, draw_list[t])
        hwc = [ctx.profile.composition(red) for red in res.tickets] if ctx.profile else []
        per.append(PeriodResult(t, predicted, hits, blue_hits, levels,
                                res.attempts, hwc, len(ctx.high_freq),
                                res.hwc_relaxed))
        if len(predicted) < k:
            warnings.append(f"第{t}期生成不足：{len(predicted)}/{k}")
        elif res.hwc_relaxed:
            warnings.append(f"第{t}期冷热池容量不足，配额已运行期放宽")
    return _summarize(per, hypergeom_pmf(), seed, warnings)


def run_random_baseline(draws: Sequence[Draw], *, k: int = 3,
                        start: Optional[int] = None, seed: Optional[int] = None,
                        counts: Optional[Sequence[int]] = None) -> BacktestReport:
    """同注数随机基线：每期均匀随机 6 红（1..33）+ 1 蓝（1..16）。

    counts 给定时按每期指定注数生成（用于与生成器逐期严格同注数对齐）。
    """
    draw_list = list(draws)
    start = 1 if start is None else int(start)
    seed = DEFAULT_SEED if seed is None else seed
    per: List[PeriodResult] = []
    for t in range(max(1, start), len(draw_list)):
        n = int(counts[t - max(1, start)]) if counts is not None else k
        rng = random.Random(seed + t)
        predicted = [(tuple(sorted(rng.sample(range(1, RED_N + 1), RED_K))),
                      rng.randint(1, BLUE_N)) for _ in range(n)]
        hits, blue_hits, levels = _judge(predicted, draw_list[t])
        per.append(PeriodResult(t, predicted, hits, blue_hits, levels, attempts=n))
    return _summarize(per, hypergeom_pmf(), seed, [])


# ---------------- CSV 落盘 ----------------
PERIOD_FIELDS = ("period", "draw_index", "ticket_count", "tickets", "red_hits",
                 "blue_hits", "levels", "red_hit_sum", "blue_hit_count", "best_level")


def _join(values: Sequence[object], fmt=None) -> str:
    if fmt is None:
        return ",".join(str(v) for v in values)
    return ",".join(fmt(v) for v in values)


def write_periods_csv(report: BacktestReport, path: str,
                      periods: Optional[Sequence[object]] = None) -> str:
    """逐期明细：每期一行，命中明细用逗号分隔（CSV 自动加引号）。"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(PERIOD_FIELDS)
        for p in report.per_period:
            label = periods[p.index] if periods is not None and p.index < len(periods) else p.index
            tickets = ";".join(
                " ".join(f"{int(n):02d}" for n in red) + f"+{int(blue):02d}"
                for red, blue in p.predicted)
            w.writerow([
                label, p.index, len(p.hits), tickets,
                _join(p.hits), _join(p.blue_hits, lambda b: "1" if b else "0"),
                _join(p.levels),
                sum(p.hits), sum(1 for b in p.blue_hits if b),
                max(p.levels) if p.levels else 0,
            ])
    return path


def summary_rows(gen: BacktestReport, base: Optional[BacktestReport] = None) -> List[Tuple[str, object, object, object]]:
    """(指标, 生成器, 随机基线, 理论值)；理论值只在有解析式时给出。"""
    base = base or gen
    exp = gen.expected
    e_mean = sum(h * p for h, p in exp.items())
    rows: List[Tuple[str, object, object, object]] = [
        ("periods", gen.periods, base.periods, ""),
        ("tickets_total", gen.tickets_total, base.tickets_total, ""),
        ("attempts_total", gen.attempts_total, base.attempts_total, ""),
        ("acceptance_rate", round(gen.acceptance_rate, 6), round(base.acceptance_rate, 6), ""),
        ("relaxed_periods", gen.relaxed_periods, base.relaxed_periods, ""),
        ("red_mean_hits", round(gen.mean_hits, 6), round(base.mean_hits, 6), round(e_mean, 6)),
        ("red_z", round(gen.z, 4), round(base.z, 4), 0.0),
    ]
    for h in range(0, 7):
        rows.append((f"red_hit_rate_{h}", round(gen.hit_dist.get(h, 0.0), 6),
                     round(base.hit_dist.get(h, 0.0), 6), round(exp.get(h, 0.0), 6)))
    rows.append(("blue_hit_rate", round(gen.blue_hit_rate, 6),
                 round(base.blue_hit_rate, 6), round(gen.blue_expected_rate, 6)))
    rows.append(("blue_z", round(gen.blue_z, 4), round(base.blue_z, 4), 0.0))
    rows.append(("win_rate", round(gen.win_rate, 6), round(base.win_rate, 6),
                 round(gen.expected_win_rate, 6)))
    for lv in PRIZE_LEVELS:
        rows.append((f"prize_level_{lv}_count", gen.level_counts.get(lv, 0),
                     base.level_counts.get(lv, 0),
                     round(gen.expected_level_counts.get(lv, 0.0), 4)))
    return rows


def write_summary_csv(gen: BacktestReport, path: str,
                      base: Optional[BacktestReport] = None) -> str:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("metric", "generated", "random_baseline", "theory"))
        for row in summary_rows(gen, base):
            w.writerow(row)
    return path
