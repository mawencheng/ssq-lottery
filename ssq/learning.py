# -*- coding: utf-8 -*-
"""号码级在线学习（仅分析/回测，不参与默认生成逻辑）。

对每个红球 1~33 做二分类：预测第 t 期「该号码是否出现」。
所有特征只依赖 draws[:t]（最多回看 100 期），逐期 walk-forward：
先用截至 t 的模型预测第 t 期，再用第 t 期真实结果更新权重，禁止未来数据泄漏。

设计约束（刻意保守，避免过拟合）：
    - 特征固定 10 个，不做特征搜索；
    - 线性模型（逻辑回归）+ L2，学习率/正则都取常用默认，不做调参；
    - 预热期不足时不出预测，评估区间只统计 warmup 之后。
"""
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

NUM_RED = 33
MISS_CAP = 43          # 遗漏封顶，与主程序 window_period 一致
HOT_MISS = 3           # 遗漏<=3 视为热号（与主程序 hot_threshold 一致）
COLD_MISS = 8          # 遗漏>8 视为冷号（与主程序 warm_threshold 一致）
LOOKBACK = 100         # 特征最多回看期数

FEATURE_NAMES: Tuple[str, ...] = (
    "miss",          # 当前遗漏（封顶 43），除以 43
    "freq10",        # 近 10 期出现频率
    "freq43",        # 近 43 期出现频率
    "freq100",       # 近 100 期出现频率
    "is_hot",        # 遗漏<=3
    "is_cold",       # 遗漏>8
    "is_odd",        # 号码奇偶
    "zone",          # 三区位置：-1 / 0 / +1
    "prev_hit",      # 上期是否出现（重号）
    "prev_neighbor",  # 上期是否出现邻号（n-1 或 n+1）
)


def _reds(draw) -> Tuple[int, ...]:
    """兼容两种数据形状：((6 个红球), 蓝) 或 6/7 元扁平序列。"""
    if isinstance(draw[0], (tuple, list)):
        return tuple(int(v) for v in draw[0])
    return tuple(int(v) for v in draw[:6])


def _blue(draw) -> Optional[int]:
    if isinstance(draw[0], (tuple, list)):
        return int(draw[1])
    return int(draw[6]) if len(draw) > 6 else None


def _zone_of(num: int) -> int:
    if num <= 11:
        return 0
    if num <= 22:
        return 1
    return 2


def build_features(draws: Sequence[Sequence[int]], end: int) -> List[List[float]]:
    """构造第 end 期（0-based，即预测 draws[end]）的 33×10 特征矩阵。

    只读取 draws[max(0, end-LOOKBACK):end]，因此天然不含未来信息。
    """
    feats = [[0.0] * len(FEATURE_NAMES) for _ in range(NUM_RED)]
    if end <= 0:
        return feats

    window = [_reds(d) for d in draws[max(0, end - LOOKBACK):end]]
    last = set(window[-1])
    cnt10 = Counter(n for d in window[-10:] for n in d)
    cnt43 = Counter(n for d in window[-43:] for n in d)
    cnt100 = Counter(n for d in window for n in d)
    n43 = len(window[-43:])
    n100 = len(window)

    for num in range(1, NUM_RED + 1):
        miss = MISS_CAP
        for back in range(len(window)):
            if num in window[len(window) - 1 - back]:
                miss = back
                break
        neighbor = (num - 1) in last or (num + 1) in last
        feats[num - 1] = [
            min(miss, MISS_CAP) / MISS_CAP,
            cnt10[num] / 10.0,
            cnt43[num] / float(n43 or 1),
            cnt100[num] / float(n100 or 1),
            1.0 if miss <= HOT_MISS else 0.0,
            1.0 if miss > COLD_MISS else 0.0,
            float(num % 2),
            float(_zone_of(num) - 1),
            1.0 if num in last else 0.0,
            1.0 if neighbor else 0.0,
        ]
    return feats


class RunningScaler:
    """逐期累积的标准化器（Welford）。只用已过去的样本更新。"""

    def __init__(self, n_features: int):
        self.n = 0
        self.mean = [0.0] * n_features
        self.m2 = [0.0] * n_features

    def update(self, x: Sequence[float]) -> None:
        self.n += 1
        for i, v in enumerate(x):
            delta = v - self.mean[i]
            self.mean[i] += delta / self.n
            self.m2[i] += delta * (v - self.mean[i])

    def transform(self, x: Sequence[float]) -> List[float]:
        out = []
        for i, v in enumerate(x):
            sd = math.sqrt(self.m2[i] / (self.n - 1)) if self.n > 1 else 0.0
            out.append((v - self.mean[i]) / sd if sd > 1e-9 else 0.0)
        return out


class LogisticModel:
    """纯 Python 逻辑回归（SGD + L2），特征已标准化，偏置单独维护。"""

    kind = "linear"

    def __init__(self, n_features: int, l2: float = 1e-3):
        self.w = [0.0] * n_features
        self.b = 0.0
        self.l2 = l2

    def proba(self, x: Sequence[float]) -> float:
        z = self.b + sum(wi * xi for wi, xi in zip(self.w, x))
        return _sigmoid(z)

    def update(self, x: Sequence[float], y: int, lr: float) -> None:
        p = self.proba(x)
        g = p - y
        for i, xi in enumerate(x):
            self.w[i] -= lr * (g * xi + self.l2 * self.w[i])
        self.b -= lr * g

    def describe_weights(self) -> List[Tuple[str, float]]:
        return list(zip(FEATURE_NAMES, self.w))


class MLPModel:
    """单隐层小 MLP（tanh 隐层 + sigmoid 输出，SGD + L2），纯标准库。

    结构 10 → hidden(默认 8) → 1，参数不到 100 个，刻意保持小容量；
    初始化用传入 seed，保证可复现。特征同样先标准化。
    """

    kind = "mlp"

    def __init__(self, n_features: int, hidden: int = 8, l2: float = 1e-4,
                 seed: int = 0):
        self.hidden = hidden
        self.l2 = l2
        rng = random.Random(seed)
        scale1 = 1.0 / math.sqrt(n_features)
        scale2 = 1.0 / math.sqrt(hidden)
        self.w1 = [[rng.uniform(-scale1, scale1) for _ in range(n_features)]
                   for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        self.w2 = [rng.uniform(-scale2, scale2) for _ in range(hidden)]
        self.b2 = 0.0

    def _hidden(self, x: Sequence[float]) -> List[float]:
        return [math.tanh(b + sum(wi * xi for wi, xi in zip(row, x)))
                for b, row in zip(self.b1, self.w1)]

    def proba(self, x: Sequence[float]) -> float:
        h = self._hidden(x)
        return _sigmoid(self.b2 + sum(w * hi for w, hi in zip(self.w2, h)))

    def update(self, x: Sequence[float], y: int, lr: float) -> None:
        h = self._hidden(x)
        dz2 = _sigmoid(self.b2 + sum(w * hi for w, hi in zip(self.w2, h))) - y
        dz1 = [dz2 * self.w2[k] * (1.0 - h[k] * h[k]) for k in range(self.hidden)]
        for k in range(self.hidden):
            self.w2[k] -= lr * (dz2 * h[k] + self.l2 * self.w2[k])
        self.b2 -= lr * dz2
        for k in range(self.hidden):
            row = self.w1[k]
            for j, xj in enumerate(x):
                row[j] -= lr * (dz1[k] * xj + self.l2 * row[j])
            self.b1[k] -= lr * dz1[k]

    def describe_weights(self) -> List[Tuple[str, float]]:
        """按特征给出“隐层权重绝对值均值”，用于和线性版对照符号/量级。"""
        out = []
        for j, name in enumerate(FEATURE_NAMES):
            out.append((name, sum(abs(self.w1[k][j]) for k in range(self.hidden))
                        / self.hidden))
        return out


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _auc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """秩和法 AUC（正负样本都存在时才有定义）。"""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum = sum(r for r, y in zip(ranks, labels) if y == 1)
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def _z_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


@dataclass
class WalkForwardResult:
    """walk-forward 评估结果（逐期记录 + 汇总统计）。"""

    warmup: int
    kind: str = "linear"
    periods: List[int] = field(default_factory=list)            # 目标期下标
    probs: List[List[float]] = field(default_factory=list)      # 每期 33 个概率
    hits: List[int] = field(default_factory=list)               # top6 命中数
    aucs: List[float] = field(default_factory=list)
    logloss: List[float] = field(default_factory=list)
    model: Optional[object] = None
    scaler: Optional[RunningScaler] = None

    # ---- 汇总 ----
    def summary(self) -> Dict[str, object]:
        n = len(self.periods)
        if n == 0:
            return {"n_periods": 0}
        auc_mean = sum(self.aucs) / n
        auc_sd = (sum((a - auc_mean) ** 2 for a in self.aucs) / (n - 1)) ** 0.5 if n > 1 else 0.0
        auc_se = auc_sd / math.sqrt(n) if n > 1 else float("inf")
        auc_z = (auc_mean - 0.5) / auc_se if auc_se > 0 else 0.0

        hit_mean = sum(self.hits) / n
        hit_sd = (sum((h - hit_mean) ** 2 for h in self.hits) / (n - 1)) ** 0.5 if n > 1 else 0.0
        hit_se = hit_sd / math.sqrt(n) if n > 1 else float("inf")
        base_hit = 36.0 / 33.0                     # 6*6/33
        hit_z = (hit_mean - base_hit) / hit_se if hit_se > 0 else 0.0

        dist = Counter(self.hits)
        return {
            "n_periods": n,
            "warmup": self.warmup,
            "auc_mean": auc_mean,
            "auc_sd": auc_sd,
            "auc_se": auc_se,
            "auc_z": auc_z,
            "auc_p": _z_p(auc_z),
            "auc_ci": (auc_mean - 1.96 * auc_se, auc_mean + 1.96 * auc_se),
            "logloss": sum(self.logloss) / n,
            "hits_mean": hit_mean,
            "hits_se": hit_se,
            "hits_z": hit_z,
            "hits_p": _z_p(hit_z),
            "hits_base": base_hit,
            "hits_dist": {k: dist.get(k, 0) for k in range(7)},
        }


def run_walk_forward(draws: Sequence[Sequence[int]], *, warmup: int = 100,
                     lr: float = 0.05, l2: float = 1e-3, seed: int = 0,
                     shuffle: bool = True, model: str = "linear",
                     hidden: int = 8) -> WalkForwardResult:
    """逐期在线学习。第 t 期只用 draws[:t] 造特征，预测后才用 draws[t] 更新。

    model="linear" 为逻辑回归；model="mlp" 为单隐层小 MLP（tanh 隐层）。
    """
    kind = "mlp" if model in ("mlp", "nonlinear") else "linear"
    if kind == "mlp":
        mdl: object = MLPModel(len(FEATURE_NAMES), hidden=hidden, l2=l2, seed=seed)
    else:
        mdl = LogisticModel(len(FEATURE_NAMES), l2=l2)
    scaler = RunningScaler(len(FEATURE_NAMES))
    rng = random.Random(seed)
    res = WalkForwardResult(warmup=warmup, kind=kind)

    if warmup >= len(draws):
        return res

    for x in build_features(draws, warmup):        # 用预热期之前的样本初始化标准化
        scaler.update(x)

    order = list(range(NUM_RED))
    for t in range(warmup, len(draws)):
        raw = build_features(draws, t)
        std = [scaler.transform(x) for x in raw]
        probs = [mdl.proba(x) for x in std]
        truth = set(_reds(draws[t]))
        labels = [1 if num in truth else 0 for num in range(1, NUM_RED + 1)]

        top6 = tuple(sorted(sorted(range(NUM_RED), key=lambda i: (-probs[i], i + 1))[:6]))
        hit = sum(1 for i in top6 if labels[i] == 1)

        res.periods.append(t)
        res.probs.append(probs)
        res.hits.append(hit)
        a = _auc(labels, probs)
        res.aucs.append(0.5 if a is None else a)
        eps = 1e-15
        res.logloss.append(-sum(y * math.log(p + eps) + (1 - y) * math.log(1 - p + eps)
                                for y, p in zip(labels, probs)) / NUM_RED)

        # ---- 先预测，再用本期真实结果更新（顺序不可颠倒）----
        for x in raw:
            scaler.update(x)
        if shuffle:
            rng.shuffle(order)
        for i in order:
            mdl.update(std[i], labels[i], lr)

    res.model = mdl
    res.scaler = scaler
    return res


def paired_auc_diff(base: WalkForwardResult, other: WalkForwardResult) -> Dict[str, float]:
    """同一批目标期上两个模型的逐期 AUC 配对差（other − base）。"""
    if base.periods != other.periods:
        raise ValueError("两个结果的评估期不一致，无法配对比较")
    diffs = [b - a for a, b in zip(base.aucs, other.aucs)]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5 if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("inf")
    z = mean / se if se > 0 else 0.0
    return {"n": n, "mean": mean, "se": se, "z": z, "p": _z_p(z),
            "ci": (mean - 1.96 * se, mean + 1.96 * se)}


# ====================== 奖级判定（与官方规则一致） ======================
def prize_level(red_hits: int, blue_hit: bool) -> Optional[int]:
    """按命中数返回奖级 1~6；未中奖返回 None。"""
    if red_hits == 6:
        return 1 if blue_hit else 2
    if red_hits == 5:
        return 3 if blue_hit else 4
    if red_hits == 4:
        return 4 if blue_hit else 5
    if red_hits == 3 and blue_hit:
        return 5
    if red_hits <= 2 and blue_hit:
        return 6
    return None


def tier_probabilities() -> Dict[int, float]:
    """单注各奖级的精确概率（红球超几何 × 蓝球 1/16）。"""
    from math import comb
    total = comb(33, 6)
    ph = {k: comb(6, k) * comb(27, 6 - k) / total for k in range(7)}
    pb = 1.0 / 16.0
    return {
        1: ph[6] * pb,
        2: ph[6] * (1 - pb),
        3: ph[5] * pb,
        4: ph[5] * (1 - pb) + ph[4] * pb,
        5: ph[4] * (1 - pb) + ph[3] * pb,
        6: pb * (ph[0] + ph[1] + ph[2]),
    }


def simulate_tickets(result: WalkForwardResult, draws: Sequence[Sequence[int]], *,
                     tickets: int = 3, seed: int = 1) -> Dict[str, object]:
    """每个评估期按模型概率出 n 注：第 1 注取 top6，其余按概率无放回加权抽样。

    蓝球取均匀随机（1..16），避免把模型没学到的信息算进结果。
    """
    rng = random.Random(seed)
    counts: Counter = Counter()
    n_tickets = 0
    for idx, t in enumerate(result.periods):
        probs = result.probs[idx]
        truth = set(_reds(draws[t]))
        picks: List[Tuple[int, ...]] = [tuple(sorted(
            sorted(range(1, NUM_RED + 1), key=lambda n: (-probs[n - 1], n))[:6]))]
        while len(picks) < tickets:
            pool = [(n, probs[n - 1]) for n in range(1, NUM_RED + 1)
                    if all(n not in p for p in picks)]
            chosen: List[int] = []
            while len(chosen) < 6:
                remain = [(n, w) for n, w in pool if n not in chosen]
                total = sum(w for _, w in remain)
                if total <= 1e-12:
                    chosen.append(rng.choice([n for n, _ in remain]))
                    continue
                r = rng.random() * total
                acc = 0.0
                for n, w in remain:
                    acc += w
                    if acc >= r:
                        chosen.append(n)
                        break
            picks.append(tuple(sorted(chosen)))
        real_blue = _blue(draws[t])
        for red in picks:
            blue = rng.randint(1, 16)
            hit = sum(1 for n in red if n in truth)
            lvl = prize_level(hit, real_blue is not None and blue == real_blue)
            counts[lvl] += 1
            n_tickets += 1
    exp = tier_probabilities()
    return {
        "tickets": n_tickets,
        "counts": dict(counts),
        "expected": {k: exp[k] * n_tickets for k in range(1, 7)},
        "win_rate": sum(v for k, v in counts.items() if k is not None) / n_tickets,
        "expected_win_rate": sum(exp.values()),
    }
