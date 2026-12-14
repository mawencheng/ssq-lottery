"""特征层：遗漏映射、冷热池、高频集合、特征快照。"""
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Sequence, Tuple

from .config import Config
from .data import Draw


def build_red_miss_map(draw_list: List, window: int, cap: int) -> Dict[int, int]:
    """红球遗漏字典 {红球号: 遗漏期数}（与旧实现逐位等价）。"""
    miss_map = {n: window for n in range(1, 34)}
    recent_draws = draw_list[-window:] if len(draw_list) > window else draw_list
    for idx, draw in enumerate(reversed(recent_draws)):
        for num in draw[0]:
            if miss_map[num] == window:
                miss_map[num] = idx
    for k in miss_map:
        if miss_map[k] > cap:
            miss_map[k] = cap
    return miss_map


def build_blue_miss_map(draw_list: List, window: int, cap: int) -> Dict[int, int]:
    """蓝球遗漏字典 1~16，逻辑同红球。"""
    miss_map = {n: window for n in range(1, 17)}
    recent_draws = draw_list[-window:] if len(draw_list) > window else draw_list
    for idx, draw in enumerate(reversed(recent_draws)):
        b = draw[1]
        if miss_map[b] == window:
            miss_map[b] = idx
    for k in miss_map:
        if miss_map[k] > cap:
            miss_map[k] = cap
    return miss_map


def build_miss_map(draws: Sequence[Draw], *, window: int, cap: int, kind: str = "red") -> Dict[int, int]:
    data = list(draws)
    if kind == "red":
        return build_red_miss_map(data, window, cap)
    return build_blue_miss_map(data, window, cap)


def split_pools(miss: Mapping[int, int], *, hot_threshold: int,
                warm_threshold: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """按遗漏阈值拆成 热/温/冷 三池（升序元组）。"""
    hot, warm, cold = [], [], []
    for num in sorted(miss):
        m = miss[num]
        if m <= hot_threshold:
            hot.append(num)
        elif m <= warm_threshold:
            warm.append(num)
        else:
            cold.append(num)
    return tuple(hot), tuple(warm), tuple(cold)


def recent_freq(draws: Sequence[Draw], n: int) -> Dict[int, int]:
    """近 n 期每个红球出现次数（1..33，未出现记 0）。"""
    take = list(draws)[-n:] if len(draws) >= n else list(draws)
    cnt = {v: 0 for v in range(1, 34)}
    for reds, _ in take:
        for r in reds:
            cnt[int(r)] += 1
    return cnt


def high_freq_set(freq: Mapping[int, int], *, mode: str = "threshold",
                  threshold=None, top_k: int = 10) -> FrozenSet[int]:
    """纯函数版高频集合；threshold 模式只统计出现过的号。"""
    items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    if mode == "topK":
        return frozenset(n for n, _ in items[:top_k])
    t = 0 if threshold is None else int(threshold)
    return frozenset(n for n, c in freq.items() if c > 0 and c >= t)


@dataclass(frozen=True)
class MissProfile:
    """不可变特征快照；回测时每期重建，禁止缓存到全局。"""
    red: Mapping[int, int]
    blue: Mapping[int, int]
    hot: Tuple[int, ...]
    warm: Tuple[int, ...]
    cold: Tuple[int, ...]
    freq: Mapping[int, int]
    high_freq: FrozenSet[int]
    window: int
    cap: int
    hot_threshold: int = 3
    warm_threshold: int = 8

    def classify(self, n: int) -> str:
        m = self.red[n]
        if m <= self.hot_threshold:
            return "hot"
        if m <= self.warm_threshold:
            return "warm"
        return "cold"

    def composition(self, red: Sequence[int]) -> Tuple[int, int, int]:
        h = w = c = 0
        for n in red:
            k = self.classify(n)
            if k == "hot":
                h += 1
            elif k == "warm":
                w += 1
            else:
                c += 1
        return h, w, c


def build_profile(draws: Sequence[Draw], cfg: Config) -> MissProfile:
    cfg = cfg.resolve()
    data = list(draws)
    red = build_red_miss_map(data, cfg.window_period, cfg.miss_cap)
    blue = build_blue_miss_map(data, cfg.window_period, cfg.miss_cap)
    hot, warm, cold = split_pools(red, hot_threshold=cfg.hot_threshold,
                                  warm_threshold=cfg.warm_threshold)
    freq = recent_freq(data, cfg.recent_window)
    hf = high_freq_set(freq, mode=cfg.high_freq_mode,
                       threshold=cfg.recent_high_freq_threshold,
                       top_k=cfg.recent_high_freq_top_k)
    return MissProfile(red=red, blue=blue, hot=hot, warm=warm, cold=cold,
                       freq=freq, high_freq=hf, window=cfg.window_period, cap=cfg.miss_cap,
                       hot_threshold=cfg.hot_threshold, warm_threshold=cfg.warm_threshold)
