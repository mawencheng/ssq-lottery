"""报表层：启动自检、近 N 期统计、大众度表格。只做展示，不参与生成。"""
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .config import Config, freq_mean, suggest_freq_threshold
from .constraints import ConstraintContext
from .metrics import calc_odd_even, count_consecutive_groups, count_zone


@dataclass(frozen=True)
class ConfigIssue:
    level: str
    code: str
    message: str
    detail: dict = field(default_factory=dict)


def _quota_space_total(pools, q) -> int:
    return (math.comb(len(pools[0]), q.hot) * math.comb(len(pools[1]), q.warm)
            * math.comb(len(pools[2]), q.cold))


def _high_freq_pass_rate(pools, q, hf) -> float:
    non = [len([n for n in p if n not in hf]) for p in pools]
    total = _quota_space_total(pools, q)
    if total == 0:
        return 1.0
    fail = 1
    for have, need in zip(non, (q.hot, q.warm, q.cold)):
        if have < need:
            return 1.0
        fail *= math.comb(have, need)
    return 1.0 - fail / total


def audit(cfg: Config, ctx: ConstraintContext) -> List[ConfigIssue]:
    """启动自检：只提示，不抛异常、不改变行为。"""
    cfg = cfg.resolve()
    issues: List[ConfigIssue] = []

    if cfg.max_single_miss is None:
        issues.append(ConfigIssue("WARN", "DEAD_FILTER",
                                  "RED_SINGLE_MISS 恒真：遗漏已按 miss_cap 封顶，"
                                  "max_single_miss>=封顶值等价于“不限制”，永不拒绝",
                                  {"max_single_miss": cfg.max_single_miss, "miss_cap": cfg.miss_cap}))
    if cfg.blue_miss_max is None:
        issues.append(ConfigIssue("WARN", "DEAD_FILTER",
                                  "BLUE_MISS 恒真：蓝球遗漏同样封顶，"
                                  "blue_miss_max>=封顶值等价于“不限制”，永不拒绝",
                                  {"blue_miss_max": cfg.blue_miss_max, "miss_cap": cfg.miss_cap}))
    if cfg.enable_recent_high_freq and ctx.profile is not None:
        pools = (ctx.profile.hot, ctx.profile.warm, ctx.profile.cold)
        rate = _high_freq_pass_rate(pools, cfg.quota, ctx.high_freq)
        if rate >= 0.999:
            issues.append(ConfigIssue("WARN", "NEAR_DEAD",
                                      f"RED_HIGH_FREQ 通过率 {rate:.5%}（≥99.9%），"
                                      f"min_need_high_freq_num={cfg.min_need_high_freq_num} 几乎不产生过滤",
                                      {"pass_rate": rate, "min_need": cfg.min_need_high_freq_num}))
    locked = (cfg.min_hot == cfg.max_hot == cfg.quota.hot
              and cfg.min_warm == cfg.max_warm == cfg.quota.warm
              and cfg.min_cold == cfg.max_cold == cfg.quota.cold)
    if locked:
        issues.append(ConfigIssue("INFO", "SAMPLER_LOCKED",
                                  "冷热区间与采样配额双重锁死（min==max==配额），"
                                  "单独放宽 min_/max_ 不会生效；只改校验区间即可触发“配额抖动”",
                                  {"quota": (cfg.quota.hot, cfg.quota.warm, cfg.quota.cold)}))
    mean_hits = freq_mean(cfg.recent_window)
    if cfg.enable_recent_high_freq and cfg.recent_high_freq_threshold < mean_hits:
        issues.append(ConfigIssue("WARN", "STALE_THRESHOLD",
                                  f"高频阈值 {cfg.recent_high_freq_threshold} 低于"
                                  f"近{cfg.recent_window}期均值 {mean_hits:.2f}，区分度弱；"
                                  f"按窗口推荐值为 {suggest_freq_threshold(cfg.recent_window)}",
                                  {"threshold": cfg.recent_high_freq_threshold, "mean": mean_hits,
                                   "suggest": suggest_freq_threshold(cfg.recent_window)}))
    if cfg.enable_ac_filter and cfg.ac_max < 10:
        issues.append(ConfigIssue("WARN", "INTENT_CONFLICT",
                                  f"AC 上限={cfg.ac_max}：注释称“只排除扎堆号（低AC）”，"
                                  f"但上限同时排除了 AC=10（最离散，85,308注=7.70%）；"
                                  f"若只想去掉扎堆，请把 ac_max 设为 10",
                                  {"ac_min": cfg.ac_min, "ac_max": cfg.ac_max}))
    if ctx.draws_len < cfg.window_period:
        issues.append(ConfigIssue("WARN", "SHORT_WINDOW",
                                  f"历史仅 {ctx.draws_len} 期 < 遗漏窗口 {cfg.window_period} 期，"
                                  f"遗漏统计不稳",
                                  {"have": ctx.draws_len, "need": cfg.window_period}))
    return issues


def stat_recent_report(draw_list: List, recent_n: int) -> Optional[dict]:
    """近 N 期报表（只做展示，不参与过滤）。"""
    take = draw_list[-recent_n:] if len(draw_list) >= recent_n else draw_list
    if not take:
        return None
    red_odd_list, red_sum_list = [], []
    zone_cnt_dict = defaultdict(int)
    red_hit_freq = defaultdict(int)
    has_consec_count = 0
    blue_list = []
    blue_hit_freq = defaultdict(int)
    for reds, blue in take:
        odd, _ = calc_odd_even(list(reds))
        red_odd_list.append(odd)
        red_sum_list.append(sum(reds))
        zone_cnt_dict[count_zone(list(reds))] += 1
        cg, _ = count_consecutive_groups(sorted(reds))
        if cg > 0:
            has_consec_count += 1
        for r in reds:
            red_hit_freq[r] += 1
        blue_list.append(blue)
        blue_hit_freq[blue] += 1
    return {
        "period_total": len(take),
        "red_odd": red_odd_list,
        "red_sum": red_sum_list,
        "zone_dist": dict(zone_cnt_dict),
        "red_consec_rate": has_consec_count / len(take),
        "red_freq": sorted(red_hit_freq.items(), key=lambda x: (-x[1], x[0])),
        "blue_list": blue_list,
        "blue_freq": sorted(blue_hit_freq.items(), key=lambda x: (-x[1], x[0])),
    }


def mass_level(score: float) -> str:
    """大众度分档：<0.35 低 / <0.55 中 / 否则 高（越低越不易撞号）。"""
    return "低" if score < 0.35 else ("中" if score < 0.55 else "高")


def render_mass_table(scored: Sequence[Tuple[List[int], int, float, List[str]]]) -> str:
    """“大众度一览”表（追加列，不改旧行文）。"""
    lines = ["\n【大众度一览】（越低越不易与他人撞号；仅用于降低分奖风险，不提高中奖率）"]
    lines.append(f"{'序号':<4}{'红球':<30}{'蓝球':<6}{'大众度':<8}主要理由")
    for i, (red, blue, sc, reasons) in enumerate(scored, 1):
        red_s = " ".join(f"{n:02d}" for n in red)
        lvl = mass_level(sc)
        lines.append(f"{i:<4}{red_s:<30}{blue:02d}    {sc:.3f}({lvl})  {'；'.join(reasons)}")
    return "\n".join(lines)
