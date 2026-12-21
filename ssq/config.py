"""配置层：Config / Quota / 派生字段 / 校验。纯数据，不读模块全局。"""
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple


class ConfigError(ValueError):
    """参数配置错误：必须显式抛出，禁止静默降级。"""

    def __init__(self, code: str, detail: Optional[dict] = None, message: str = ""):
        self.code = code
        self.detail = dict(detail or {})
        self.message = message or code
        super().__init__(f"[{code}] {self.message}")


def suggest_freq_threshold(recent_n: int, margin: float = 1.5) -> int:
    """按窗口推荐高频阈值：期数×6/33（均值）+ margin。"""
    return max(2, int(round(recent_n * 6 / 33 + margin)))


def freq_mean(recent_n: int) -> float:
    """近 N 期每号平均出现次数 = N*6/33。"""
    return recent_n * 6.0 / 33.0


@dataclass(frozen=True)
class Quota:
    """冷热采样配额（分布参数）。总和必须为 6。"""

    hot: int = 3
    warm: int = 2
    cold: int = 1

    @property
    def total(self) -> int:
        return self.hot + self.warm + self.cold

    def validate(self) -> None:
        if min(self.hot, self.warm, self.cold) < 0:
            raise ConfigError("QUOTA_NEGATIVE",
                              {"hot": self.hot, "warm": self.warm, "cold": self.cold},
                              "冷热配额不能为负")
        if self.total != 6:
            raise ConfigError("QUOTA_SUM",
                              {"hot": self.hot, "warm": self.warm, "cold": self.cold,
                               "total": self.total},
                              f"冷热配额之和必须=6，当前 {self.hot}+{self.warm}+{self.cold}={self.total}")


@dataclass(frozen=True)
class Config:
    """运行期配置快照。默认值与参数区保持一致；resolve() 落定派生字段。"""

    # ---- 数据窗口 ----
    window_period: int = 43
    miss_cap: Optional[int] = None
    recent_window: int = 43
    # ---- 奇偶 ----
    min_odd: int = 1
    max_odd: int = 5
    min_even: int = 1
    max_even: int = 5
    # ---- 三区 ----
    zone_ranges: Tuple[Tuple[int, int], ...] = ((1, 11), (12, 22), (23, 33))
    min_zone_cnt: int = 0
    max_zone_cnt: int = 5
    # ---- 重号 / 连号 / 和值 ----
    min_repeat: int = 0
    max_repeat: int = 3
    allow_consecutive: bool = True
    max_consec_group: int = 3
    max_consec_len: int = 3
    min_sum: int = 40
    max_sum: int = 150
    # ---- AC ----
    enable_ac_filter: bool = True
    ac_min: int = 5
    ac_max: int = 10
    # ---- 冷热 ----
    hot_threshold: int = 3
    warm_threshold: int = 8
    quota: Quota = field(default_factory=Quota)
    min_hot: int = 1
    max_hot: int = 6
    min_warm: int = 0
    max_warm: int = 4
    min_cold: int = 0
    max_cold: int = 3
    min_single_miss: int = 0
    max_single_miss: Optional[int] = None
    # ---- 高频 ----
    enable_recent_high_freq: bool = True
    high_freq_mode: str = "threshold"
    recent_high_freq_threshold: Optional[int] = 9
    recent_high_freq_top_k: int = 10
    min_need_high_freq_num: int = 1
    # ---- 蓝球 ----
    blue_min: int = 1
    blue_max: int = 16
    blue_parity_rule: str = "不限"
    blue_size_rule: str = "不限"
    blue_miss_min: int = 0
    blue_miss_max: Optional[int] = None
    # ---- 生成 ----
    generate_count: int = 3
    max_try_times: int = 10000
    seed: Optional[int] = None
    dedupe: bool = True
    # ---- 注间分散度（默认关闭，保持旧行为）----
    ticket_overlap_max: Optional[int] = None   # 任意两注红球最多重合个数；None=不限制
    unique_blue: bool = False                  # True=各注蓝球互不相同
    # ---- 历史完整组合排除（默认关闭；只排 6+1，不排红同蓝不同）----
    exclude_history_full: bool = False
    # ---- 复式（默认不生成；红>6 或 蓝>1 才算复式）----
    compound_red: int = 0          # 0=不复式；6–20，=6 且 blue=1 视为单式
    compound_blue: int = 0         # 0=不复式；1–16
    compound_count: int = 1        # 复式张数
    compound_mode: str = "best"    # best | strict
    sampler: str = "quota"
    candidate_pool_size: int = 2000
    score_temperature: float = 1.0

    def resolve(self) -> "Config":
        cap = self.window_period if self.miss_cap is None else int(self.miss_cap)
        msm = self.max_single_miss
        if msm is not None and msm >= cap:      # 大于等于封顶值 => 结构上不可能拒绝
            msm = None
        bmm = self.blue_miss_max
        if bmm is not None and bmm >= cap:
            bmm = None
        thr = self.recent_high_freq_threshold
        if thr is None:
            thr = suggest_freq_threshold(self.recent_window)
        return replace(self, miss_cap=cap, max_single_miss=msm,
                       blue_miss_max=bmm, recent_high_freq_threshold=int(thr))

    def validate(self) -> None:
        q = self.quota
        q.validate()
        if self.generate_count < 0:
            raise ConfigError("COUNT_NEGATIVE", {"generate_count": self.generate_count},
                              "generate_count 不能为负")
        if self.max_try_times <= 0:
            raise ConfigError("BUDGET_NONPOSITIVE", {"max_try_times": self.max_try_times},
                              "max_try_times 必须为正整数")
        if self.ticket_overlap_max is not None and not (0 <= self.ticket_overlap_max <= 6):
            raise ConfigError("OVERLAP_RANGE", {"ticket_overlap_max": self.ticket_overlap_max},
                              "ticket_overlap_max 必须在 0~6 之间（None=不限制）")
        if self.compound_red or self.compound_blue:
            if not (6 <= self.compound_red <= 20):
                raise ConfigError("COMPOUND_RED", {"compound_red": self.compound_red},
                                  "compound_red 必须在 6~20（0=不复式）")
            if not (1 <= self.compound_blue <= 16):
                raise ConfigError("COMPOUND_BLUE", {"compound_blue": self.compound_blue},
                                  "compound_blue 必须在 1~16（0=不复式）")
            if self.compound_red == 6 and self.compound_blue == 1:
                raise ConfigError("COMPOUND_IS_SINGLE", {},
                                  "6+1 属于单式，不是复式；请调整 compound_red/blue")
            if self.compound_count < 1:
                raise ConfigError("COMPOUND_COUNT", {"compound_count": self.compound_count},
                                  "compound_count 必须 ≥1")
            if self.compound_mode not in ("best", "strict"):
                raise ConfigError("COMPOUND_MODE", {"compound_mode": self.compound_mode},
                                  "compound_mode 只支持 best / strict")
        for name, lo, hi in (("odd", self.min_odd, self.max_odd),
                             ("even", self.min_even, self.max_even)):
            if lo > hi:
                raise ConfigError("BOUND_INVERTED", {"field": name, "min": lo, "max": hi},
                                  f"{name} 的下限大于上限")
        if self.min_sum > self.max_sum:
            raise ConfigError("BOUND_INVERTED", {"field": "sum", "min": self.min_sum,
                                                 "max": self.max_sum}, "和值下限大于上限")
        lo_hwc = self.min_hot + self.min_warm + self.min_cold
        hi_hwc = self.max_hot + self.max_warm + self.max_cold
        if lo_hwc > 6:
            raise ConfigError("HWC_MIN_SUM", {"min_sum": lo_hwc},
                              f"热/温/冷下限之和 {lo_hwc} > 6，无法凑出一注 6 红")
        if hi_hwc < 6:
            raise ConfigError("HWC_MAX_SUM", {"max_sum": hi_hwc},
                              f"热/温/冷上限之和 {hi_hwc} < 6，无法凑出一注 6 红")
        if self.enable_ac_filter and self.ac_min > self.ac_max:
            raise ConfigError("BOUND_INVERTED", {"field": "ac", "min": self.ac_min,
                                                 "max": self.ac_max}, "AC 下限大于上限")
        if not (self.blue_min <= self.blue_max):
            raise ConfigError("BOUND_INVERTED", {"field": "blue", "min": self.blue_min,
                                                 "max": self.blue_max}, "蓝球下限大于上限")
        for pool, qv, lo, hi in (("hot", q.hot, self.min_hot, self.max_hot),
                                 ("warm", q.warm, self.min_warm, self.max_warm),
                                 ("cold", q.cold, self.min_cold, self.max_cold)):
            if not (lo <= qv <= hi):
                raise ConfigError("QUOTA_MISMATCH",
                                  {"pool": pool, "quota": qv, "min": lo, "max": hi},
                                  f"{pool} 配额 {qv} 不在校验区间 [{lo},{hi}] 内")
