# -*- coding: utf-8 -*-
"""
双色球号码生成器（重构版，阶段一：正确性修正 P0–P2）

结构（单文件内分层，依赖方向单向）：
    参数区(全局)  ->  Config/Quota  ->  data/features/metrics
                  ->  constraints(谓词 + 拒绝计数)
                  ->  sampler(配额采样 / 全局采样 / 枚举采样)
                  ->  generator(新入口 generate)
                  ->  legacy(旧入口 generate_tickets，签名与报表行文保持不变)
                  ->  report/audit

兼容原则：
1) `generate_tickets(red_miss, blue_miss, last_red, high_freq_set)` 的签名、返回结构、
   随机数调用顺序全部与重构前一致；同一 seed 下逐注可复现，旧基线与之一致。
2) 参数区写法、中文报表行文保持不变，新信息只以“追加行”的形式输出。
3) 所有“写错参数”的情况改为显式抛出 ConfigError / PoolShortage，不再静默降级。
"""
import csv
import itertools
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import (Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

# ====================== 一、历史开奖数据区（外置到 draws.csv） ======================
# 数据文件：draws.csv（与本文件同目录，可用环境变量 SSQ_DRAWS 覆盖路径）
# 列：period,red1,red2,red3,red4,red5,red6,blue；首行表头；旧期在前，最新一期追加到末尾
DRAWS_FILE = os.environ.get("SSQ_DRAWS") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "draws.csv")


class DataError(ValueError):
    """历史数据缺失或格式错误：显式报错，不做静默修正。"""

    def __init__(self, code: str, message: str, line: Optional[int] = None):
        self.code = code
        self.line = line
        loc = f"第{line}行 " if line is not None else ""
        super().__init__(f"[{code}] {loc}{message}")


def load_draws_csv(path: str) -> List[Tuple[Tuple[int, ...], int]]:
    """读取并校验 draws.csv，返回 [((红1..红6), 蓝), ...]（保持文件顺序）。

    校验项：表头、8 列、整数、期号非重复、6 个红球不重复且 1..33、蓝球 1..16。
    缺文件 / 格式错一律抛 DataError（带行号），不做静默修正。
    """
    if not os.path.exists(path):
        raise DataError("DRAWS_MISSING",
                        f"找不到历史数据文件：{path}（可用环境变量 SSQ_DRAWS 指定路径）")
    rows: List[Tuple[Tuple[int, ...], int]] = []
    seen_period = {}
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                raise DataError("DRAWS_EMPTY", f"数据文件为空：{path}")
            head = [h.strip().lower() for h in header]
            if len(head) != 8 or head[0] != "period":
                raise DataError("DRAWS_HEADER",
                                f"表头应为 period,red1,red2,red3,red4,red5,red6,blue，实际 {header}", 1)
            for lineno, cells in enumerate(reader, 2):
                if not any(c.strip() for c in cells):
                    continue
                if len(cells) != 8:
                    raise DataError("DRAWS_COLUMNS", f"应为 8 列，实际 {len(cells)} 列：{cells}", lineno)
                try:
                    vals = [int(c) for c in cells]
                except ValueError:
                    raise DataError("DRAWS_INT", f"存在非整数字段：{cells}", lineno)
                period, reds, blue = vals[0], vals[1:7], vals[7]
                if period <= 0:
                    raise DataError("DRAWS_PERIOD", f"期号必须为正整数：{period}", lineno)
                if period in seen_period:
                    raise DataError("DRAWS_PERIOD_DUP",
                                    f"期号 {period} 重复（首次出现在第{seen_period[period]}行）", lineno)
                if len(set(reds)) != 6:
                    raise DataError("DRAWS_RED_DUP", f"红球有重复：{reds}", lineno)
                if any(not (1 <= x <= 33) for x in reds):
                    raise DataError("DRAWS_RED_RANGE", f"红球必须在 1..33：{reds}", lineno)
                if not (1 <= blue <= 16):
                    raise DataError("DRAWS_BLUE_RANGE", f"蓝球必须在 1..16：{blue}", lineno)
                seen_period[period] = lineno
                rows.append((tuple(sorted(reds)), blue))
    except DataError:
        raise
    except OSError as e:
        raise DataError("DRAWS_IO", f"读取失败：{e}")
    if not rows:
        raise DataError("DRAWS_EMPTY", f"数据文件没有任何有效期：{path}")
    return rows


try:
    history_draws = load_draws_csv(DRAWS_FILE)
except DataError as _exc:
    print(f"\n❌ 历史数据错误：{_exc}")
    print(f"   请检查数据文件：{DRAWS_FILE}（格式见 README）")
    raise SystemExit(2)

window_period: int = 43         # 遗漏统计窗口：算每个号码遗漏时只看最近 window_period 期
miss_cap: int = window_period    # 遗漏封顶：超过该值不再上涨，防止冷号遗漏无限变大
show_recent_cnt: int = 43        # 报表/冷热池/高频号统计窗口：取最近 show_recent_cnt 期
# =============================================================================


# ====================== 二、可调参数区（全部带说明） ======================
# -------- 红球奇偶 --------
min_odd: int = 2        # 6个红球里最少几个奇数
max_odd: int = 4        # 最多几个奇数
min_even: int = 2       # 最少几个偶数
max_even: int = 4       # 最多几个偶数

# -------- 红球三区 --------
zone1_range = (1, 11)   # 一区范围
zone2_range = (12, 22)  # 二区范围
zone3_range = (23, 33)  # 三区范围
min_zone_cnt: int = 0   # 每个区最少出号数；0=允许某区一个都不出
max_zone_cnt: int = 4   # 每个区最多出号数

# -------- 上期重号 --------
min_repeat: int = 0     # 与上期红球重复的最少个数
max_repeat: int = 2     # 与上期红球重复的最多个数

# -------- 连号 --------
allow_consecutive: bool = True  # 是否允许连号；False=完全禁止任何连号
max_consec_group: int = 2       # 最多几组连号；05-06算1组
max_consec_len: int = 2         # 最长连号长度；2=只允许两连，禁止三连/四连

# -------- 和值 --------
min_sum: int = 60       # 6个红球和值下限
max_sum: int = 130      # 和值上限

# -------- AC值（号码离散度，带开关） --------
enable_ac_filter: bool = True  # True=开启AC过滤；False=不算AC、不校验
ac_min: int = 6                 # AC允许下限；6~9是历史上最常见区间
ac_max: int = 9                 # AC允许上限；调低下限=允许扎堆号
                                # 注：上限同样生效，ac_max=9 会把 AC=10（最离散，85,308注=7.70%）一起排除；
                                #     若只想去掉“扎堆号”，应把 ac_max 设为 10；启动自检会报 INTENT_CONFLICT。

# -------- 红球冷热遗漏（校验层：生成完一注必须满足，否则丢弃） --------
# 本次按用户观察固定为【3热 2温 1冷】：min==max 即锁死精确个数，属于必须通过的硬校验
hot_threshold: int = 3          # 遗漏<=3 算热号（上期刚出的遗漏为0）
warm_threshold: int = 8         # 3<遗漏<=8 算温号；>8 算冷号
min_hot: int = 3                # 一注红球最少热号个数（=3 锁死）
max_hot: int = 3                # 一注红球最多热号个数（=3 锁死）
min_warm: int = 2               # 一注红球最少温号个数（=2 锁死）
max_warm: int = 2               # 一注红球最多温号个数（=2 锁死）
min_cold: int = 1               # 一注红球最少冷号个数（=1 锁死）
max_cold: int = 1               # 一注红球最多冷号个数（=1 锁死）
min_single_miss: int = 0        # 单个号码允许的最小遗漏
max_single_miss: int = miss_cap # 单个号码允许的最大遗漏
                                # 注：遗漏值本身已按 miss_cap 封顶，因此“<=miss_cap”恒真、永不产生过滤；
                                #     该恒真条件由启动自检报 DEAD_FILTER。想让它真正生效就填具体值（如 12）。

# -------- 近N期高频红球（两套选法 + 开关） --------
enable_recent_high_freq: bool = True   # True=硬校验；False=只打印集合，不参与过滤
high_freq_mode = "threshold"            # "threshold"=按次数阈值；"topK"=按次数排名取前K个
recent_high_freq_threshold = 7          # 阈值模式：31期每号均值5.64次，取7才有区分度(约8-11个号)
                                        # 注：程序按窗口算出的“推荐阈值”见 suggest_freq_threshold()，
                                        #     43期推荐=9；当前 7 低于均值7.82，区分度很弱，
                                        #     启动自检报 STALE_THRESHOLD。两者统一走同一函数，不再各写各的。
recent_high_freq_top_k = 10             # topK模式：取次数最多的前K个（建议8~12，集合大小稳定）
min_need_high_freq_num = 1              # 每注红球至少包含几个高频号；设2以上会明显变严

# -------- 冷热池定向采样（采样层：尽量按配额取号，失败自动降级） --------
enable_hotpool_sample: bool = True     # True=从热/温/冷三个池子按配额抽号；False=全局随机
sample_take_hot = 3                     # 从热池抽几个（与校验层 3热 对齐）
sample_take_warm = 2                    # 从温池抽几个（与校验层 2温 对齐）
sample_take_cold = 1                    # 从冷池抽几个（与校验层 1冷 对齐）
# 注意：三者之和必须=6；若某池号码不足配额，本次定向采样放弃，自动降级全局随机
#       配额写错（和≠6、或落在 min_/max_ 区间之外）现在会直接抛 ConfigError，不再静默降级。

# -------- 蓝球（1~16） --------
blue_min: int = 1
blue_max: int = 16
blue_parity_rule = "不限"       # "不限"/"奇"/"偶"
blue_size_rule = "不限"         # "不限"/"小"(1-8)/"大"(9-16)
blue_miss_min: int = 0          # 蓝球允许最小遗漏
blue_miss_max: int = window_period  # 蓝球允许最大遗漏
                                # 注：蓝球遗漏同样按 miss_cap 封顶，“<=window_period”恒真、永不产生过滤；
                                #     启动自检报 DEAD_FILTER。想真正生效就填具体值（如 25）。

# -------- 生成控制 --------
generate_count: int = 3         # 生成多少注
max_try_times: int = 10000     # 最大尝试次数，防死循环（是“尝试预算”，与成功注数分开计量）
enable_dedupe: bool = False    # True=对红球组合去重（同一注不重复出现）；False=保留重复（旧行为）

# -------- 大众度模块（第二阶段：只降低分奖风险，不提高中奖率） --------
# 评估“这一注被别人选中的倾向”：生日号、小号集中、连号、同尾、等差、对称、和值中区、蓝球小号。
# 只在【合法候选池】内做软排序/加权，不做任何硬过滤，不会改变可生成空间。
enable_mass_module: bool = True    # True=按大众度加权抽号（偏向冷门组合）；False=纯随机（与第一阶段一致）
mass_candidate_pool: int = 2000    # 候选池大小：先攒这么多合法注，再按大众度加权无放回抽
mass_weight: float = 2.0           # 大众度惩罚强度：越大越偏向冷门组合；=0 等价于均匀随机
mass_baseline_samples: int = 5000  # 报表中“均匀随机合法注”对照的抽样次数
mass_seed = None                   # 大众度路径随机种子：None=每次不同；填整数=可复现（验收用）
# =============================================================================


# ====================== 零、异常与通用数据结构 ======================
class ConfigError(ValueError):
    """参数配置错误：必须显式抛出，禁止静默降级。"""

    def __init__(self, code: str, detail: Optional[dict] = None, message: str = ""):
        self.code = code
        self.detail = dict(detail or {})
        self.message = message or code
        super().__init__(f"[{code}] {self.message}")


class PoolShortage(Exception):
    """运行期池容量不足（数据状态，不是配置错误）。"""

    def __init__(self, pool: str, need: int, have: int):
        self.pool, self.need, self.have = pool, need, have
        super().__init__(f"{pool} 池需要 {need} 个，实际只有 {have} 个")


class NoValidBlue(Exception):
    """蓝球过滤条件过严：1~16 没有一个满足。"""


class Exhausted(Exception):
    """候选空间已耗尽。"""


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
    miss_cap: Optional[int] = None          # None -> window_period
    recent_window: int = 43
    # ---- 奇偶 ----
    min_odd: int = 2
    max_odd: int = 4
    min_even: int = 2
    max_even: int = 4
    # ---- 三区 ----
    zone_ranges: Tuple[Tuple[int, int], ...] = ((1, 11), (12, 22), (23, 33))
    min_zone_cnt: int = 0
    max_zone_cnt: int = 4
    # ---- 重号 / 连号 / 和值 ----
    min_repeat: int = 0
    max_repeat: int = 2
    allow_consecutive: bool = True
    max_consec_group: int = 2
    max_consec_len: int = 2
    min_sum: int = 60
    max_sum: int = 130
    # ---- AC ----
    enable_ac_filter: bool = True
    ac_min: int = 6
    ac_max: int = 9
    # ---- 冷热 ----
    hot_threshold: int = 3
    warm_threshold: int = 8
    quota: Quota = field(default_factory=Quota)
    min_hot: int = 3
    max_hot: int = 3
    min_warm: int = 2
    max_warm: int = 2
    min_cold: int = 1
    max_cold: int = 1
    min_single_miss: int = 0
    max_single_miss: Optional[int] = None   # None -> 不设上限（等价旧 <=miss_cap 的恒真语义）
    # ---- 高频 ----
    enable_recent_high_freq: bool = True
    high_freq_mode: str = "threshold"
    recent_high_freq_threshold: Optional[int] = None   # None -> suggest_freq_threshold(recent_window)
    recent_high_freq_top_k: int = 10
    min_need_high_freq_num: int = 1
    # ---- 蓝球 ----
    blue_min: int = 1
    blue_max: int = 16
    blue_parity_rule: str = "不限"
    blue_size_rule: str = "不限"
    blue_miss_min: int = 0
    blue_miss_max: Optional[int] = None     # None -> 不设上限（等价旧恒真语义）
    # ---- 生成 ----
    generate_count: int = 3
    max_try_times: int = 10000
    seed: Optional[int] = None
    dedupe: bool = False
    sampler: str = "quota"
    candidate_pool_size: int = 2000
    score_temperature: float = 1.0

    # ---------- 派生字段落定 ----------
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

    # ---------- 严格校验 ----------
    def validate(self) -> None:
        q = self.quota
        q.validate()
        if self.generate_count < 0:
            raise ConfigError("COUNT_NEGATIVE", {"generate_count": self.generate_count},
                              "generate_count 不能为负")
        if self.max_try_times <= 0:
            raise ConfigError("BUDGET_NONPOSITIVE", {"max_try_times": self.max_try_times},
                              "max_try_times 必须为正整数")
        for name, lo, hi in (("odd", self.min_odd, self.max_odd),
                             ("even", self.min_even, self.max_even)):
            if lo > hi:
                raise ConfigError("BOUND_INVERTED", {"field": name, "min": lo, "max": hi},
                                  f"{name} 的下限大于上限")
        if self.min_sum > self.max_sum:
            raise ConfigError("BOUND_INVERTED", {"field": "sum", "min": self.min_sum,
                                                 "max": self.max_sum}, "和值下限大于上限")
        if self.enable_ac_filter and self.ac_min > self.ac_max:
            raise ConfigError("BOUND_INVERTED", {"field": "ac", "min": self.ac_min,
                                                 "max": self.ac_max}, "AC 下限大于上限")
        if not (self.blue_min <= self.blue_max):
            raise ConfigError("BOUND_INVERTED", {"field": "blue", "min": self.blue_min,
                                                 "max": self.blue_max}, "蓝球下限大于上限")
        # 配额必须落在校验区间内，否则“采样锁死校验”会让放宽校验失效
        for pool, qv, lo, hi in (("hot", q.hot, self.min_hot, self.max_hot),
                                 ("warm", q.warm, self.min_warm, self.max_warm),
                                 ("cold", q.cold, self.min_cold, self.max_cold)):
            if not (lo <= qv <= hi):
                raise ConfigError("QUOTA_MISMATCH",
                                  {"pool": pool, "quota": qv, "min": lo, "max": hi},
                                  f"{pool} 配额 {qv} 不在校验区间 [{lo},{hi}] 内")

    # ---------- 从参数区读取 ----------
    @classmethod
    def from_globals(cls) -> "Config":
        return cls(
            window_period=window_period,
            miss_cap=miss_cap,
            recent_window=show_recent_cnt,
            min_odd=min_odd, max_odd=max_odd, min_even=min_even, max_even=max_even,
            zone_ranges=(zone1_range, zone2_range, zone3_range),
            min_zone_cnt=min_zone_cnt, max_zone_cnt=max_zone_cnt,
            min_repeat=min_repeat, max_repeat=max_repeat,
            allow_consecutive=allow_consecutive,
            max_consec_group=max_consec_group, max_consec_len=max_consec_len,
            min_sum=min_sum, max_sum=max_sum,
            enable_ac_filter=enable_ac_filter, ac_min=ac_min, ac_max=ac_max,
            hot_threshold=hot_threshold, warm_threshold=warm_threshold,
            quota=Quota(sample_take_hot, sample_take_warm, sample_take_cold),
            min_hot=min_hot, max_hot=max_hot,
            min_warm=min_warm, max_warm=max_warm,
            min_cold=min_cold, max_cold=max_cold,
            min_single_miss=min_single_miss, max_single_miss=max_single_miss,
            enable_recent_high_freq=enable_recent_high_freq,
            high_freq_mode=high_freq_mode,
            recent_high_freq_threshold=recent_high_freq_threshold,
            recent_high_freq_top_k=recent_high_freq_top_k,
            min_need_high_freq_num=min_need_high_freq_num,
            blue_min=blue_min, blue_max=blue_max,
            blue_parity_rule=blue_parity_rule, blue_size_rule=blue_size_rule,
            blue_miss_min=blue_miss_min, blue_miss_max=blue_miss_max,
            generate_count=generate_count, max_try_times=max_try_times,
            dedupe=bool(enable_dedupe),
        )


# ====================== 三、数据层：历史开奖校验 ======================
Draw = Tuple[Tuple[int, ...], int]


@dataclass(frozen=True)
class DrawIssue:
    index: int
    code: str
    detail: dict = field(default_factory=dict)
    level: str = "ERROR"

    def __str__(self) -> str:
        return f"[{self.level}] 第{self.index}期 {self.code} {self.detail}"


def validate_draws(draws: Sequence[Draw]) -> List[DrawIssue]:
    """检查历史数据合法性；不做任何修正，只报告。"""
    issues: List[DrawIssue] = []
    seen: Dict[Tuple[int, ...], int] = {}
    for i, item in enumerate(draws):
        try:
            reds, blue = item
            reds = tuple(reds)
        except Exception:
            issues.append(DrawIssue(i, "DRAW_FORMAT", {"value": repr(item)}))
            continue
        if len(reds) != 6:
            issues.append(DrawIssue(i, "RED_COUNT", {"red": list(reds)}))
        if len(set(reds)) != len(reds):
            issues.append(DrawIssue(i, "RED_DUP", {"red": list(reds)}))
        bad = [n for n in reds if not (1 <= int(n) <= 33)]
        if bad:
            issues.append(DrawIssue(i, "RED_RANGE", {"bad": bad}))
        if not (1 <= int(blue) <= 16):
            issues.append(DrawIssue(i, "BLUE_RANGE", {"blue": blue}))
        key = tuple(sorted(reds))
        if key in seen:
            issues.append(DrawIssue(i, "RED_COMBO_REPEAT",
                                    {"same_as": seen[key], "red": list(key)}, level="WARN"))
        else:
            seen[key] = i
    if len(draws) < window_period and draws:
        issues.append(DrawIssue(len(draws), "SHORT_WINDOW",
                                {"have": len(draws), "need": window_period}, level="WARN"))
    return issues


# ====================== 四、特征层：遗漏 / 冷热池 / 高频 ======================
def build_red_miss_map(draw_list: List, window: int, cap: int) -> Dict[int, int]:
    """自动构建红球遗漏字典（替代手写 miss_map），返回 {红球号: 遗漏期数}"""
    miss_map = {n: window for n in range(1, 34)}
    recent_draws = draw_list[-window:] if len(draw_list) > window else draw_list
    for idx, draw in enumerate(reversed(recent_draws)):  # 从最新一期往回看
        for num in draw[0]:
            if miss_map[num] == window:  # 只记录最近一次出现
                miss_map[num] = idx
    for k in miss_map:
        if miss_map[k] > cap:
            miss_map[k] = cap
    return miss_map


def build_blue_miss_map(draw_list: List, window: int, cap: int) -> Dict[int, int]:
    """自动构建蓝球遗漏字典 1~16，逻辑同红球"""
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


def build_miss_map(draws: Sequence[Draw], *, window: int, cap: int,
                   kind: str = "red") -> Dict[int, int]:
    """统一入口；输出与 build_red_miss_map / build_blue_miss_map 逐位一致。"""
    data = list(draws)
    if kind == "red":
        return build_red_miss_map(data, window, cap)
    return build_blue_miss_map(data, window, cap)


def split_hot_warm_cold_pool(miss_map: Dict[int, int]) -> Tuple[List[int], List[int], List[int]]:
    """按遗漏阈值把33个红球拆成 热池/温池/冷池 三个列表"""
    hot_pool, warm_pool, cold_pool = [], [], []
    for num, mis in miss_map.items():
        if mis <= hot_threshold:
            hot_pool.append(num)
        elif mis <= warm_threshold:
            warm_pool.append(num)
        else:
            cold_pool.append(num)
    return sorted(hot_pool), sorted(warm_pool), sorted(cold_pool)


def split_pools(miss: Mapping[int, int], *, hot_threshold: int,
                warm_threshold: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """split_hot_warm_cold_pool 的纯函数版（阈值显式传入，不读全局）。"""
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


def get_recent_high_freq_set(draw_list: List, recent_n: int, freq_thresh: int,
                             mode: str = "threshold", top_k: int = 10) -> Set[int]:
    """
    取近N期"高频红球"集合（统计的是出现次数，和遗漏是两套口径）
    mode="threshold"：出现次数 >= freq_thresh 的号入选（集合大小随分布浮动）
    mode="topK"     ：按次数降序取前 top_k 个（集合大小恒定，更稳）
    """
    take = draw_list[-recent_n:] if len(draw_list) >= recent_n else draw_list
    cnt = defaultdict(int)
    for draw in take:
        for r in draw[0]:
            cnt[r] += 1
    sort_items = sorted(cnt.items(), key=lambda x: (-x[1], x[0]))  # 次数降序，号码升序
    if mode == "topK":
        return {num for num, _ in sort_items[:top_k]}
    return {num for num, c in cnt.items() if c >= freq_thresh}


def suggest_freq_threshold(recent_n: int, margin: float = 1.5) -> int:
    """按窗口推荐阈值：期数×6/33（均值）+ margin，避免设成2这类无效值"""
    return max(2, int(round(recent_n * 6 / 33 + margin)))


def freq_mean(recent_n: int) -> float:
    """近 N 期每号平均出现次数 = N*6/33。"""
    return recent_n * 6.0 / 33.0


def recent_freq(draws: Sequence[Draw], n: int) -> Dict[int, int]:
    """近 n 期每个红球（1..33）出现次数，未出现记 0。"""
    take = list(draws)[-n:] if len(draws) >= n else list(draws)
    cnt = {v: 0 for v in range(1, 34)}
    for reds, _ in take:
        for r in reds:
            cnt[int(r)] += 1
    return cnt


def high_freq_set(freq: Mapping[int, int], *, mode: str = "threshold",
                  threshold: Optional[int] = None, top_k: int = 10) -> FrozenSet[int]:
    """纯函数版高频集合；threshold 模式只统计出现过的号（0 次不会入集合）。"""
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

    def classify(self, n: int) -> str:
        m = self.red[n]
        if m <= hot_threshold:
            return "hot"
        if m <= warm_threshold:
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
                       freq=freq, high_freq=hf, window=cfg.window_period, cap=cfg.miss_cap)


# ====================== 五、指标层 ======================
def calc_ac_value(nums: List[int]) -> int:
    """AC值 = 两两差值去重后的数量 - 5；越大越分散，越小越扎堆"""
    s = sorted(nums)
    diff_set = set()
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            diff_set.add(s[j] - s[i])
    return len(diff_set) - 5


def calc_odd_even(nums: List[int]) -> Tuple[int, int]:
    """返回 (奇数个数, 偶数个数)"""
    odd = sum(1 for x in nums if x % 2 == 1)
    return odd, 6 - odd


def count_zone(nums: List[int]) -> Tuple[int, int, int]:
    """返回三区各自出号数 (z1, z2, z3)"""
    z1 = sum(1 for x in nums if zone1_range[0] <= x <= zone1_range[1])
    z2 = sum(1 for x in nums if zone2_range[0] <= x <= zone2_range[1])
    z3 = sum(1 for x in nums if zone3_range[0] <= x <= zone3_range[1])
    return z1, z2, z3


def count_repeat(nums: List[int], last: List[int]) -> int:
    """与上期红球重复的个数"""
    return len(set(nums) & set(last))


def count_consecutive_groups(nums: List[int]) -> Tuple[int, int]:
    """返回 (连号组数, 最长连号长度)；05-06=1组，05-06-07也算1组但长度3"""
    groups = 0
    max_len = 1
    cur_len = 1
    for i in range(1, len(nums)):
        if nums[i] == nums[i - 1] + 1:
            cur_len += 1
            if cur_len == 2:
                groups += 1
            if cur_len > max_len:
                max_len = cur_len
        else:
            cur_len = 1
    return groups, max_len


def count_hot_warm_cold(nums: List[int], miss: Dict[int, int]) -> Tuple[int, int, int]:
    """统计一注红球里 热/温/冷 各几个"""
    hot = warm = cold = 0
    for n in nums:
        m = miss[n]
        if m <= hot_threshold:
            hot += 1
        elif m <= warm_threshold:
            warm += 1
        else:
            cold += 1
    return hot, warm, cold


# ====================== 六、约束层：谓词 + 拒绝计数 ======================
@dataclass(frozen=True)
class ConstraintContext:
    """单次生成/校验所需的一切外部状态（不可变）。"""
    miss: Mapping[int, int]
    last_red: Tuple[int, ...]
    cfg: Config
    high_freq: FrozenSet[int] = frozenset()
    draws_len: int = 0
    profile: Optional[MissProfile] = None
    blue_miss: Optional[Mapping[int, int]] = None


@dataclass(frozen=True)
class Check:
    ok: bool
    code: str
    detail: dict = field(default_factory=dict)


Predicate = Callable[[Tuple[int, ...], ConstraintContext], Check]

RED_CODES = ("RED_ODD_EVEN", "RED_ZONE", "RED_REPEAT", "RED_CONSEC", "RED_SUM",
             "RED_AC", "RED_SINGLE_MISS", "RED_HWC", "RED_HIGH_FREQ")
BLUE_CODES = ("BLUE_MISS", "BLUE_PARITY", "BLUE_SIZE")


def _p_odd_even(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        odd, even = calc_odd_even(list(x))
        ok = (cfg.min_odd <= odd <= cfg.max_odd) and (cfg.min_even <= even <= cfg.max_even)
        return Check(ok, "RED_ODD_EVEN",
                     {"odd": odd, "even": even,
                      "odd_range": (cfg.min_odd, cfg.max_odd),
                      "even_range": (cfg.min_even, cfg.max_even)})
    return fn


def _p_zone(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        z = count_zone(list(x))
        ok = all(cfg.min_zone_cnt <= t <= cfg.max_zone_cnt for t in z)
        return Check(ok, "RED_ZONE", {"zone": z, "range": (cfg.min_zone_cnt, cfg.max_zone_cnt)})
    return fn


def _p_repeat(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        r = count_repeat(list(x), list(ctx.last_red))
        ok = cfg.min_repeat <= r <= cfg.max_repeat
        return Check(ok, "RED_REPEAT", {"repeat": r, "range": (cfg.min_repeat, cfg.max_repeat)})
    return fn


def _p_consec(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        cg, cl = count_consecutive_groups(list(x))
        ok = True
        if not cfg.allow_consecutive and cg > 0:
            ok = False
        if cg > cfg.max_consec_group or cl > cfg.max_consec_len:
            ok = False
        return Check(ok, "RED_CONSEC",
                     {"groups": cg, "max_len": cl,
                      "allow": cfg.allow_consecutive,
                      "max_group": cfg.max_consec_group, "max_len_limit": cfg.max_consec_len})
    return fn


def _p_sum(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        s = sum(x)
        ok = cfg.min_sum <= s <= cfg.max_sum
        return Check(ok, "RED_SUM", {"sum": s, "range": (cfg.min_sum, cfg.max_sum)})
    return fn


def _p_ac(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        if not cfg.enable_ac_filter:
            return Check(True, "RED_AC", {"enabled": False})
        ac = calc_ac_value(list(x))
        ok = cfg.ac_min <= ac <= cfg.ac_max
        return Check(ok, "RED_AC", {"ac": ac, "range": (cfg.ac_min, cfg.ac_max)})
    return fn


def _p_single_miss(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        lo = cfg.min_single_miss
        hi = cfg.max_single_miss  # None = 不设上限
        bad = []
        for n in x:
            m = ctx.miss[n]
            if m < lo or (hi is not None and m > hi):
                bad.append((n, m))
        return Check(not bad, "RED_SINGLE_MISS",
                     {"violations": bad[:3], "range": (lo, hi)})
    return fn


def _p_hwc(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        h = w = c = 0
        for n in x:
            m = ctx.miss[n]
            if m <= cfg.hot_threshold:
                h += 1
            elif m <= cfg.warm_threshold:
                w += 1
            else:
                c += 1
        ok = (cfg.min_hot <= h <= cfg.max_hot
              and cfg.min_warm <= w <= cfg.max_warm
              and cfg.min_cold <= c <= cfg.max_cold)
        return Check(ok, "RED_HWC", {"hwc": (h, w, c),
                                     "range": ((cfg.min_hot, cfg.max_hot),
                                               (cfg.min_warm, cfg.max_warm),
                                               (cfg.min_cold, cfg.max_cold))})
    return fn


def _p_high_freq(cfg: Config) -> Predicate:
    def fn(x: Tuple[int, ...], ctx: ConstraintContext) -> Check:
        need = cfg.min_need_high_freq_num
        if (not cfg.enable_recent_high_freq) or need <= 0 or not ctx.high_freq:
            return Check(True, "RED_HIGH_FREQ",
                         {"enabled": cfg.enable_recent_high_freq, "need": need,
                          "hit": None})
        hit = sum(1 for v in x if v in ctx.high_freq)
        return Check(hit >= need, "RED_HIGH_FREQ",
                     {"hit": hit, "need": need, "set_size": len(ctx.high_freq)})
    return fn


def build_red_predicates(cfg: Config) -> Tuple[Predicate, ...]:
    """顺序固定：奇偶→三区→重号→连号→和值→AC→单号遗漏→冷热→高频。"""
    return (_p_odd_even(cfg), _p_zone(cfg), _p_repeat(cfg), _p_consec(cfg),
            _p_sum(cfg), _p_ac(cfg), _p_single_miss(cfg), _p_hwc(cfg),
            _p_high_freq(cfg))


def check_red(red: Sequence[int], ctx: ConstraintContext,
              preds: Sequence[Predicate]) -> Optional[Check]:
    """返回第一个失败的 Check；全通过返回 None。内部先 sorted(red)。"""
    x = tuple(sorted(int(v) for v in red))
    for p in preds:
        c = p(x, ctx)
        if not c.ok:
            return c
    return None


def explain_red(red: Sequence[int], ctx: ConstraintContext,
                preds: Sequence[Predicate]) -> List[Check]:
    """返回全部 Check（含 ok=True），供解释层与调参使用。"""
    x = tuple(sorted(int(v) for v in red))
    return [p(x, ctx) for p in preds]


class RejectCounter:
    """按 code 归因的拒绝计数器。"""

    def __init__(self, codes: Sequence[str]):
        self.codes = tuple(codes)
        self._cnt = {c: 0 for c in self.codes}
        self.passed = 0

    def record(self, code: str) -> None:
        if code in self._cnt:
            self._cnt[code] += 1
        else:
            self._cnt[code] = 1

    def record_pass(self) -> None:
        self.passed += 1

    def snapshot(self) -> Dict[str, int]:
        out = dict(self._cnt)
        out["__pass__"] = self.passed
        return out

    def pass_rate(self) -> Dict[str, float]:
        total = self.passed + sum(self._cnt.values())
        if total == 0:
            return {c: 1.0 for c in self.codes}
        return {c: 1.0 - self._cnt[c] / total for c in self.codes}


# ---------- 旧接口：红/蓝球整体校验（供兼容层与基线检查器直接调用） ----------
_GATE_CACHE: Dict[str, object] = {"sig": None, "cfg": None, "preds": None}


def _gate_signature() -> tuple:
    """影响红球谓词结果的全部全局参数；变了就重建谓词。"""
    return (min_odd, max_odd, min_even, max_even,
            min_zone_cnt, max_zone_cnt,
            min_repeat, max_repeat, allow_consecutive, max_consec_group, max_consec_len,
            min_sum, max_sum, enable_ac_filter, ac_min, ac_max,
            min_single_miss, max_single_miss, miss_cap,
            hot_threshold, warm_threshold,
            min_hot, max_hot, min_warm, max_warm, min_cold, max_cold,
            enable_recent_high_freq, min_need_high_freq_num)


def check_one_ticket_red(red: List[int], miss_map: Dict[int, int],
                         last_red: List[int], high_freq_set: Set[int]) -> bool:
    """红球全套校验：任一条件不满足即返回False（签名与语义保持旧版）。"""
    sig = _gate_signature()
    if _GATE_CACHE["sig"] != sig:
        cfg = Config.from_globals().resolve()
        _GATE_CACHE["sig"] = sig
        _GATE_CACHE["cfg"] = cfg
        _GATE_CACHE["preds"] = build_red_predicates(cfg)
    cfg = _GATE_CACHE["cfg"]
    preds = _GATE_CACHE["preds"]
    ctx = ConstraintContext(miss=miss_map, last_red=tuple(sorted(int(v) for v in last_red)),
                            cfg=cfg, high_freq=frozenset(int(v) for v in high_freq_set))
    return check_red(red, ctx, preds) is None


def check_blue(blue_val: int, blue_miss: Dict[int, int]) -> bool:
    """蓝球校验：遗漏范围 + 奇偶 + 大小"""
    hi = blue_miss_max
    if hi is None or hi >= miss_cap:
        # 与旧版一致：封顶值以上不产生过滤（恒真），启动自检会报 DEAD_FILTER
        hi = miss_cap
    if not (blue_miss_min <= blue_miss[blue_val] <= hi):
        return False
    if blue_parity_rule == "奇" and blue_val % 2 == 0:
        return False
    if blue_parity_rule == "偶" and blue_val % 2 == 1:
        return False
    if blue_size_rule == "小" and not (1 <= blue_val <= 8):
        return False
    if blue_size_rule == "大" and not (9 <= blue_val <= 16):
        return False
    return True


def build_blue_predicates(cfg: Config) -> Tuple[Callable[[int, ConstraintContext], Check], ...]:
    def p_miss(b: int, ctx: ConstraintContext) -> Check:
        m = (ctx.blue_miss or {}).get(b, 0)
        hi = cfg.blue_miss_max
        ok = m >= cfg.blue_miss_min and (hi is None or m <= hi)
        return Check(ok, "BLUE_MISS", {"blue": b, "miss": m,
                                       "range": (cfg.blue_miss_min, hi)})

    def p_parity(b: int, ctx: ConstraintContext) -> Check:
        ok = not ((cfg.blue_parity_rule == "奇" and b % 2 == 0)
                  or (cfg.blue_parity_rule == "偶" and b % 2 == 1))
        return Check(ok, "BLUE_PARITY", {"blue": b, "rule": cfg.blue_parity_rule})

    def p_size(b: int, ctx: ConstraintContext) -> Check:
        ok = not ((cfg.blue_size_rule == "小" and not (1 <= b <= 8))
                  or (cfg.blue_size_rule == "大" and not (9 <= b <= 16)))
        return Check(ok, "BLUE_SIZE", {"blue": b, "rule": cfg.blue_size_rule})

    return (p_miss, p_parity, p_size)


# ====================== 七、采样层 ======================
def _resolve_quota_sample(rng=None) -> Tuple[int, int, int]:
    """把参数区配额解析为本次实际要抽的 (热,温,冷)。

    - 默认区间锁死（min==max）时，直接返回配额，且不消耗任何随机数（保证旧序列逐注可复现）。
    - 用户放宽校验区间时启用“配额抖动”：在可行区间内均匀抽一个组合，
      这是让“放宽校验”真正生效的唯一方式。
    """
    rand = rng if rng is not None else random
    base = (int(sample_take_hot), int(sample_take_warm), int(sample_take_cold))
    if sum(base) != 6:
        raise ConfigError("QUOTA_SUM",
                          {"hot": base[0], "warm": base[1], "cold": base[2],
                           "total": sum(base)},
                          f"sample_take_* 之和必须=6，当前 {base[0]}+{base[1]}+{base[2]}={sum(base)}")
    for pool, qv, lo, hi in (("hot", base[0], min_hot, max_hot),
                             ("warm", base[1], min_warm, max_warm),
                             ("cold", base[2], min_cold, max_cold)):
        if not (lo <= qv <= hi):
            raise ConfigError("QUOTA_MISMATCH",
                              {"pool": pool, "quota": qv, "min": lo, "max": hi},
                              f"采样配额 {pool}={qv} 不在校验区间 [{lo},{hi}] 内")
    locked = (min_hot == max_hot == base[0]
              and min_warm == max_warm == base[1]
              and min_cold == max_cold == base[2])
    if locked:
        return base
    # 配额抖动：在可行域内均匀抽，q_hot + q_warm + q_cold = 6
    for _ in range(200):
        lo_h, hi_h = max(min_hot, 0), min(max_hot, 6 - min_warm - min_cold)
        if lo_h > hi_h:
            break
        qh = rand.randint(lo_h, hi_h)
        lo_w, hi_w = max(min_warm, 0), min(max_warm, 6 - qh - min_cold)
        if lo_w > hi_w:
            continue
        qw = rand.randint(lo_w, hi_w)
        qc = 6 - qh - qw
        if min_cold <= qc <= max_cold:
            return qh, qw, qc
    raise ConfigError("QUOTA_INFEASIBLE",
                      {"hot": (min_hot, max_hot), "warm": (min_warm, max_warm),
                       "cold": (min_cold, max_cold)},
                      "冷热校验区间无法凑出总数=6 的配额，请调整 min_/max_ 区间")


def try_sample_from_pool(hot_pool: List[int], warm_pool: List[int],
                         cold_pool: List[int]) -> Optional[List[int]]:
    """
    冷热池定向采样：按配额从三个池子分别取号。
    - 配额写错（和≠6 / 不在校验区间）→ 抛 ConfigError（不再静默降级）。
    - 某池数量不足 → 抛 PoolShortage（由上层按降级策略处理并提示）。
    """
    qh, qw, qc = _resolve_quota_sample()
    if len(hot_pool) < qh:
        raise PoolShortage("hot", qh, len(hot_pool))
    if len(warm_pool) < qw:
        raise PoolShortage("warm", qw, len(warm_pool))
    if len(cold_pool) < qc:
        raise PoolShortage("cold", qc, len(cold_pool))
    return (random.sample(hot_pool, qh)
            + random.sample(warm_pool, qw)
            + random.sample(cold_pool, qc))


class QuotaSampler:
    """互斥池按配额采样；容量不足抛 PoolShortage。"""

    def __init__(self, pools: Sequence[Sequence[int]], quota: Quota,
                 rng: random.Random):
        quota.validate()
        self.pools = tuple(tuple(p) for p in pools)
        self.quota = quota
        self.rng = rng

    def draw(self) -> Tuple[int, ...]:
        need = (self.quota.hot, self.quota.warm, self.quota.cold)
        names = ("hot", "warm", "cold")
        for name, q, pool in zip(names, need, self.pools):
            if len(pool) < q:
                raise PoolShortage(name, q, len(pool))
        out: List[int] = []
        for q, pool in zip(need, self.pools):
            out.extend(self.rng.sample(list(pool), q))
        return tuple(sorted(out))

    def describe(self) -> dict:
        return {"sampler": "quota", "quota": (self.quota.hot, self.quota.warm, self.quota.cold),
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
    """mode='quota'：只遍历 热×配额 × 温×配额 × 冷×配额；mode='valid'：遍历 C(33,6) 全过滤。"""
    cfg = cfg.resolve()
    if mode == "valid":
        ps = preds if preds is not None else build_red_predicates(cfg)
        out: List[Tuple[int, ...]] = []
        for comb in itertools.combinations(range(1, 34), 6):
            if check_red(comb, ctx, ps) is None:
                out.append(comb)
        return out
    hot = ctx.profile.hot if ctx.profile else split_pools(
        ctx.miss, hot_threshold=cfg.hot_threshold, warm_threshold=cfg.warm_threshold)[0]
    warm = ctx.profile.warm if ctx.profile else split_pools(
        ctx.miss, hot_threshold=cfg.hot_threshold, warm_threshold=cfg.warm_threshold)[1]
    cold = ctx.profile.cold if ctx.profile else split_pools(
        ctx.miss, hot_threshold=cfg.hot_threshold, warm_threshold=cfg.warm_threshold)[2]
    q = cfg.quota
    out = []
    for ch in itertools.combinations(hot, q.hot):
        for cw in itertools.combinations(warm, q.warm):
            for cc in itertools.combinations(cold, q.cold):
                out.append(tuple(sorted(ch + cw + cc)))
    out.sort()
    return out


# ====================== 八、生成层（新入口） ======================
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


def build_context(draws: Sequence[Draw], cfg: Config) -> ConstraintContext:
    cfg = cfg.resolve()
    prof = build_profile(draws, cfg)
    last = tuple(sorted(int(v) for v in draws[-1][0])) if draws else ()
    return ConstraintContext(miss=prof.red, last_red=last, cfg=cfg,
                             high_freq=prof.high_freq, draws_len=len(draws),
                             profile=prof, blue_miss=prof.blue)


def _valid_blues(cfg: Config) -> List[int]:
    preds = build_blue_predicates(cfg)
    dummy = ConstraintContext(miss={}, last_red=(), cfg=cfg)
    out = []
    for b in range(cfg.blue_min, cfg.blue_max + 1):
        if all(p(b, dummy).ok for p in preds):
            out.append(b)
    return out


def _generate_scored(cfg: Config, ctx: ConstraintContext, k: int, rng: random.Random,
                     res: GenerationResult, counter: RejectCounter,
                     preds: Sequence[Predicate], sampler, scorer, blues: Sequence[int]):
    """打分路径：先攒合法候选池，再按 scorer 分数做 softmax 无放回抽样。"""
    pool_size = max(k, int(cfg.candidate_pool_size))
    cands: List[Tuple[int, ...]] = []
    seen: Set[Tuple[int, ...]] = set()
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
        # 分数越高越应该被选中：exp(+z/T) 等价于 _weighted_sample 取 lam=-1/T
        lam = -1.0 / max(1e-9, float(cfg.score_temperature))
        for _z, red in _weighted_sample(norm, min(k, len(norm)), rng, lam):
            res.tickets.append(red)
            res.blues.append(rng.choice(list(blues)))

    res.rejects = counter.snapshot()
    if len(res.tickets) < k and res.attempts >= cfg.max_try_times and not res.exhausted:
        res.exhausted = True
        res.warnings.append(f"尝试预算(max_try_times={cfg.max_try_times})已耗尽，"
                            f"产出 {len(res.tickets)}/{k}；这是预算不足，不是组合空间不足")
    return res


def generate(cfg: Config, ctx: ConstraintContext, *, k: Optional[int] = None,
             sampler=None, scorer=None) -> GenerationResult:
    """新生成入口：配额采样 + 谓词校验（+ 可选打分软排序，见第二阶段）。"""
    cfg = cfg.resolve()
    cfg.validate()
    k = cfg.generate_count if k is None else k
    rng = random.Random(cfg.seed)
    res = GenerationResult(tickets=[], seed=cfg.seed)
    counter = RejectCounter(RED_CODES)
    preds = build_red_predicates(cfg)
    blues = _valid_blues(cfg)
    if not blues:
        raise NoValidBlue("蓝球过滤条件过严：1~16 没有一个蓝球符合，请放宽 blue_* 参数")

    if sampler is None:
        pools = (ctx.profile.hot, ctx.profile.warm, ctx.profile.cold)
        try:
            sampler = QuotaSampler(pools, cfg.quota, rng)
        except PoolShortage as e:
            res.fallbacks += 1
            res.warnings.append(f"冷热池容量不足（{e}），已降级为全局随机采样")
            sampler = GlobalSampler(range(1, 34), 6, rng)

    if scorer is not None:                       # 打分路径：先攒候选再软排序
        return _generate_scored(cfg, ctx, k, rng, res, counter, preds, sampler, scorer, blues)

    seen: Set[Tuple[int, ...]] = set()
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
            seen.add(red)                        # 去重只影响收号，不回滚 attempts 预算
        res.tickets.append(red)
        res.blues.append(rng.choice(blues))

    res.rejects = counter.snapshot()
    if res.attempts >= cfg.max_try_times and len(res.tickets) < k:
        res.exhausted = True
        res.warnings.append(
            f"尝试预算(max_try_times={cfg.max_try_times})已耗尽，产出 {len(res.tickets)}/{k}；"
            f"这是预算不足，不是组合空间不足")
    return res


# ====================== 九、兼容层：旧入口（保持签名与行文） ======================
def generate_tickets(red_miss: Dict[int, int], blue_miss: Dict[int, int],
                     last_red: List[int], high_freq_set: Set[int]):
    """主生成循环：采样 -> 红球校验 -> 蓝球校验 -> 收号

    兼容约定：
    - 签名、返回 [(sorted_red_list, blue), ...]、随机数调用顺序与重构前一致。
    - generate_count / max_try_times / check_one_ticket_red 均在“调用时”按全局名解析，
      便于外部检查器注入计数包装。
    - 去重由 enable_dedupe 控制，默认关闭以保持旧口径。
    """
    res = []
    try_cnt = 0
    fallback_cnt = 0  # 定向采样降级次数
    dup_cnt = 0       # 因去重丢弃的次数
    seen = set()

    hot_pool, warm_pool, cold_pool = split_hot_warm_cold_pool(red_miss)
    valid_blues = [b for b in range(blue_min, blue_max + 1) if check_blue(b, blue_miss)]

    if not valid_blues:
        print("\n⚠️ 蓝球过滤条件过严：1~16 没有一个蓝球符合，请放宽 blue_* 参数！")
        return res

    while len(res) < generate_count and try_cnt < max_try_times:
        red = None
        if enable_hotpool_sample:
            try:
                red = try_sample_from_pool(hot_pool, warm_pool, cold_pool)
            except ConfigError:
                raise                      # 参数写错：显式报错，不再静默降级
            except PoolShortage:
                red = None
            if red is None:                # 池子不够 -> 软降级，退回全局随机
                red = random.sample(range(1, 34), 6)
                fallback_cnt += 1
        else:
            red = random.sample(range(1, 34), 6)

        if check_one_ticket_red(red, red_miss, last_red, high_freq_set):
            key = tuple(sorted(red))
            if enable_dedupe:
                if key in seen:
                    dup_cnt += 1
                    try_cnt += 1
                    continue
                seen.add(key)
            res.append((sorted(red), random.choice(valid_blues)))
        try_cnt += 1

    if fallback_cnt:
        print(f"\n💡提示：冷热池定向采样条件不足，有 {fallback_cnt} 次已自动降级为【全局随机采样】")
    if dup_cnt:
        print(f"\n💡提示：已按 enable_dedupe 去掉 {dup_cnt} 注红球重复的号码")
    if try_cnt >= max_try_times and len(res) < generate_count:
        print(f"\n⚠️ 警告：尝试{max_try_times}次仅找到 {len(res)} 组，条件过严！"
              f"建议先关 enable_ac_filter / enable_recent_high_freq / enable_hotpool_sample，再放宽冷热区间。")
        print(f"   ↳ 归因核对：本次是【尝试预算 max_try_times={max_try_times} 耗尽】"
              f"（尝试{try_cnt}次，通过率约 {len(res) / try_cnt:.2%}），"
              f"不是组合空间不足；若要更多注数请调大 max_try_times。")
    return res


# ====================== 十、报表层 ======================
def stat_recent_report(draw_list: List, recent_n: int) -> Optional[dict]:
    """生成近N期报表（只做展示，不参与过滤）"""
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
        z1, z2, z3 = count_zone(list(reds))
        zone_cnt_dict[(z1, z2, z3)] += 1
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


# ====================== 十一、启动自检 audit ======================
@dataclass(frozen=True)
class ConfigIssue:
    level: str
    code: str
    message: str
    detail: dict = field(default_factory=dict)


def _quota_space_total(pools: Tuple[Sequence[int], ...], q: Quota) -> int:
    return (math.comb(len(pools[0]), q.hot) * math.comb(len(pools[1]), q.warm)
            * math.comb(len(pools[2]), q.cold))


def _high_freq_pass_rate(pools, q: Quota, hf: FrozenSet[int]) -> float:
    """在定向采样空间内，精确计算“至少命中1个高频号”的通过率（组合计数，O(1)）。"""
    non = [len([n for n in p if n not in hf]) for p in pools]
    total = _quota_space_total(pools, q)
    if total == 0:
        return 1.0
    fail = 1
    for have, need in zip(non, (q.hot, q.warm, q.cold)):
        if have < need:
            fail *= 0
            break
        fail *= math.comb(have, need)
    return 1.0 - fail / total


def audit(cfg: Config, ctx: ConstraintContext) -> List[ConfigIssue]:
    """启动自检：只提示，不抛异常、不改变行为。"""
    cfg = cfg.resolve()
    issues: List[ConfigIssue] = []

    # 1) 恒真条件：单号遗漏上限 -> 不设上限
    if cfg.max_single_miss is None:
        issues.append(ConfigIssue("WARN", "DEAD_FILTER",
                                  "RED_SINGLE_MISS 恒真：遗漏已按 miss_cap 封顶，"
                                  "max_single_miss>=封顶值等价于“不限制”，永不拒绝",
                                  {"max_single_miss": max_single_miss, "miss_cap": cfg.miss_cap}))
    # 2) 恒真条件：蓝球遗漏上限
    if cfg.blue_miss_max is None:
        issues.append(ConfigIssue("WARN", "DEAD_FILTER",
                                  "BLUE_MISS 恒真：蓝球遗漏同样封顶，"
                                  "blue_miss_max>=封顶值等价于“不限制”，永不拒绝",
                                  {"blue_miss_max": blue_miss_max, "miss_cap": cfg.miss_cap}))

    # 3) 近死约束：高频
    if cfg.enable_recent_high_freq and ctx.profile is not None:
        pools = (ctx.profile.hot, ctx.profile.warm, ctx.profile.cold)
        rate = _high_freq_pass_rate(pools, cfg.quota, ctx.high_freq)
        if rate >= 0.999:
            issues.append(ConfigIssue("WARN", "NEAR_DEAD",
                                      f"RED_HIGH_FREQ 通过率 {rate:.5%}（≥99.9%），"
                                      f"min_need_high_freq_num={cfg.min_need_high_freq_num} 几乎不产生过滤",
                                      {"pass_rate": rate, "min_need": cfg.min_need_high_freq_num}))

    # 4) 采样锁死校验
    locked = (cfg.min_hot == cfg.max_hot == cfg.quota.hot
              and cfg.min_warm == cfg.max_warm == cfg.quota.warm
              and cfg.min_cold == cfg.max_cold == cfg.quota.cold)
    if locked:
        issues.append(ConfigIssue("INFO", "SAMPLER_LOCKED",
                                  "冷热区间与采样配额双重锁死（min==max==配额），"
                                  "单独放宽 min_/max_ 不会生效；想让放宽生效请只改校验区间，"
                                  "采样会自动改为“配额抖动”",
                                  {"quota": (cfg.quota.hot, cfg.quota.warm, cfg.quota.cold)}))

    # 5) 高频阈值陈旧
    mean_hits = freq_mean(cfg.recent_window)
    if cfg.enable_recent_high_freq and cfg.recent_high_freq_threshold < mean_hits:
        issues.append(ConfigIssue("WARN", "STALE_THRESHOLD",
                                  f"高频阈值 {cfg.recent_high_freq_threshold} 低于"
                                  f"近{cfg.recent_window}期均值 {mean_hits:.2f}，区分度弱；"
                                  f"按窗口推荐值为 {suggest_freq_threshold(cfg.recent_window)}"
                                  f"（两者已统一由 suggest_freq_threshold 计算）",
                                  {"threshold": cfg.recent_high_freq_threshold,
                                   "mean": mean_hits,
                                   "suggest": suggest_freq_threshold(cfg.recent_window)}))

    # 6) AC 上限与注释本意冲突
    if cfg.enable_ac_filter and cfg.ac_max < 10:
        issues.append(ConfigIssue("WARN", "INTENT_CONFLICT",
                                  f"AC 上限={cfg.ac_max}：注释称“只排除扎堆号（低AC）”，"
                                  f"但上限同时排除了 AC=10（最离散，85,308注=7.70%）；"
                                  f"若只想去掉扎堆，请把 ac_max 设为 10",
                                  {"ac_min": cfg.ac_min, "ac_max": cfg.ac_max}))

    # 7) 窗口过短
    if ctx.draws_len < cfg.window_period:
        issues.append(ConfigIssue("WARN", "SHORT_WINDOW",
                                  f"历史仅 {ctx.draws_len} 期 < 遗漏窗口 {cfg.window_period} 期，"
                                  f"遗漏统计不稳",
                                  {"have": ctx.draws_len, "need": cfg.window_period}))
    return issues


# ====================== 十二、大众度模块（软排序，不做硬过滤） ======================
# 形态判定全部复用已绑定的 ssq-pattern-mining 技能（scripts/patterns.py），
# 本文件只做“大众度”这一用户自定义概念，不重复实现同尾/连号/等差/位序互换等判定。

def _load_pattern_skill():
    """定位并导入 ssq-pattern-mining 技能的 patterns 模块；导入失败返回 None（只告警，不崩溃）。"""
    import importlib
    import os
    import sys
    roots = [
        os.environ.get("SSQ_PATTERN_SKILL", ""),
        "/data/user/skills/ssq-pattern-mining/scripts",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "skills", "ssq-pattern-mining", "scripts"),
    ]
    for root in roots:
        if root and os.path.isdir(root) and root not in sys.path:
            sys.path.append(root)
    try:
        return importlib.import_module("patterns")
    except Exception:
        return None


PATTERN_SKILL = _load_pattern_skill()

# 各分项权重（合计 1.0）；分数越高 = 越像“大众会选的号” = 分奖风险越大
MASS_WEIGHTS = {
    "birth31": 0.20,   # 红球落在 1..31（可当“日期”）
    "birth12": 0.15,   # 红球落在 1..12（可当“月份/月日”）
    "small": 0.14,     # 小号集中（≤16）
    "consec": 0.12,    # 连号
    "tail": 0.10,      # 同尾
    "ap": 0.06,        # 等差（d≥2，避免与连号重复计数）
    "sym": 0.07,       # 对称（n 与 34-n 同时出现）
    "sum_mid": 0.12,   # 和值落在中区（102 附近）
    "blue_small": 0.04,  # 蓝球小号
}


def _pattern_hits(red: Sequence[int]) -> List[dict]:
    """调用技能 analyze()，返回形态命中清单；技能不可用时返回空（对应分项不计分）。"""
    if PATTERN_SKILL is None:
        return []
    return PATTERN_SKILL.analyze(list(red))["hits"]


def mass_components(red: Sequence[int], blue: int) -> Dict[str, float]:
    """把“大众度”拆成 9 个可在 0..1 的分项；各分项独立归一化。"""
    b = sorted(int(x) for x in red)
    hits = _pattern_hits(b)
    s = set(b)
    n31 = sum(1 for x in b if x <= 31)
    n12 = sum(1 for x in b if x <= 12)
    small = sum(1 for x in b if x <= 16)
    cons = sum(h["params"].get("length", 2) - 1 for h in hits if h["family"] == "consecutive")
    tail = sum(h["params"].get("pairs", 1) for h in hits if h["family"] == "tail_group")
    ap = sum(1 for h in hits if h["family"] == "ap3" and h["params"].get("d", 1) >= 2)
    sym = sum(1 for x in b if x <= 16 and (34 - x) in s)
    total = sum(b)
    return {
        "birth31": n31 / 6.0,
        "birth12": n12 / 6.0,
        "small": small / 6.0,
        "consec": min(cons / 3.0, 1.0),
        "tail": min(tail / 3.0, 1.0),
        "ap": min(ap / 2.0, 1.0),
        "sym": min(sym / 3.0, 1.0),
        "sum_mid": math.exp(-0.5 * ((total - 102.0) / 18.0) ** 2),
        "blue_small": 1.0 if blue <= 8 else (0.5 if blue <= 12 else 0.0),
    }


def _mass_reasons(red: Sequence[int], blue: int, c: Mapping[str, float]) -> List[str]:
    b = sorted(red)
    rs: List[str] = []
    n31 = sum(1 for x in b if x <= 31)
    n12 = sum(1 for x in b if x <= 12)
    if n31 >= 4:
        rs.append(f"{n31}个生日号(≤31)")
    if n12 >= 3:
        rs.append(f"{n12}个≤12月日")
    if c["small"] >= 0.5:
        rs.append(f"小号集中({sum(1 for x in b if x <= 16)}个≤16)")
    if c["consec"] > 0:
        rs.append("含连号")
    if c["tail"] > 0:
        rs.append("含同尾")
    if c["ap"] > 0:
        rs.append("含等差")
    if c["sym"] > 0:
        rs.append("含对称号(和为34)")
    if c["sum_mid"] >= 0.8:
        rs.append(f"和值{sum(b)}居中")
    if blue <= 8:
        rs.append(f"蓝球小号{blue:02d}")
    if not rs:
        rs.append("无明显大众特征")
    return rs


def mass_score(red: Sequence[int], blue: int) -> Tuple[float, List[str]]:
    """返回 (0~1 的大众度分, 简短理由)。分越高越容易被别人同时选中。"""
    c = mass_components(red, blue)
    score = sum(MASS_WEIGHTS[k] * c[k] for k in MASS_WEIGHTS)
    return max(0.0, min(1.0, score)), _mass_reasons(red, blue, c)


def _blue_mass(blue: int) -> float:
    return 1.0 if blue <= 8 else (0.5 if blue <= 12 else 0.0)


def _pick_blue(rng: random.Random, blues: Sequence[int], lam: float = 1.0) -> int:
    """在合法蓝球里按 exp(-λ·蓝球大众度) 加权取一个（偏向大号蓝球）。"""
    ws = [math.exp(-lam * _blue_mass(b)) for b in blues]
    return rng.choices(list(blues), weights=ws, k=1)[0]


def _weighted_sample(items: List[Tuple[float, ...]], k: int, rng: random.Random,
                     lam: float) -> List[Tuple[float, ...]]:
    """按 exp(-λ·mass) 权重“无放回”抽 k 个；权重相同则退化为均匀。"""
    pool = list(items)
    out: List[Tuple[float, ...]] = []
    k = min(k, len(pool))
    for _ in range(k):
        ws = [math.exp(-lam * it[0]) for it in pool]
        tot = sum(ws)
        r = rng.random() * tot
        acc = 0.0
        for i, w in enumerate(ws):
            acc += w
            if acc >= r:
                out.append(pool.pop(i))
                break
        else:
            out.append(pool.pop())
    return out


def mass_baseline(cfg: Config, ctx: ConstraintContext, *, n: int = 5000,
                  seed: int = 20241214) -> Tuple[float, float, int]:
    """均匀随机合法注的大众度均值/标准差（对照组）。合法注⊂定向采样空间，故用拒绝采样即可。"""
    cfg = cfg.resolve()
    rng = random.Random(seed)
    pools = (ctx.profile.hot, ctx.profile.warm, ctx.profile.cold)
    q = cfg.quota
    preds = build_red_predicates(cfg)
    blues = _valid_blues(cfg) or [8]
    vals: List[float] = []
    tries = 0
    while len(vals) < n and tries < n * 60:
        tries += 1
        red = tuple(sorted(rng.sample(list(pools[0]), q.hot)
                           + rng.sample(list(pools[1]), q.warm)
                           + rng.sample(list(pools[2]), q.cold)))
        if check_red(red, ctx, preds) is None:
            vals.append(mass_score(red, rng.choice(blues))[0])
    if not vals:
        return 0.0, 0.0, 0
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
    return mean, sd, len(vals)


def generate_tickets_scored(red_miss: Dict[int, int], blue_miss: Dict[int, int],
                            last_red: List[int], high_freq_set: Set[int], *,
                            pool_size: Optional[int] = None,
                            seed: Optional[int] = None,
                            weight: Optional[float] = None):
    """第二阶段入口：先在合法候选池内攒注，再按大众度软加权抽号。

    返回 [(sorted_red, blue, mass_score, reasons), ...]。
    硬约束与第一阶段完全一致（逐个过 check_one_ticket_red），大众度只影响排序/权重。
    """
    pool_size = int(mass_candidate_pool if pool_size is None else pool_size)
    lam = float(mass_weight if weight is None else weight)
    rng = random.Random(seed if seed is not None else mass_seed)

    hot_pool, warm_pool, cold_pool = split_hot_warm_cold_pool(red_miss)
    valid_blues = [b for b in range(blue_min, blue_max + 1) if check_blue(b, blue_miss)]
    if not valid_blues:
        print("\n⚠️ 蓝球过滤条件过严：1~16 没有一个蓝球符合，请放宽 blue_* 参数！")
        return []

    cands: List[Tuple[int, ...]] = []
    seen_c = set()
    attempts = 0
    budget = max(20000, pool_size * 40)
    qh, qw, qc = _resolve_quota_sample(rng)
    pool_ok = (len(hot_pool) >= qh and len(warm_pool) >= qw and len(cold_pool) >= qc)
    if enable_hotpool_sample and not pool_ok:
        print(f"\n💡提示：冷热池定向采样条件不足（热{len(hot_pool)}/温{len(warm_pool)}/冷{len(cold_pool)}，"
              f"需{qh}/{qw}/{qc}），本次已自动降级为【全局随机采样】")
    while len(cands) < pool_size and attempts < budget:
        attempts += 1
        red = None
        if enable_hotpool_sample and pool_ok:
            red = (rng.sample(hot_pool, qh) + rng.sample(warm_pool, qw)
                   + rng.sample(cold_pool, qc))
        else:
            red = rng.sample(range(1, 34), 6)
        if check_one_ticket_red(red, red_miss, last_red, high_freq_set):
            key = tuple(sorted(red))
            if key in seen_c:
                continue
            seen_c.add(key)
            cands.append(key)

    if not cands:
        return []

    scored: List[Tuple[float, Tuple[int, ...], int]] = []
    for red in cands:
        blue = _pick_blue(rng, valid_blues, lam)
        sc, _ = mass_score(red, blue)
        scored.append((sc, red, blue))

    # 在候选池内做“相对冷门度”归一化，再按 exp(-λ·z) 加权；λ=0 或池内无差异时退化为均匀随机
    vals = [sc for sc, _r, _b in scored]
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
    norm = [(((sc - mu) / sd) if sd > 0 else 0.0, red, blue) for sc, red, blue in scored]
    picked = _weighted_sample(norm, generate_count, rng, lam)
    out = []
    for _z, red, blue in picked:
        s2, reasons = mass_score(red, blue)
        out.append((list(red), blue, s2, reasons))
    return out


def render_mass_table(scored: Sequence[Tuple[List[int], int, float, List[str]]]) -> str:
    """生成“大众度一览”表（追加列，不改旧行文）。"""
    lines = ["\n【大众度一览】（越低越不易与他人撞号；仅用于降低分奖风险，不提高中奖率）"]
    lines.append(f"{'序号':<4}{'红球':<30}{'蓝球':<6}{'大众度':<8}主要理由")
    for i, (red, blue, sc, reasons) in enumerate(scored, 1):
        red_s = " ".join(f"{n:02d}" for n in red)
        lvl = "低" if sc < 0.35 else ("中" if sc < 0.55 else "高")
        lines.append(f"{i:<4}{red_s:<30}{blue:02d}    {sc:.3f}({lvl})  {'；'.join(reasons)}")
    return "\n".join(lines)


# ====================== 十三、主程序 ======================
def main() -> None:
    red_miss_map = build_red_miss_map(history_draws, window_period, miss_cap)
    blue_miss_map = build_blue_miss_map(history_draws, window_period, miss_cap)

    last_red = list(history_draws[-1][0])
    last_blue = history_draws[-1][1]

    high_freq_number_set = get_recent_high_freq_set(
        history_draws, show_recent_cnt, recent_high_freq_threshold,
        mode=high_freq_mode, top_k=recent_high_freq_top_k
    )

    hot_p, warm_p, cold_p = split_hot_warm_cold_pool(red_miss_map)

    print("=" * 92)
    print(f"双色球｜遗漏窗口{window_period}期｜报表窗口{show_recent_cnt}期")
    print(f"AC过滤:{'开启' if enable_ac_filter else '关闭'}｜"
          f"高频硬校验:{'开启' if enable_recent_high_freq else '关闭'}｜"
          f"冷热池定向采样:{'开启' if enable_hotpool_sample else '关闭'}")
    print(f"热池({len(hot_p)}个，遗漏≤{hot_threshold}): {hot_p}")
    print(f"温池({len(warm_p)}个，{hot_threshold}<遗漏≤{warm_threshold}): {warm_p}")
    print(f"冷池({len(cold_p)}个，遗漏>{warm_threshold}): {cold_p}")

    # —— 追加：启动自检（只提示，不改变任何生成行为）——
    cfg_run = Config.from_globals().resolve()
    ctx_run = build_context(history_draws, cfg_run)
    issues = audit(cfg_run, ctx_run)
    if issues:
        print("\n[启动自检]")
        for it in issues:
            print(f"  - [{it.code}] {it.message}")

    # 高频集合诊断：判断阈值是否设废(集合≈33)或设死(集合只剩两三个)
    avg_red_hit = show_recent_cnt * 6 / 33
    print(f"\n[高频号诊断] 近{show_recent_cnt}期每号平均出现 {avg_red_hit:.2f} 次｜"
          f"推荐阈值≈{suggest_freq_threshold(show_recent_cnt)}")
    print(f"[高频号诊断] 选法:{high_freq_mode}｜集合大小 {len(high_freq_number_set)}/33｜"
          f"号码: {sorted(high_freq_number_set)}")
    if len(high_freq_number_set) >= 30:
        print("  ↳ 提示：集合几乎覆盖全部号码，硬校验形同虚设，建议把阈值调高或用 topK")
    if len(high_freq_number_set) <= 4:
        print("  ↳ 提示：集合过小，开硬校验极易凑不出号，建议调低阈值或改用 topK")

    print("=" * 92)
    print(f"上期开奖红球：{sorted(last_red)}，蓝球：{last_blue:02d}，和值{sum(last_red)}｜AC:{calc_ac_value(last_red)}")

    rep = stat_recent_report(history_draws, show_recent_cnt)
    if rep:
        print(f"\n【红球 近{rep['period_total']}期统计】")
        print(f"各期奇数个数序列：{rep['red_odd']}")
        print(f"各期和值序列：{rep['red_sum']}")
        print(f"三区分布(z1,z2,z3)计数：{rep['zone_dist']}")
        print(f"出现连号的期占比：{rep['red_consec_rate']:.2%}")
        print("红球出现频次(高→低)：", end=" ")
        for num, cnt in rep["red_freq"]:
            print(f"{num:02d}({cnt})", end=" ")
        print()
        print(f"\n>>近{show_recent_cnt}期高频号集合({len(high_freq_number_set)}个)：{sorted(high_freq_number_set)}")
        if enable_recent_high_freq:
            print(f">>已开启硬校验：每注至少需包含 {min_need_high_freq_num} 个上述号码")

        print(f"\n【蓝球 近{show_recent_cnt}期走势】")
        print(f"蓝球开奖序列：{rep['blue_list']}")
        print("蓝球出现频次(高→低)：", end=" ")
        for b, cnt in rep["blue_freq"]:
            print(f"{b:02d}({cnt})", end=" ")
        print()
    print("\n" + "=" * 92)

    if enable_mass_module:
        scored = generate_tickets_scored(red_miss_map, blue_miss_map, last_red,
                                         high_freq_number_set)
        tickets = [(r, b) for r, b, _s, _rs in scored]
    else:
        scored = None
        tickets = generate_tickets(red_miss_map, blue_miss_map, last_red, high_freq_number_set)

    for idx, (red, blue) in enumerate(tickets, 1):
        o, e = calc_odd_even(red)
        z1, z2, z3 = count_zone(red)
        rep_cnt = count_repeat(red, last_red)
        cg, cl = count_consecutive_groups(red)
        h, w, c = count_hot_warm_cold(red, red_miss_map)
        print(f"\n第{idx}组：红球 {red}  + 蓝球 {blue:02d}")
        print(f"  指标：奇偶{o}/{e}｜三区{z1}-{z2}-{z3}｜重号{rep_cnt}｜连号{cg}组(最长{cl})｜"
              f"和值{sum(red)}｜AC:{calc_ac_value(red)}")
        print(f"  冷热：热{h} 温{w} 冷{c}｜蓝球遗漏{blue_miss_map[blue]}")
        print(f"  遗漏：{[(n, red_miss_map[n]) for n in red]}")
        if scored is not None:
            _s, _rs = scored[idx - 1][2], scored[idx - 1][3]
            print(f"  大众度：{_s:.3f}｜{'；'.join(_rs)}")

    if scored is not None and scored:
        print(render_mass_table(scored))
        mats = [s for _r, _b, s, _rs in scored]
        gen_mean = sum(mats) / len(mats)
        bmean, bsd, bn = mass_baseline(cfg_run, ctx_run, n=mass_baseline_samples,
                                       seed=20241214)
        z = (gen_mean - bmean) / (bsd / math.sqrt(len(mats))) if bsd > 0 else 0.0
        print(f"\n[大众度对照] 均匀随机合法注均值 {bmean:.3f}±{bsd:.3f}（抽样{bn} 注）"
              f"｜本次均值 {gen_mean:.3f}｜z={z:+.2f}")
        print("  ↳ 说明：大众度只衡量“这一注被别人同时选中的倾向”，用于降低分奖风险，"
              "不提高中奖率，也不改变开奖随机性。")

    print("\n⚠️ 提醒：本程序仅历史统计娱乐，开奖完全随机，不提高中奖概率，理性小额娱乐！")


if __name__ == "__main__":
    try:
        main()
    except ConfigError as e:
        print(f"\n❌ 参数错误：[{e.code}] {e.message}")
        print(f"   明细：{e.detail}")
        raise SystemExit(2)
