# 双色球生成器重构 · 接口设计清单

> 面向开发工程师的实现规格。**本文件只做设计，不修改现有 `ssq_last_last.py`。**
> 所有期望值均来自对随附 43 期数据的实测（全量枚举 C(33,6)=1,107,568，单线程约 12.7s；生成器蒙特卡洛 2 万次）。
> 验收用例中的数字是**硬断言**，实现若对不上说明语义走偏，不要改断言去迁就实现。

---

## 0. 范围与总原则

| 编号 | 原则 |
|---|---|
| P1 | **默认行为不变**：`Config` 全部默认值 + `sampler="quota"` 时，输出集合与现状等价（同一随机种子下分布一致，号码不保证逐注相同）。 |
| P2 | **纯函数优先**：特征层、约束层、打分层不得读写模块级全局变量，不得内部调用 `random`。随机源一律由外部注入 `rng`。 |
| P3 | **形态只做软权重，永不做硬过滤**。形态进入约束层即视为设计违规（理由见 §4.4）。 |
| P4 | **配置错误必须报错**：不再"返回 None → 静默降级"。池不足、配额不合法、参数互斥，分别抛不同异常。 |
| P5 | 仅用标准库（`random` / `dataclasses` / `itertools` / `math` / `statistics`）。不引入 numpy 依赖；基线缓存用 `json` 或 `pickle`。 |
| P6 | 用户可见的中文报表**只允许追加行**，不删除、不改写现有行文与顺序。 |

目标目录（新增文件，不改原文件）：

```
ssq/
  config.py        # Config / Quota / ConfigIssue / audit
  data.py          # Draw / DrawRepository / validate
  features.py      # MissProfile / Pools / 频次 / 高频集合
  metrics.py       # AC / 奇偶 / 三区 / 重号 / 连号（从原文件平移）
  constraints.py   # Predicate / Check / RejectCounter
  sampler.py       # QuotaSampler / GlobalSampler / EnumerativeSampler
  generator.py     # generate() / GenerationResult
  patterns.py      # PatternDef / count_patterns / describe
  baseline.py      # BaselineTable / build / load / save / zscore
  scoring.py       # ScoreSpec / derive_weights / weighted_sample
  backtest.py      # run_backtest / hypergeom_pmf
  report.py        # render / explain_ticket
  legacy.py        # 兼容旧签名 generate_tickets(...)
```

依赖方向严格单向：`config, data → features, metrics → constraints → sampler → generator → scoring/backtest → report`。`patterns → baseline → scoring`，`patterns` 不得依赖 `generator`。

---

## 1. 数据结构

### 1.1 `config.py`

```python
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

@dataclass(frozen=True)
class Quota:
    hot: int = 3
    warm: int = 2
    cold: int = 1

    @property
    def total(self) -> int: ...
    def validate(self) -> None:
        """total != 6 时抛 ConfigError(code='QUOTA_SUM')"""

@dataclass(frozen=True)
class FallbackPolicy:
    on_pool_shortage: Literal["raise", "global_random"] = "global_random"
    on_quota_invalid: Literal["raise", "global_random"] = "raise"
    warn: bool = True

@dataclass(frozen=True)
class Config:
    # ---- 数据窗口 ----
    window_period: int = 43
    miss_cap: Optional[int] = None          # None → window_period
    recent_window: int = 43

    # ---- 红球奇偶 ----
    min_odd: int = 2
    max_odd: int = 4
    min_even: int = 2
    max_even: int = 4
    enforce_even_bounds: bool = False       # 默认 False：偶数界由奇数界推出，避免等价双约束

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

    # ---- 冷热（配额同时供采样层与校验层使用）----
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
    max_single_miss: Optional[int] = None   # None → miss_cap

    # ---- 高频 ----
    enable_recent_high_freq: bool = True
    high_freq_mode: Literal["threshold", "topK"] = "threshold"
    recent_high_freq_threshold: Optional[int] = None   # None → suggest_threshold(recent_window)
    recent_high_freq_top_k: int = 10
    min_need_high_freq_num: int = 1

    # ---- 蓝球 ----
    blue_min: int = 1
    blue_max: int = 16
    blue_parity_rule: Literal["不限", "奇", "偶"] = "不限"
    blue_size_rule: Literal["不限", "小", "大"] = "不限"
    blue_miss_min: int = 0
    blue_miss_max: Optional[int] = None     # None → miss_cap

    # ---- 生成 ----
    generate_count: int = 3
    max_attempts: int = 10000
    seed: Optional[int] = None
    dedupe: bool = True
    sampler: Literal["quota", "global", "enumerate"] = "quota"
    fallback: FallbackPolicy = field(default_factory=FallbackPolicy)
    candidate_pool_size: int = 2000         # 仅打分路径使用
    score_temperature: float = 1.0

    def resolve(self) -> "Config":
        """把 None 型派生字段落定（miss_cap / max_single_miss / blue_miss_max / 高频阈值），
        返回新 Config，原对象不变。"""
    def validate(self) -> None:
        """严格校验，抛 ConfigError；不做启发式告警（告警交给 audit）。"""
```

```python
class ConfigError(ValueError):
    code: str
    detail: dict
```

### 1.2 `data.py`

```python
Draw = Tuple[Tuple[int, ...], int]

@dataclass(frozen=True)
class DrawIssue:
    index: int
    code: str
    detail: dict

class DrawRepository:
    @classmethod
    def from_list(cls, history: Sequence[Draw]) -> "DrawRepository": ...
    def validate(self) -> list[DrawIssue]:
        """检查：红球 6 个且互不相同、1..33、蓝球 1..16、
        历史红球组合重复（warn）、期数 < window_period（warn，不报错）。"""
    def append(self, draw: Draw) -> "DrawRepository": ...   # 追加到末尾，返回新对象
    def last(self) -> Draw: ...
    def tail(self, n: int) -> list[Draw]: ...               # n 超长时返回全部，不补空
    def __len__(self) -> int: ...
```

### 1.3 `features.py`

```python
@dataclass(frozen=True)
class MissProfile:
    red: Mapping[int, int]          # 1..33
    blue: Mapping[int, int]         # 1..16
    hot: Tuple[int, ...]            # 升序
    warm: Tuple[int, ...]
    cold: Tuple[int, ...]
    freq: Mapping[int, int]         # 近 recent_window 期出现次数
    high_freq: FrozenSet[int]
    window: int
    cap: int

    def classify(self, n: int) -> Literal["hot", "warm", "cold"]: ...
    def composition(self, red: Sequence[int]) -> Tuple[int, int, int]: ...
```

`MissProfile` 是**不可变快照**：回测时每期构造一份，禁止缓存到全局。

### 1.4 `constraints.py`

```python
@dataclass(frozen=True)
class ConstraintContext:
    profile: MissProfile
    last_red: Tuple[int, ...]
    cfg: Config

@dataclass(frozen=True)
class Check:
    ok: bool
    code: str
    detail: dict = field(default_factory=dict)

Predicate = Callable[[Tuple[int, ...], ConstraintContext], Check]
```

固定 code 常量（报表与计数器以此为键，**不得改名**）：

| code | 含义 | 对应原行号 |
|---|---|---|
| `RED_ODD_EVEN` | 奇偶 | L312 |
| `RED_ZONE` | 三区 | L316-318 |
| `RED_REPEAT` | 上期重号 | L321 |
| `RED_CONSEC` | 连号 | L324-328 |
| `RED_SUM` | 和值 | L330 |
| `RED_AC` | AC 值 | L333-335 |
| `RED_SINGLE_MISS` | 单号遗漏 | L337-339 |
| `RED_HWC` | 冷热构成 | L341-343 |
| `RED_HIGH_FREQ` | 高频个数 | L345-348 |
| `BLUE_MISS` / `BLUE_PARITY` / `BLUE_SIZE` | 蓝球 | L354-363 |

### 1.5 `patterns.py`

```python
@dataclass(frozen=True)
class PatternDef:
    family: str                     # 见 §4.2 固定取值
    fn: Callable[[Sequence[int]], int]
    definition: str                 # 人类可读，进报表
    max_count: int                  # 理论上界，用于 pmf 数组定长

PATTERNS: Tuple[PatternDef, ...]
```

### 1.6 `baseline.py` / `scoring.py` / `generator.py`

```python
@dataclass(frozen=True)
class ConditioningKey:
    constraint_codes: Tuple[str, ...]     # 生效的 predicate code，排序后
    pool_sizes: Tuple[int, int, int]
    quota: Tuple[int, int, int]
    cfg_digest: str                       # 影响空间的 Config 字段 sha1 前 12 位
    def digest(self) -> str: ...

@dataclass(frozen=True)
class FamilyBaseline:
    family: str
    mean: float
    sd: float
    p_ge1: float
    pmf: Tuple[float, ...]                # index=count

@dataclass(frozen=True)
class BaselineTable:
    key: ConditioningKey
    families: Mapping[str, FamilyBaseline]
    any_p_ge1: float                      # P(至少命中一种形态)，只能由联合枚举得到
    universe: int
    method: Literal["enumerate", "monte_carlo"]
    seed: Optional[int]

@dataclass(frozen=True)
class ScoreSpec:
    weights: Mapping[str, float]          # family -> w，缺省 0
    temperature: float = 1.0

@dataclass(frozen=True)
class Ticket:
    red: Tuple[int, ...]
    blue: int
    score: float = 0.0
    patterns: Mapping[str, int] = field(default_factory=dict)

@dataclass
class GenerationResult:
    tickets: list[Ticket]
    attempts: int
    rejects: dict[str, int]
    duplicates_removed: int
    fallbacks: int
    exhausted: bool
    seed: Optional[int]
    warnings: list[str]
```

---

## 2. 接口清单

### 2.1 `features.py`

```python
def build_miss_map(draws: Sequence[Draw], *, window: int, cap: int,
                   kind: Literal["red", "blue"]) -> dict[int, int]:
```
**契约（必须与现状逐位等价）**：
1. universe：red 为 `1..33`，blue 为 `1..16`。
2. `m[n] = window`（哨兵，与现状一致）。
3. 从最新一期往回遍历 `idx = 0,1,2,...`，只记录**第一次**出现：`if m[n] == window: m[n] = idx`。
4. 统一收尾：`m[n] = min(cap, m[n])`。

等价闭式（可直接用于断言）：
`miss[n] = min(cap, idx_first_seen)`，从未出现则 `min(cap, window)`。

> 实现建议：内部用 `-1` 作哨兵、收尾时 `cap if n not in seen else min(cap, idx)`，结果等价且不会与真实遗漏值混淆。**但输出必须与上式一致**。

```python
def build_profile(draws: Sequence[Draw], cfg: Config) -> MissProfile:
def split_pools(miss: Mapping[int, int], *, hot_threshold: int,
                warm_threshold: int) -> Tuple[Tuple[int, ...], ...]:
def recent_freq(draws: Sequence[Draw], n: int) -> dict[int, int]:
def high_freq_set(freq: Mapping[int, int], *, mode: str, threshold: int,
                  top_k: int) -> frozenset[int]:
    """threshold 模式保留现状语义：只统计出现过的号（0 次不会入集合）。"""
def suggest_threshold(recent_n: int, margin: float = 1.5) -> int:
def freq_mean(recent_n: int) -> float:      # recent_n * 6 / 33
```

### 2.2 `constraints.py`

```python
def build_red_predicates(cfg: Config) -> Tuple[Predicate, ...]:
    """顺序固定，与 §1.4 表格一致。每个 predicate 纯函数、无 RNG、无 I/O。"""

def build_blue_predicates(cfg: Config) -> Tuple[Predicate, ...]: ...

def check_red(red: Sequence[int], ctx: ConstraintContext,
              preds: Sequence[Predicate]) -> Optional[Check]:
    """返回第一个失败的 Check；全通过返回 None。内部先 sorted(red)。"""

def explain_red(red: Sequence[int], ctx: ConstraintContext,
                preds: Sequence[Predicate]) -> list[Check]:
    """返回全部 Check（含 ok=True），供解释层与调参使用。"""

class RejectCounter:
    def __init__(self, codes: Sequence[str]): ...
    def record(self, code: str) -> None: ...
    def snapshot(self) -> dict[str, int]:
        """包含全部 code（0 也保留），另加 '__pass__' 计数。"""
    def pass_rate(self) -> dict[str, float]: ...
```

**接口要求**：`detail` 必须带可展示的实参，例如 `{"odd": 5, "range": (2, 4)}`，不要只回布尔。

### 2.3 `sampler.py`

```python
class PoolShortage(Exception):
    def __init__(self, pool: str, need: int, have: int): ...

class RedSampler(Protocol):
    def draw(self) -> Tuple[int, ...]: ...
    def describe(self) -> dict: ...

class QuotaSampler:
    def __init__(self, pools: Tuple[Sequence[int], ...], quota: Quota,
                 rng: random.Random):
        """构造函数内做：quota.validate()；池容量预检。
        容量不足抛 PoolShortage（**不再返回 None**）。"""
    def draw(self) -> Tuple[int, ...]:
        """互斥池，无需去重：random.sample(hot,qh)+sample(warm,qw)+sample(cold,qc)。"""

class GlobalSampler:
    def __init__(self, universe: range, k: int, rng: random.Random): ...
    def draw(self) -> Tuple[int, ...]: ...

class EnumerativeSampler:
    def __init__(self, space: Sequence[Tuple[int, ...]], rng: random.Random):
        """space 为预枚举的合法组合；内部 shuffle 指针，**无放回**耗尽即抛 Exhausted。"""
    def draw(self) -> Tuple[int, ...]: ...

def enumerate_space(cfg: Config, ctx: ConstraintContext, *,
                    mode: Literal["quota", "valid"] = "quota",
                    preds: Sequence[Predicate] | None = None) -> list[Tuple[int, ...]]:
    """mode='quota'：只遍历 hot×quota.hot × warm×quota.warm × cold×quota.cold 的笛卡尔积
       （默认 3/2/1 → 179,520 项）；
       mode='valid'：遍历 C(33,6) 并保留全部 predicate 通过者（89,891 项）。
       返回列表按组合序，确定性（同 cfg/ctx 必同结果）。
       实现需用 itertools.combinations，禁止 6 层嵌套循环。"""
```

> 现状 `try_sample_from_pool`（L368-384）返回 `None` 触发静默降级；新实现中"配额和≠6"属于**配置错误**（`ConfigError`），"池数量不足"属于**运行期状态**（`PoolShortage`），二者不得混为一谈。

### 2.4 `generator.py`

```python
def build_context(draws: Sequence[Draw], cfg: Config) -> ConstraintContext:
    """= ConstraintContext(build_profile(draws, cfg.resolve()), sorted(draws[-1][0]), cfg)"""

def generate(cfg: Config, ctx: ConstraintContext, *,
             k: int | None = None,
             sampler: RedSampler | None = None,
             scorer: "Scorer | None" = None) -> GenerationResult:
```

语义（按顺序实现）：

1. `k = k or cfg.generate_count`；`rng = random.Random(cfg.seed)`；记录 seed。
2. 若 `sampler is None`：按 `cfg.sampler` 构造。`quota` 抛 `PoolShortage` 时按 `cfg.fallback` 处理，`fallbacks += 1`，并写 warning。
3. 终止条件：`len(tickets) == k`，或 `attempts == max_attempts`，或采样器抛 `Exhausted`（枚举模式）。`attempts` 只计"采样一次候选"，每注成功不额外消耗 `k` 的预算，但**与失败共享 `max_attempts`**（与现状一致，见验收 A12）。
4. 每次候选：先跑 `check_red`；失败则 `rejects[code] += 1`，继续；成功则再取蓝球。
5. 蓝球：`valid_blues = [b for b in range(blue_min, blue_max+1) if 全部 blue predicate 通过]`，一次性算好；空则抛 `NoValidBlue`（**不要返回空列表 + 打印**）。取 `rng.choice(valid_blues)`。
6. `dedupe=True` 时以 `frozenset(red)` 为键；重复则 `duplicates_removed += 1`，不计入 tickets，**不回滚 attempts**。
7. 打分路径（`scorer is not None`）：
   - 先抽 `cfg.candidate_pool_size` 个通过硬约束的候选；
   - `weighted_sample(cands, k, rng, temperature=cfg.score_temperature)`；
   - 候选不足 `k` 时按实际数量返回并置 `exhausted=True`。
8. `exhausted = attempts >= cfg.max_attempts and len(tickets) < k`。
9. 结束打印：`exhausted` 的文案**必须**区分两种原因（预算耗尽 / 组合耗尽），现状 L417-419 统一归因"条件过严"是错误诊断，不要复制。

```python
class NoValidBlue(Exception): ...
class Exhausted(Exception): ...
```

### 2.5 `patterns.py`

```python
def count_patterns(red: Sequence[int]) -> dict[str, int]:
    """入参允许无序，内部 sorted；返回 {family: count}，5 个 family 必须全部存在（含 0）。"""
def describe_pattern(family: str, red: Sequence[int]) -> list[str]:
    """解释层用，例如 same_tail → ['07-17', '07-27', '17-27']；
    ap3 → ['07-17-27']；step2_seg3 → ['03-05-07']。"""
```

### 2.6 `baseline.py`

```python
def build_baseline(key: ConditioningKey, *,
                   mode: Literal["enumerate", "monte_carlo"] = "enumerate",
                   n_samples: int = 200_000,
                   seed: int = 20241214) -> BaselineTable:
    """enumerate 模式全量跑 C(33,6)（约 13s），统计每个 family 的
    mean / sd / p_ge1 / pmf。monte_carlo 仅作交叉校验，抽样口径必须与
    enumerator 的 universe 一致（默认全体组合，不施加约束）。"""

def zscore(count: int, b: FamilyBaseline) -> float:
    return (count - b.mean) / b.sd if b.sd > 0 else 0.0

def p_value(count: int, b: FamilyBaseline, *, two_sided: bool = True) -> float:
    """单期 count 的精确 p 值，用 pmf 求和，不要用正态近似
    （count 值域仅 0..7，正态近似误差大）。"""

def p_value_mean(observed: Sequence[int], b: FamilyBaseline) -> float:
    """多期均值检验：把 pmf 自卷积 len(observed) 次得到和分布，再对
    sum(observed) 求双尾 p。43 期时支撑集约 0..300，可精确计算，不要退化成 z 检验。"""

def zscore_mean(observed: Sequence[int], b: FamilyBaseline) -> float:
    """(mean(observed) - b.mean) / (b.sd / sqrt(len(observed)))；sd == 0 时返回 0.0。"""

def save(table: BaselineTable, path: str) -> None: ...
def load(path: str) -> BaselineTable: ...
def get_or_build(cfg: Config, ctx: ConstraintContext, cache_dir: str) -> BaselineTable:
    """key 由 constraint_codes + pool_sizes + quota + cfg_digest 组成；
    cfg_digest 必须包含所有影响合法空间的字段（§1.6），否则缓存会串味。"""
```

### 2.7 `scoring.py`

```python
class Scorer(Protocol):
    def score(self, red: Sequence[int]) -> tuple[float, dict[str, int]]: ...
    def describe(self) -> dict: ...

def family_p_values(observed: Mapping[str, Sequence[int]],
                    table: BaselineTable) -> dict[str, float]:
    """observed[family] = 历史每期的 count 序列；内部用 p_value_mean。"""

def benjamini_hochberg(pvals: Mapping[str, float]) -> dict[str, float]: ...

def derive_weights(table: BaselineTable,
                   observed: Mapping[str, Sequence[int]],
                   *,
                   alpha: float = 0.05,
                   min_periods: int = 300,
                   min_effect_z: float = 2.0) -> dict[str, float]:
    """返回 {family: weight}。
    规则：n_periods < min_periods → 全部 0（样本不足，形态仅作解释）；
          否则 q < alpha 且 |z| >= min_effect_z 的族才给非零权重（建议 weight = clip(z, -3, 3) / 3）。
    当前 43 期数据必须返回全 0（见验收 A18）。"""

def score(red: Sequence[int], spec: ScoreSpec,
          table: BaselineTable) -> tuple[float, dict[str, int]]:
    """返回 (score, patterns)。score = sum(w_f * z_f)。限制 |score| <= 5，避免单注极端权重。"""

def weighted_sample(cands: Sequence[Ticket], k: int, rng: random.Random,
                    *, temperature: float = 1.0) -> list[Ticket]:
    """softmax 权重无放回抽样；权重相同则退化为均匀。禁止对候选重复加权累乘。"""
```

### 2.8 `backtest.py`

```python
def hypergeom_pmf(m: int = 6, n: int = 6, N: int = 33) -> dict[int, float]:
    """{命中个数: 概率}。期望值见验收 A21。"""

def run_backtest(draws: Sequence[Draw], cfg: Config, *,
                 k: int = 3,
                 scorer: "Scorer | None" = None,
                 start: int | None = None,
                 seed: int | None = None) -> BacktestReport:
    """对每个 t in [start, len(draws))：
        ctx_t = build_context(draws[:t], cfg)     # 只允许用 t 之前的数据
        生成 k 注，统计红球命中数（与 draws[t][0] 求交）。
    **硬约束：任何特征不得看到 draws[t] 及之后的数据**（见验收 A20）。"""

@dataclass(frozen=True)
class PeriodResult:
    index: int
    predicted: list[Ticket]
    hits: list[int]

@dataclass(frozen=True)
class BacktestReport:
    periods: int
    per_period: list[PeriodResult]
    hit_dist: dict[int, float]        # 实测命中数分布
    expected: dict[int, float]        # 超几何基线
    z: float                          # 平均命中数相对基线的 z
    warnings: list[str]
```

### 2.9 `report.py`

```python
@dataclass(frozen=True)
class TicketExplain:
    red: Tuple[int, ...]
    blue: int
    metrics: dict          # odd/even, zone, repeat, consec, sum, ac, hwc, blue_miss
    patterns: dict[str, int]
    pattern_detail: dict[str, list[str]]
    checks: list[Check]
    notes: list[str]       # 例如 '形态分仅用于解释，不改变中奖概率'

def explain_ticket(t: Ticket, ctx: ConstraintContext,
                   preds: Sequence[Predicate],
                   table: BaselineTable) -> TicketExplain: ...

def render(ex: Sequence[TicketExplain], ctx: ConstraintContext,
           result: GenerationResult, table: BaselineTable) -> str: ...
```

### 2.10 `config.audit`

```python
def audit(cfg: Config, ctx: ConstraintContext) -> list[ConfigIssue]:
    """在启动时打印，不发异常。必须识别的 code：
    DEAD_FILTER      —— 该 predicate 通过率 = 100%，恒不生效
    NEAR_DEAD        —— 通过率 >= 99.9%
    SAMPLER_LOCKED   —— 采样配额锁死了校验区间，调松校验无效果
    QUOTA_MISMATCH   —— quota 与 min/max_hot|warm|cold 不一致
    STALE_THRESHOLD  —— 高频阈值 < freq_mean(recent_window)
    INTENT_CONFLICT  —— ac_max < 10 但同时声称"只排除扎堆"
    SHORT_WINDOW     —— len(draws) < window_period
    """
```

---

## 3. 兼容层

```python
# legacy.py
def generate_tickets(red_miss, blue_miss, last_red, high_freq_set):
    """旧签名保留，返回 [(sorted_red_list, blue), ...]。
    内部把入参包装成 MissProfile + ConstraintContext，调用 generate()，
    再转回旧格式。三种旧的模块级开关（enable_hotpool_sample 等）由
    legacy 内部读取一次并映射到 Config，禁止新代码继续读全局。"""
```

要求：旧输出行文**一字不改**，新信息（形态、拒绝原因、基线对比）作为**追加行**输出。

---

## 4. 关键语义约定（避免实现走偏）

### 4.1 冷热配额是"分布参数"，不是"硬切断"

现状 `min_hot==max_hot==3`（L103-108）与采样配额（L121-123）重复表达同一件事，导致放宽校验无效果（实测：把区间放宽到 2-4 / 1-3 / 0-2，输出仍 100% 是 3/2/1）。新设计：

- `quota` 决定**采样分布**；`min_/max_*` 决定**校验边界**。
- `Config.validate()` 必须强制 `min_hot <= quota.hot <= max_hot`（其余两池同理），否则抛 `ConfigError(code='QUOTA_MISMATCH')`。
- 若用户把区间放宽（例如 2..4），采样层必须改用"配额抖动"：从 `hot` 的可行区间内按均匀抽一个 `q_hot`，再补齐 warm/cold。**这是唯一能让放宽生效的实现方式**。

单号边际概率（43 期实际池：热 18 / 温 11 / 冷 4）：

| 池 | 单号概率 | 均匀值 |
|---|---|---|
| 热 | 3/18 = 16.67% | 18.18% |
| 温 | 2/11 = 18.18% | 18.18% |
| 冷 | 1/4 = 25.00% | 18.18% |

实现者不要"顺手修正"成 1/3 之类——这是用户的显式选择，只能在报表里加一行提示：`冷池仅 N 个号，1 个配额使单号概率升到 1/N`。

### 4.2 形态族的可计算定义（必须逐字实现）

| family | 定义 | 基线均值 | 基线 sd | P(≥1) |
|---|---|---|---|---|
| `same_tail` | 无序对 {a,b}，`a%10 == b%10`（10/20/30 尾为 0） | 1.1080 | 0.8943 | 76.26% |
| `step2_seg3` | 存在 a 使 {a, a+2, a+4} ⊆ 号码；计数 = 这样的 a 的个数 | 0.1063 | 0.3416 | 9.61% |
| `mult_pair` | 无序对 (a,b)，`2 <= a < b`，`a*b <= 33` 且 `a*b ∈ 号码` | 0.0990 | 0.3226 | 9.19% |
| `ap3` | 无序对 (a,b)，`a < b`，`2b-a <= 33` 且 `2b-a ∈ 号码` | 0.9384 | 0.8993 | 63.62% |
| `digit_rev` | 无序对 {n, rev(n)}，rev 按两位补零反转，`n != rev`，两者均在号码内 | 0.1705 | 0.3904 | 16.50% |

`digit_rev` 的全部可能对（写死测试用）：(1,10)、(2,20)、(3,30)、(12,21)、(13,31)、(23,32)。
`max_count`：same_tail 7、step2_seg3 4、mult_pair 5、ap3 6、digit_rev 3。

### 4.3 基线必须条件化

同族在"全体空间"与"现有约束空间"的基线差异显著：

| family | 全体空间 P(≥1) | 现有约束空间 P(≥1) | 全体均值 | 条件均值 |
|---|---|---|---|---|
| same_tail | 76.26% | 74.46% | 1.108 | 1.049 |
| step2_seg3 | 9.61% | **5.57%** | 0.106 | 0.057 |
| mult_pair | 9.19% | 8.14% | 0.099 | 0.085 |
| ap3 | 63.62% | 59.63% | 0.938 | 0.744 |
| digit_rev | 16.50% | 13.00% | 0.171 | 0.132 |

若用无条件基线给现有生成器打分，会把"3 热 2 温 1 冷"的结构性偏差误记成形态效应（冷池只有 4 个号，直接改变同尾/差值分布）。`get_or_build` 的 key 必须包含 `pool_sizes`。

### 4.4 形态不得进入约束层

- `P(至少一种形态) = 93.893%`：作为硬过滤几乎是空约束，只会制造"控制了形态"的错觉。
- 单族通过率很高（same_tail 76%、ap3 64%），但多族串联 + 与 AC/连号/和值强相关（同尾会压低 AC、抬高连号），会互相抵消。
- 形态的统计证据目前为零：43 期实测 z = -0.79 / -0.25 / +1.77 / +1.47 / +0.65，BH 校正后 q = 0.643 / 0.799 / 0.356 / 0.356 / 0.643，**无一显著**。
- 因此第一阶段 `weights` 全 0，形态只进报表。`derive_weights` 的 `min_periods=300` 是硬门槛。

### 4.5 必须修掉的"恒真条件"

| 条件 | 位置 | 事实 |
|---|---|---|
| `max_single_miss = miss_cap` | 原 L110 / L149-151 | 遗漏值已 clamp 到 cap，该条件通过率 100.00% |
| `blue_miss_max = window_period` | 原 L132 / L354 | 蓝球遗漏上界同为 cap，通过率 100% |
| 高频阈值 7 + `min_need=1` | 原 L115/L117/L345-348 | 通过率 99.99%，只剔除 C(9,6)=84 注 |
| 冷热 3/2/1 校验 | 原 L341-343 | 采样已锁死，实测放宽后仍 100% 是 (3,2,1) |

`audit()` 必须把前三条报成 `DEAD_FILTER` / `NEAR_DEAD` / `STALE_THRESHOLD`，第四条报成 `SAMPLER_LOCKED`。

---

## 5. 验收用例

> 全部使用随附 43 期数据，`cfg = Config()`（默认值）。断言值精确到小数位。
> 公共前置（每个用例可独立执行）：
> ```python
> cfg   = Config().resolve()
> ctx   = build_context(history_draws, cfg)
> prof  = ctx.profile
> preds = build_red_predicates(cfg)
> FAMILIES = ("same_tail", "step2_seg3", "mult_pair", "ap3", "digit_rev")
> ```

### A01 数据校验
```python
repo = DrawRepository.from_list(history_draws)
assert len(repo) == 43
assert repo.validate() == []          # 无 error 级问题
```

### A02 遗漏映射（逐号精确）
```python
prof = build_profile(history_draws, Config())
assert prof.red == {7:0,15:0,17:0,21:0,27:0,30:0,
                    1:1,3:1,5:1,22:1,
                    10:2,20:2,28:2,32:2,33:2,
                    6:3,12:3,18:3,
                    2:4,8:4,16:4,23:4,
                    14:5,19:5,24:5,
                    9:6,29:6,
                    11:7, 26:8,
                    4:9, 13:11, 31:12, 25:14}
```

### A03 冷热池
```python
assert prof.hot  == (1,3,5,6,7,10,12,15,17,18,20,21,22,27,28,30,32,33)   # 18 个
assert prof.warm == (2,8,9,11,14,16,19,23,24,26,29)                        # 11 个
assert prof.cold == (4,13,25,31)                                           # 4 个
assert len(prof.hot)+len(prof.warm)+len(prof.cold) == 33
```

### A04 高频集合
```python
assert freq_mean(43) == pytest.approx(7.8181818, abs=1e-6)
assert suggest_threshold(43) == 9
f7 = high_freq_set(prof.freq, mode="threshold", threshold=7, top_k=10)
assert len(f7) == 24
assert sorted(f7) == [1,2,4,5,6,7,9,10,11,13,14,15,16,17,19,20,21,22,24,26,27,29,30,32]
assert len(high_freq_set(prof.freq, mode="threshold", threshold=9, top_k=10)) == 12
```

### A05 全量空间与合法性
```python
space = enumerate_space(cfg, ctx, mode="valid")
assert len(space) == 89_891
assert len(space) / 1_107_568 == pytest.approx(0.081161, abs=1e-5)
assert space == sorted(space) and len(set(space)) == 89_891
```

### A06 单条 predicate 通过数（全量枚举，硬断言）
| code | 通过数 | 占比 |
|---|---|---|
| `RED_ODD_EVEN` | 913,920 | 82.52% |
| `RED_ZONE` | 1,075,690 | 97.12% |
| `RED_REPEAT` | 1,043,640 | 94.23% |
| `RED_CONSEC` | 990,990 | 89.47% |
| `RED_SUM` | 978,098 | 88.31% |
| `RED_AC` | 907,566 | 81.94% |
| `RED_SINGLE_MISS` | **1,107,568** | 100.00%（死条件） |
| `RED_HWC` | 179,520 | 16.21% |
| `RED_HIGH_FREQ` | 1,107,484 | 99.99% |

累计（按 §1.4 顺序）：913,920 → 886,035 → 839,649 → 752,578 → 683,490 → 562,265 → 562,265 → 89,904 → **89,891**。

### A07 定向采样空间
```python
pool_space = enumerate_space(cfg, ctx, mode="quota")
assert len(pool_space) == 179_520                      # C(18,3)·C(11,2)·C(4,1)
assert len([c for c in pool_space if check_red(c, ctx, preds) is None]) == 89_891
```

### A08 单号边际概率（蒙特卡洛 20,000 注，seed 固定）
```python
cfg = replace(Config(), generate_count=20_000, max_attempts=1_000_000, seed=20241214)
res = generate(cfg, ctx)
cnt = Counter(n for t in res.tickets for n in t.red)
p = {n: cnt[n] / len(res.tickets) for n in range(1, 34)}
assert statistics.mean(p[n] for n in prof.hot)  == pytest.approx(0.1667, abs=0.004)
assert statistics.mean(p[n] for n in prof.warm) == pytest.approx(0.1818, abs=0.004)
assert statistics.mean(p[n] for n in prof.cold) == pytest.approx(0.2500, abs=0.005)
assert max(p, key=p.get) in prof.cold                 # 冷号单号概率反而最高
assert all(prof.composition(t.red) == (3, 2, 1) for t in res.tickets)
```
> `max_attempts` 必须同步放大；沿用默认 10,000 时只会产出约 4,900 注（见 A12）。

### A09 全局随机通过率
```python
ok = sum(1 for _ in range(200_000)
         if check_red(GlobalSampler(range(1,34), 6, rng).draw(), ctx, preds) is None)
assert ok / 200_000 == pytest.approx(0.0812, abs=0.002)
```

### A10 配额错误必须报错（替换静默降级）
```python
with pytest.raises(ConfigError) as e:
    Quota(hot=4, warm=2, cold=1).validate()
assert e.value.code == "QUOTA_SUM"

# 池容量不足是运行期异常，不是配置错误
with pytest.raises(PoolShortage) as e:
    QuotaSampler(([1,2],[3],[4]), Quota(3,2,1), rng).draw()
assert e.value.pool == "hot"
```
> 现状对照：把 `sample_take_hot` 改成 4 时，10,000 次尝试只产出 300 注并打印"条件不足"（实测），属于错误归因。

### A11 去重
```python
cfg = replace(Config(), generate_count=5_000, max_attempts=200_000, seed=1)
res = generate(cfg, ctx)
assert len({t.red for t in res.tickets}) == len(res.tickets)
assert res.duplicates_removed > 0
```
> 现状对照：请求 20,000 注时产出 4,906 注，其中 115 注红球完全重复。

### A12 预算语义
```python
res = generate(replace(Config(), generate_count=20_000, max_attempts=10_000), ctx)
assert res.attempts == 10_000
assert res.exhausted is True
# 约 50% 通过率 × 10,000 次尝试，再扣去重（实测重复率 2.3%）
assert 4_600 <= len(res.tickets) <= 4_906
assert res.duplicates_removed > 0
assert any("attempts" in w or "预算" in w for w in res.warnings)
assert not any("条件过严" in w for w in res.warnings)      # 不得沿用错误归因
```

### A13 可复现
```python
a = generate(replace(Config(), seed=42), ctx)
b = generate(replace(Config(), seed=42), ctx)
c = generate(replace(Config(), seed=43), ctx)
assert [t.red for t in a.tickets] == [t.red for t in b.tickets]
assert [t.red for t in a.tickets] != [t.red for t in c.tickets]
assert a.seed == 42
```

### A14 分布快照（回归防护）
```python
space = enumerate_space(Config(), ctx, mode="valid")
ac = Counter(calc_ac(t) for t in space)
assert dict(ac) == {0:93, 1:437, 2:3093, 3:9642, 4:32735, 5:68694,
                    6:184858, 7:224408, 8:339540, 9:158760, 10:85308}
assert Counter(count_zone(t) for t in space)[(2,2,2)] == 166_375
assert dict(Counter(count_repeat(t, ctx.last_red) for t in space)) == \
    {0:296010, 1:484380, 2:263250, 3:58500, 4:5265, 5:162, 6:1}
```
> 附注：`AC=10` 共 85,308 注（7.70%）被 `ac_max=9` 整体排除。若用户本意是"只排除扎堆"，应设 `ac_max=10`。此点作为 `INTENT_CONFLICT` 由 `audit()` 提示，**不擅自改默认值**。

### A15 形态计数（逐例）
```python
assert count_patterns((7,15,17,21,27,30)) == {
    "same_tail": 3, "step2_seg3": 0, "mult_pair": 0, "ap3": 2, "digit_rev": 0}
assert count_patterns((1,3,5,15,21,22)) == {
    "same_tail": 2, "step2_seg3": 1, "mult_pair": 1, "ap3": 1, "digit_rev": 0}
assert count_patterns((2,8,15,16,23,32)) == {
    "same_tail": 1, "step2_seg3": 0, "mult_pair": 2, "ap3": 0, "digit_rev": 1}
```

### A16 无条件基线
```python
key = ConditioningKey(constraint_codes=(), pool_sizes=(18, 11, 4),
                      quota=(3, 2, 1), cfg_digest="unconditional")
tbl = build_baseline(key, mode="enumerate")
assert tbl.universe == 1_107_568
b = tbl.families
assert (b["same_tail"].mean, b["same_tail"].sd)     == pytest.approx((1.1080, 0.8943), abs=2e-3)
assert (b["step2_seg3"].mean, b["step2_seg3"].sd)   == pytest.approx((0.1063, 0.3416), abs=2e-3)
assert (b["mult_pair"].mean, b["mult_pair"].sd)     == pytest.approx((0.0990, 0.3226), abs=2e-3)
assert (b["ap3"].mean, b["ap3"].sd)                 == pytest.approx((0.9384, 0.8993), abs=2e-3)
assert (b["digit_rev"].mean, b["digit_rev"].sd)     == pytest.approx((0.1705, 0.3904), abs=2e-3)
assert b["same_tail"].p_ge1  == pytest.approx(0.7626, abs=5e-4)
assert b["step2_seg3"].p_ge1 == pytest.approx(0.0961, abs=5e-4)
assert tbl.any_p_ge1         == pytest.approx(0.93893, abs=5e-4)   # 93.893%
```

### A17 条件基线（在 89,891 合法空间内）
```python
key_conditional = ConditioningKey(
    constraint_codes=("RED_ODD_EVEN","RED_ZONE","RED_REPEAT","RED_CONSEC","RED_SUM",
                      "RED_AC","RED_SINGLE_MISS","RED_HWC","RED_HIGH_FREQ"),
    pool_sizes=(18, 11, 4), quota=(3, 2, 1), cfg_digest="default")
tbl_c = build_baseline(key_conditional, mode="enumerate")
assert tbl_c.universe == 89_891
assert tbl_c.families["same_tail"].mean   == pytest.approx(1.049, abs=3e-3)
assert tbl_c.families["step2_seg3"].mean  == pytest.approx(0.057, abs=3e-3)
assert tbl_c.families["mult_pair"].mean   == pytest.approx(0.085, abs=3e-3)
assert tbl_c.families["ap3"].mean         == pytest.approx(0.744, abs=3e-3)
assert tbl_c.families["digit_rev"].mean   == pytest.approx(0.132, abs=3e-3)
assert tbl_c.families["same_tail"].p_ge1  == pytest.approx(0.7446, abs=5e-4)
assert tbl_c.families["step2_seg3"].p_ge1 == pytest.approx(0.0557, abs=5e-4)
```

### A18 显著性门槛（当前必须全 0 权重）
```python
obs = {f: [count_patterns(d[0])[f] for d in history_draws] for f in FAMILIES}
base = tbl.families
# 逐族 z（基于 43 期均值与全体空间基线）
assert zscore_mean(obs["same_tail"],  base["same_tail"])  == pytest.approx(-0.79, abs=0.06)
assert zscore_mean(obs["step2_seg3"], base["step2_seg3"]) == pytest.approx(-0.25, abs=0.06)
assert zscore_mean(obs["mult_pair"],  base["mult_pair"])  == pytest.approx(+1.77, abs=0.06)
assert zscore_mean(obs["ap3"],        base["ap3"])        == pytest.approx(+1.47, abs=0.06)
assert zscore_mean(obs["digit_rev"],  base["digit_rev"])  == pytest.approx(+0.65, abs=0.06)
qs = benjamini_hochberg({f: p_value_mean(obs[f], base[f]) for f in FAMILIES})
assert qs["same_tail"]  > 0.55
assert qs["step2_seg3"] > 0.70
assert qs["mult_pair"]  > 0.30
assert qs["ap3"]        > 0.30
assert qs["digit_rev"]  > 0.55
w = derive_weights(tbl_c, obs)
assert w == {}   # 或 {f: 0.0 for f in FAMILIES}；min_periods=300 未达
assert score((7,15,17,21,27,30), ScoreSpec(weights=w), tbl_c)[0] == 0.0
```
> 实测参考：q = 0.643 / 0.799 / 0.356 / 0.356 / 0.643（正态近似），精确卷积结果略有差异，故用下界断言。

### A19 启动自检
```python
codes = {i.code for i in audit(Config(), ctx)}
assert "DEAD_FILTER" in codes        # max_single_miss
assert "NEAR_DEAD" in codes          # 高频 min_need=1
assert "SAMPLER_LOCKED" in codes     # 3/2/1 双写
assert "STALE_THRESHOLD" in codes    # 7 < 7.818
issues = [i for i in audit(Config(), ctx) if i.code == "DEAD_FILTER"]
assert len(issues) == 2              # RED_SINGLE_MISS + BLUE_MISS
```

### A20 回测无泄漏
```python
seen_lengths = []
orig = ssq.features.build_profile

def spy(draws, cfg):
    seen_lengths.append(len(draws))      # 记录每期实际喂进去的历史长度
    return orig(draws, cfg)

monkeypatch.setattr(ssq.features, "build_profile", spy)
report = run_backtest(history_draws, Config(), k=3, start=10)
assert report.periods == 33
assert seen_lengths == list(range(10, 43))      # 第 t 期只看到 t 条
# 期数不足 window 时不崩溃
run_backtest(history_draws[:5], Config(), k=1, start=1)
```

### A21 命中分布对齐超几何
```python
assert hypergeom_pmf() == pytest.approx({
    0: 0.267261, 1: 0.437337, 2: 0.237683, 3: 0.052818,
    4: 0.004754, 5: 0.000146, 6: 0.000001}, abs=2e-6)
report = run_backtest(history_draws, Config(), k=3, start=10)
assert report.expected == pytest.approx(hypergeom_pmf())
assert sum(report.hit_dist.values()) == pytest.approx(1.0)
assert abs(report.z) < 3.0          # 冒烟级，不作为"策略有效"的证据
```
> 说明：单注命中数在"目标期均匀独立"下恒为超几何分布，与选号策略无关。回测只能证明实现无泄漏、无偏，**不能**证明策略优于随机；报表必须写明这一点。

### A22 解释层
```python
result = generate(cfg, ctx, k=1, seed=1)
ex = explain_ticket(Ticket((7,15,17,21,27,30), 14), ctx, preds, tbl_c)
assert ex.patterns["same_tail"] == 3
assert ex.pattern_detail["same_tail"] == ["07-17", "07-27", "17-27"]
assert ex.pattern_detail["ap3"] == ["07-17-27", "15-21-27"]        # 需按此顺序输出
assert all(c.ok for c in ex.checks)
assert any("不改变中奖概率" in n for n in ex.notes)
assert "形态分" in render([ex], ctx, result, tbl_c)
```
> `(7,15,17,21,27,30)` 的 ap3 实测计数为 2：07-17-27（d=10）与 15-21-27（d=6）。

### A23 性能
```
全量枚举 mode="valid"        ≤ 30s（单线程，实测 12.7s）
基线缓存 load                ≤ 2s
generate(k=3, sampler="quota") ≤ 50ms
```

### A24 兼容
```python
old = generate_tickets(red_miss_map, blue_miss_map, last_red, high_freq_set)
assert all(isinstance(t[0], list) and isinstance(t[1], int) for t in old)
# 旧报表文案逐字保留，仅允许在末尾追加新行
```

---

## 6. 实施顺序

| 阶段 | 内容 | 对应验收 | 风险 |
|---|---|---|---|
| P0 | `config` / `data` / `features` / `metrics` 平移 + `audit()`；旧文件仍走原逻辑 | A01-A04, A19 | 无 |
| P1 | `constraints` 拆 predicate + `RejectCounter`；报表打印拒绝原因 | A06, A22 | 低 |
| P2 | `sampler` / `generator` 重构（配额抖动、`PoolShortage`、去重、seed）；`legacy` 兼容层 | A05, A07-A13, A24 | 中：需逐条对齐默认行为 |
| P3 | `EnumerativeSampler` + 空间缓存 | A05, A07, A23 | 低 |
| P4 | `patterns` / `baseline` / `backtest` / `report`，权重默认全 0 | A14-A18, A20-A21 | 低（不进入生成路径） |
| P5 | 数据积累到 ≥300 期后，才允许 `derive_weights` 输出非零权重 | A18 需改门槛断言 | 高：需重新评估统计功效 |

## 7. 明确不做

1. 不把任何形态变成硬过滤或"必含形态"约束（P(≥1)=93.9%，无意义且会与其他约束互相抵消）。
2. 不改 `history_draws` 的数据格式与"追加到末尾"的约定。
3. 不修正 `1冷 → 单号 25%` 这一反直觉后果，只做提示（这是用户的显式配额选择）。
4. 不在 `derive_weights` 里用正态近似算 p 值（count 值域仅 0-7）。
5. 不为了"看起来更随机"而改随机源或引入洗牌之外的均匀化技巧。
6. 不改 `check_*` 的判定阈值默认值（如 `ac_max`），只在 `audit()` 里报 `INTENT_CONFLICT`。
