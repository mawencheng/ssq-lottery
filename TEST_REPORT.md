# 双色球第二轮迭代测试报告

- 日期：2026-12-15
- 分支：`trae/agent-b33e94a7ec37fe90`
- 迭代基线：`f8cea0c`（第一轮 walk-forward 回测）
- 本轮代码提交：`389df80e2051537cb0bd4f946a140f38730b96ce`
- 环境：Python 3.13.5 / Linux 6.18.5 / Asia/Shanghai
- 数据：`draws.csv` 2101 期（2013001~2026143），回测预热 43 期，2058 个目标期

## 1. 概要

本轮按 P0/P1/P2 完成 9 项迭代，核心变化：

1. 参数区与 `Config()` 默认值收敛，新增逐字段一致性测试；
2. 冷热配额由硬 3/2/1 改为区间 2-4 / 1-3 / 0-2，冷池为空不再产出 0 注；
3. 新增冷热边界、历史不足、0 注、数据校验、内置形态判定等测试，共 **42 项全部通过**；
4. 跑完 4 seed A/B 与参数扫描，保留区间方案与 `高频阈值=9 / AC上限=10`；
5. 大众度打分在无 `ssq-pattern-mining` 技能时启用内置实现，验收 z≈−44；
6. 新增 v3 基线（区间口径），v1/v2 保留；当前默认值回归 PASS。

**结论：中奖概率没有可检测提升；本轮改动的价值在于消除 0 注、扩大形态覆盖、
统一口径和补齐可复现验收，而不是提高中奖率。**

## 2. 改动清单

### P0 正确性

| # | 改动 | 文件 |
|---|---|---|
| 1 | `Config` 默认值对齐参数区：`ac_max=10`、`recent_high_freq_threshold=9`、`dedupe=True` | `ssq/config.py` |
| 1 | 新增参数一致性测试（逐字段比较 `config_from_globals().resolve()` 与 `Config().resolve()`） | `tests/test_config_consistency.py` |
| 2 | 冷热池不可行时运行期放宽配额，并同步收紧 HWC 谓词；`GenerationResult.hwc_relaxed` 记录 | `ssq/sampler.py`、`ssq/generator.py` |
| 2 | 回测记录 `attempts/acceptance/relaxed/hwc`，CSV 增加对应列 | `ssq/backtest.py` |
| 3 | 冷池空、历史不足、空历史、0 注、非法区间测试 | `tests/test_quota_boundaries.py` |

### P1 策略与验收

| # | 改动 | 文件 |
|---|---|---|
| 4 | 冷热配额区间化；采样按组合数加权抖动（合法空间内均匀）；A/B 脚本 | `ssq/config.py`、`ssq/sampler.py`、`ab_backtest.py` |
| 5 | 高频阈值 7~11、AC 上限 8~10 扫描脚本与结果 | `param_sweep.py`、`backtest_out/param_sweep.csv` |
| 6 | 形态技能不可用时使用内置 `builtin_pattern_hits`；验收显示 `mode=skill/builtin` | `ssq/scoring.py`、`verify_mass_acceptance.py`、`tests/test_scoring.py` |

### P2 工程与数据

| # | 改动 | 文件 |
|---|---|---|
| 7 | 期号 7 位/年份范围/序号/严格递增/重复校验；可选第 9 列 `date` 格式、年份一致、非递减校验 | `ssq/data.py`、`tests/test_data_validation.py` |
| 8 | README 路径示例（去掉 `/workspace/...`）、数据格式示例、默认值与命令同步；运行说明同步 | `README.md`、`运行说明.txt` |
| 9 | 未做合并/清理，建议见 §11 | — |

## 3. 测试命令与结果

### 3.1 单元测试

```bash
python3 -m unittest discover -s tests -v
```

结果：**42 项全部通过**。

| 文件 | 用例数 | 覆盖 |
|---|---:|---|
| `tests/test_probability.py` | 11 | 六奖级概率、期望、固定奖 |
| `tests/test_backtest.py` | 7 | 超几何、无泄漏、同注数、CSV |
| `tests/test_config_consistency.py` | 3 | 参数一致性、关键默认值、区间合法性 |
| `tests/test_data_validation.py` | 9 | 期号/日期/重复/顺序/范围 |
| `tests/test_quota_boundaries.py` | 7 | 冷池空、历史不足、0 注、非法区间 |
| `tests/test_scoring.py` | 5 | 内置连号/同尾/等差、mass 分量 |

### 3.2 回测

```bash
python3 backtest.py
```

结果：2058 期 / **6174 注** / 0 注期数 **0** / 运行期放宽 **0 期** /
接受率 0.5497；CSV 见 `backtest_out/backtest_periods.csv`、`backtest_summary.csv`。

### 3.3 A/B

```bash
python3 ab_backtest.py
```

4 个 seed（20241214 / 42 / 7 / 2026），每个方案 24696 注；结果见 §5，
CSV 见 `backtest_out/ab_summary.csv`，决策 `keep_B`。

### 3.4 参数扫描

```bash
python3 param_sweep.py
```

结果见 §6，CSV 见 `backtest_out/param_sweep.csv`。

### 3.5 基线回归

```bash
# 当前默认值 v3（区间口径）
python3 baseline/check_baseline.py --regen-legacy ./ssq_last_last.py \
    --baseline baseline/ssq_baseline_seed20241214_v3.json

# 旧实现 v1（历史对照）
python3 baseline/check_baseline.py --regen-legacy ssq_last_last_orig.py

# 硬 3/2/1 口径 v2（当前默认下不适用，预期失败）
python3 baseline/check_baseline.py --regen-legacy ./ssq_last_last.py \
    --baseline baseline/ssq_baseline_seed20241214_v2.json
```

结果：

- **v1：PASS**（旧实现未被破坏）；
- **v3：PASS**（合法空间 445,273、定向空间 822,426、快照 50,000 注唯一）；
- v2：**FAIL（预期）**。v2 的期望分布按硬 3/2/1 构建，当前默认是冷热区间，
  口径已变更；v2 文件保留，仅在手动锁回 3/2/1 时适用。

### 3.6 大众度验收

```bash
python3 verify_mass_acceptance.py
```

结果：**PASS**（7/7）。本环境无 `ssq-pattern-mining` 技能，显示
`mode=builtin（技能未加载，使用内置形态判定）`；生成均值 0.4292 vs
均匀基线 0.5237±0.0673（n=20000），**z=−44.40**；同 seed 可复现、异 seed 不同。

## 4. 回测前后对比

| 指标 | 第一轮（f8cea0c） | 本轮（区间配额） | 理论 |
|---|---:|---:|---:|
| 回测期数 | 2058 | 2058 | — |
| 总注数 | 6165 | **6174** | — |
| 0 注期数 | **3** | **0** | — |
| 红球平均命中 | 1.0899（z=−0.09） | 1.0889（z=−0.18） | 1.0909 |
| 蓝球命中率 | 6.5856%（z=+1.09） | 6.7055%（z=+1.48） | 6.2500% |
| 总中奖率 | 7.0397% | 7.2562% | 6.7095% |
| 四/五/六等奖 | 2 / 50 / 382 | 1 / 57 / 390 | 2.68 / 47.90 / 363.60 |
| 一/二/三等奖 | 0 / 0 / 0 | 0 / 0 / 0 | 0.0003 / 0.0052 / 0.0564 |

第一轮的 3 个 0 注期（2019117/2019118/2021028）在最近 8 期覆盖全部 33 个红球、
冷池为空；本轮区间方案允许冷 0，已正常生成 3 注。前后差异均在统计波动内。

## 5. 冷热配额 A/B（4 seed / 24696 注/方案）

| 指标 | A 硬 3/2/1 | B 区间 2-4/1-3/0-2 |
|---|---:|---:|
| 总中奖率 | 7.0457%（对理论 z=+2.11） | 6.9323%（对理论 z=+1.40） |
| 红球平均命中 | 1.0908 | 1.0898 |
| 蓝球命中率 | 6.5881% | 6.4221% |
| 冷热构成覆盖 / 熵 | 2 种 / 0.016 | **7 种 / 2.741** |
| 唯一红球组合率 | 98.2548% | 98.1819% |
| 期内平均 Jaccard 距离 | 0.1164 | 0.1101 |
| 运行期放宽期数 | 12 | 0 |

差异检验：总中奖率 B−A = −0.1134%，**z=−0.49**；红球命中 B−A z=−0.05。
中奖率差异不显著，且 A 本身高于理论 +2.11σ、B 为 +1.40σ。形态覆盖显著提升，
唯一组合率基本持平（−0.073pp），期内 Jaccard 小幅下降 0.0062。

**决策：保留区间方案 B。** 理由是中奖率/红球命中无显著差异，冷热覆盖 2→7 种，
多样性指标只有可忽略的 Jaccard 代价；该代价在报告中如实保留。

## 6. 参数扫描（2058 期，seed=20241214，最新一期全量枚举）

### 高频阈值（AC 上限固定 10）

| 阈值 | 高频集合 | 合法空间 | 接受率 | 总中奖率 |
|---:|---:|---:|---:|---:|
| 7 | 22.77 | 466,889 | 0.5732 | 7.2076% |
| 8 | 17.75 | 462,249 | 0.5698 | 7.1914% |
| **9** | **12.62** | **445,273** | **0.5497** | **7.2562%** |
| 10 | 8.10 | 375,968 | 0.4776 | 6.8675% |
| 11 | 4.72 | 270,919 | 0.3252 | 6.8513% |

阈值 7/8 时高频集合 18~23 个，几乎不产生过滤；10/11 时合法空间与接受率断崖。
9 是“过滤开始明显生效、空间尚未断崖”的拐点，保留 9。

### AC 上限（高频阈值固定 9）

| AC 上限 | 合法空间 | 接受率 | AC 覆盖 |
|---:|---:|---:|---:|
| 8 | 328,496 | 0.4047 | 3 |
| 9 | 397,503 | 0.4907 | 4 |
| **10** | **445,273** | **0.5497** | **5** |

上限 8/9 会排除 AC=10 这一最离散类别，与“只排扎堆号”的本意冲突；
10 的合法空间比 9 大 12.0%，保留 10。

## 7. 关键设计说明

### 7.1 配额抖动的“合法空间均匀”

区间内每个配额的组合数不同（例如热 4/温 2/冷 0 与热 2/温 2/冷 2 的数量差异很大）。
若对配额均匀抽样，最终号码分布会偏离“合法空间均匀”，v3 基线的分布检验会失败。
因此采样按 `C(热池,h)·C(温池,w)·C(冷池,c)` 加权，等价于在合法空间内均匀抽号；
这也是 v3 基线能通过的原因。

### 7.2 冷池为空的降级

- 默认区间 `min_cold=0`：冷池为空时 `c=0` 天然可行，不触发降级；
- 若用户锁死 3/2/1：`effective_hwc_config()` 找与 nominal 最接近的可行配额
  （如 3/3/0），把有效 HWC 边界收紧到该配额，并记录 `hwc_relaxed`；
- 因此不会出现“采样到了但 HWC 永远拒绝”的 0 注。

### 7.3 大众度打分独立化

- 有技能：`PATTERN_SKILL.analyze()`；
- 无技能：`builtin_pattern_hits()` 计算连号段、同尾组、等差三元组，
  对称项由 `mass_components` 直接计算；
- 验收输出明确标注 `mode=skill` 或 `mode=builtin`，不伪造技能结果；
- 内置模式的绝对分数与技能模式可能不同，但“显著低于随机合法注”的结论不变。

## 8. 风险与限制

1. **统计功效有限**：2058 期、每期 3 注，只能观测到五/六等奖级别；
   一~三等奖期望次数远小于 1，不能据此判断策略好坏。
2. **中奖率不可提升**：单注命中数恒为超几何分布（样本空间 17,721,088），
   任何冷热/高频/AC 硬校验都不改变中奖概率；回测只验证无泄漏、无偏。
3. **A/B 的 Jaccard 代价**：区间方案的期内平均 Jaccard 距离低 0.0062
   （0.1164→0.1101），唯一组合率低 0.073pp；已按“非显著、形态覆盖大幅提升”保留，
   若后续更看重期内分散度，可回退硬 3/2/1。
4. **基线口径变更**：v2 只适用于硬 3/2/1；当前默认必须用 v3。
   不要用 v2 判定新版本回归失败。
5. **大众度模式差异**：技能模式与内置模式的绝对分数不可直接比较；
   验收只比较同模式下的 z 值，报告已标注当前模式。
6. **蓝球遗漏过滤的潜在口径问题**：`generate()` 用 `valid_blues(cfg)` 构造蓝球候选时
   没有传入当期 `blue_miss`，若把 `blue_miss_min/max` 设为真实过滤值，
   回测路径与主程序 `check_blue` 可能不一致。当前默认两个参数恒真，不影响本轮结果，
   建议下一轮修复。
7. **日期校验范围**：当前 `draws.csv` 没有日期列，日期规则只在提供可选第 9 列 `date`
   时生效；没有伪造日期。
8. **未做合并/清理**：按要求不合并 main、不清理分支。

## 9. 分支、推送与合并建议

- 本轮代码提交：`389df80e2051537cb0bd4f946a140f38730b96ce`
  （分支 `trae/agent-b33e94a7ec37fe90`，基于 `f8cea0c`）；
- 测试报告提交位于代码提交之后（`git log` 最新一条）；
- 主分支 `main` 未改动；
- **实际推送核验（2026-12-15）**：
  - 本沙箱 `git push` 失败：`could not read Username for 'https://github.com'`
    （无 credential helper / SSH key）；
  - `git ls-remote --heads origin` 结果：
    `trae/agent-b33e94a7ec37fe90` 仍为 `f8cea0cc06dd848bd9e4b3ea88757f70cee5cc8c`，
    `main` 为 `78a6c7d299612116511d17647ec4fe8325e30e7a`；
  - 即：本地新提交尚未到远端，需由具备凭据的环境执行
    `git push origin trae/agent-b33e94a7ec37fe90`，推送后以
    `git ls-remote --heads origin` 复核 commit。
  - 远端分支名应为 `trae/agent-b33e94a7ec37fe90`。

合并建议（本轮不执行）：

1. 通过 PR 将该分支合并到 `main`，PR 描述附本报告与 `backtest_out/` 结果；
2. 合并前确认 CI/本地执行 42 项单测 + v3 基线 PASS + 大众度验收 PASS；
3. 保留 v1/v2 基线文件，v3 作为当前默认；可给 v3 基线打 tag；
4. 下一轮优先修蓝球遗漏过滤口径，再考虑给 `draws.csv` 增加日期列；
5. 分支清理等合并完成、确认远端已有 commit 后再做。

## 10. 复现命令汇总

```bash
python3 -m unittest discover -s tests -v
python3 backtest.py
python3 ab_backtest.py
python3 param_sweep.py
python3 baseline/check_baseline.py --regen-legacy ./ssq_last_last.py \
    --baseline baseline/ssq_baseline_seed20241214_v3.json
python3 baseline/check_baseline.py --regen-legacy ssq_last_last_orig.py
python3 verify_mass_acceptance.py
```
