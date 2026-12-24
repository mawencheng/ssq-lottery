# -*- coding: utf-8 -*-
"""
双色球号码生成器（分层版）

本文件只保留三部分：
    1) 参数区（全部可调参数，写在这里即可）
    2) 兼容层（旧入口 generate_tickets 及读取参数区的适配器）
    3) 主程序（中文报表）

真正的算法按六层放在 ssq/ 包内：
    ssq/config.py       配置层（Config/Quota/校验）
    ssq/data.py         数据层（draws.csv 读取与校验）
    ssq/features.py     特征层（遗漏/冷热池/高频）
    ssq/metrics.py      指标层（AC/奇偶/三区/重号/连号/冷热构成）
    ssq/constraints.py  约束层（谓词 + 拒绝计数）
    ssq/sampler.py      采样层（配额/配额抖动/全局/枚举）
    ssq/scoring.py      打分层（大众度，软排序）
    ssq/generator.py    生成层（生成循环 + 软排序生成）
    ssq/backtest.py     回测层（超几何基线 + walk-forward + 随机基线 + CSV）
    ssq/report.py       报表层（启动自检 + 统计 + 大众度表）
"""
import os
import random
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ssq.config import (Config, ConfigError, Quota, freq_mean,  # noqa: E402
                        suggest_freq_threshold)
from ssq.data import DataError, load_draws_csv, validate_draws  # noqa: E402
from ssq.features import (build_blue_miss_map, build_red_miss_map,  # noqa: E402
                          build_profile, split_pools)
from ssq.metrics import (calc_ac_value, calc_odd_even,  # noqa: E402
                         count_consecutive_groups, count_repeat)
from ssq.metrics import count_hot_warm_cold as _count_hwc  # noqa: E402
from ssq.metrics import count_zone as _count_zone  # noqa: E402
from ssq.constraints import (Check, ConstraintContext, RejectCounter,  # noqa: E402
                             RED_CODES, build_red_predicates, check_red,
                             explain_red, valid_blues)
from ssq.sampler import (Exhausted, PoolShortage, QuotaInfeasible,  # noqa: E402
                         QuotaSampler, enumerate_space, resolve_quota)
from ssq.generator import (GenerationResult, NoValidBlue, build_context,  # noqa: E402
                           generate, generate_scored)
from ssq.scoring import (PATTERN_MODE, PATTERN_SKILL, mass_components,  # noqa: E402
                         mass_score, mass_baseline, pick_blue)
from ssq.report import (ConfigIssue, audit, mass_level, render_mass_table,  # noqa: E402
                        stat_recent_report)
from ssq.backtest import BacktestReport, PeriodResult, hypergeom_pmf, run_backtest  # noqa: E402


# ====================== 一、历史开奖数据区（外置到 draws.csv） ======================
# 数据文件：draws.csv（与本文件同目录，可用环境变量 SSQ_DRAWS 覆盖路径）
# 列：period,red1,red2,red3,red4,red5,red6,blue；首行表头；旧期在前，最新一期追加到末尾
DRAWS_FILE = os.environ.get("SSQ_DRAWS") or os.path.join(_HERE, "draws.csv")
PRIZES_FILE = os.path.join(_HERE, "prizes.csv")


def auto_update(enabled: bool = True, updater=None, draws_file=None, prizes_file=None) -> dict:
    """生成前自动增量更新；失败只警告并回退旧数据，绝不抛异常。

    updater(draws_path, prizes_path) -> 新增期数；默认复用 fetch_draws.update_incremental。
    """
    if not enabled:
        return {"ok": True, "updated": False, "added": 0, "message": "未开启"}
    draws_path = draws_file or DRAWS_FILE
    prizes_path = prizes_file or PRIZES_FILE
    if updater is None:
        try:
            from fetch_draws import update_incremental as updater  # 复用同一套接口解析
        except Exception as exc:  # noqa: BLE001
            print(f"\n⚠️ 自动更新不可用（{type(exc).__name__}: {exc}）→ 继续用现有数据生成",
                  file=sys.stderr)
            return {"ok": False, "updated": False, "added": 0, "message": str(exc)}
    try:
        added = int(updater(draws_path, prizes_path) or 0)
    except Exception as exc:  # noqa: BLE001  网络/接口/校验/权限失败一律回退
        print(f"\n⚠️ 自动更新失败（{type(exc).__name__}: {exc}）→ 已回退到现有 "
              f"{os.path.basename(draws_path)} 继续生成", file=sys.stderr)
        return {"ok": False, "updated": False, "added": 0, "message": str(exc)}
    if added <= 0:
        print("✅ 自动更新：数据已是最新，继续生成")
        return {"ok": True, "updated": False, "added": 0, "message": "已是最新"}
    print(f"✅ 自动更新：新增 {added} 期，已重新加载数据")
    return {"ok": True, "updated": True, "added": added, "message": f"新增 {added} 期"}


def reload_history(path=None):
    """重新读取 draws.csv（自动更新后必须调用，避免继续用 import 时的旧数据）。"""
    global history_draws
    history_draws = load_draws_csv(path or DRAWS_FILE)
    return history_draws


# 主程序入口：只有直接运行时才在“读取历史”之前尝试自动更新
if __name__ == "__main__" and "--auto-update" in sys.argv[1:]:
    _auto_res = auto_update(True)
    if _auto_res["updated"]:
        pass                        # 下面紧接着会读取最新 draws.csv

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
# 边界依据：全量 2101 期（2013–2026）奇偶比只出现 1:5~5:1，0:6 / 6:0 从未出现；
#           1–5 覆盖 97.96% 历史期，仍排除“全奇/全偶”这类极端形态。
#           复核频率：每年或每 300 期复核一次。
min_odd: int = 1        # 6个红球里最少几个奇数
max_odd: int = 5        # 最多几个奇数
min_even: int = 1       # 最少几个偶数
max_even: int = 5       # 最多几个偶数

# -------- 红球三区 --------
zone1_range = (1, 11)   # 一区范围
zone2_range = (12, 22)  # 二区范围
zone3_range = (23, 33)  # 三区范围
min_zone_cnt: int = 0   # 每个区最少出号数；0=允许某区一个都不出
max_zone_cnt: int = 5   # 每个区最多出号数（D1：4→5，允许 5-1-0 这类极端分布）

# -------- 上期重号 --------
min_repeat: int = 0     # 与上期红球重复的最少个数
max_repeat: int = 3     # 与上期红球重复的最多个数（D1：2→3）

# -------- 连号 --------
# 边界依据：全量 2101 期；连号组数最多 3 组、最长 3 连（3 连及以上历史占比 <2%，
#           且 4 连及以上从未出现）；(组数,最长) <= (3,3) 覆盖 98.93% 历史期。
#           复核频率：每年或每 300 期复核一次。
allow_consecutive: bool = True  # 是否允许连号；False=完全禁止任何连号
max_consec_group: int = 3       # 最多几组连号；05-06算1组
max_consec_len: int = 3         # 最长连号长度；3=允许三连，禁止四连及以上

# -------- 和值 --------
# 边界依据：全量 2101 期和值分位 2.5%/50%/97.5% = 59/101/141，最大 172；
#           40–150 覆盖 99.4% 历史期，仅排除极端小和值/大和值。
#           43 期窗口的最大和值只有 141，不能用来定硬边界，故用全量。
#           复核频率：每年或每 300 期复核一次。
min_sum: int = 40       # 6个红球和值下限
max_sum: int = 150      # 和值上限

# -------- AC值（号码离散度，带开关） --------
enable_ac_filter: bool = True  # True=开启AC过滤；False=不算AC、不校验
ac_min: int = 5                 # AC允许下限（D1：6→5；AC=5 占历史 9.6%，AC<5 才属扎堆）
ac_max: int = 10                # AC允许上限；注释本意是“只排除扎堆号（低AC）”，故上限放到 10（AC 的理论最大值）
                                # 注：ac_max=9 会连最离散的 AC=10（85,308注=7.70%）一起排除，与注释本意冲突；
                                #     新版默认 10，只排 AC<6 的扎堆注。代价：合法空间 +12.0%。

# -------- 红球冷热遗漏（校验层：生成完一注必须满足，否则丢弃） --------
# 边界依据：冷热池仍用最近 43 期（与报表窗口一致，不影响历史分布口径）；
#           允许区间参考 300 期与全量 2101 期复核结果：热 1–6 / 温 0–4 / 冷 0–3
#           覆盖 98.6% 的走查期（43 期口径）。
#           复核频率：每季度复核一次，且当区间覆盖率跌破 90% 时才调整。
hot_threshold: int = 3          # 遗漏<=3 算热号（上期刚出的遗漏为0）
warm_threshold: int = 8         # 3<遗漏<=8 算温号；>8 算冷号
min_hot: int = 1                # 一注红球最少热号个数（区间下限）
max_hot: int = 6                # 一注红球最多热号个数（区间上限）
min_warm: int = 0               # 一注红球最少温号个数
max_warm: int = 4               # 一注红球最多温号个数
min_cold: int = 0               # 一注红球最少冷号个数；0=允许全热/全温（冷池为空时自动可行）
max_cold: int = 3               # 一注红球最多冷号个数
                                # 注：区间不锁死时，采样层按“配额抖动”在区间内逐注抽配额；
                                #     A/B 回测（4 seed / 24696 注）显示中奖率无显著差异，
                                #     冷热构成覆盖随区间放宽从 2 种升到 8 种，故保留区间方案。
min_single_miss: int = 0        # 单个号码允许的最小遗漏
max_single_miss: int = miss_cap # 单个号码允许的最大遗漏
                                # 注：遗漏值本身已按 miss_cap 封顶，因此“<=miss_cap”恒真、永不产生过滤；
                                #     该恒真条件由启动自检报 DEAD_FILTER。想让它真正生效就填具体值（如 12）。

# -------- 近N期高频红球（两套选法 + 开关） --------
enable_recent_high_freq: bool = True   # True=硬校验；False=只打印集合，不参与过滤
high_freq_mode = "threshold"            # "threshold"=按次数阈值；"topK"=按次数排名取前K个
recent_high_freq_threshold = 9          # 阈值模式：取近N期出现次数 >= 该值的号
                                        # 与 suggest_freq_threshold(43)=9 完全一致（旧默认 7 低于均值7.82，区分度弱）
                                        # 代价：高频集合 24→12 个，合法空间 −4.4%，接受率 0.501→0.479
recent_high_freq_top_k = 10             # topK模式：取次数最多的前K个（建议8~12，集合大小稳定）
min_need_high_freq_num = 1              # 每注红球至少包含几个高频号；设2以上会明显变严

# -------- 冷热池定向采样（采样层：尽量按配额取号，失败自动降级） --------
enable_hotpool_sample: bool = True     # True=从热/温/冷三个池子按配额抽号；False=全局随机
sample_take_hot = 3                     # nominal 热池配额（区间抖动时的基准，不必等于 min/max）
sample_take_warm = 2                    # nominal 温池配额
sample_take_cold = 1                    # nominal 冷池配额
# 注意：三者之和必须=6，且必须落在 min_/max_ 区间内，否则抛 ConfigError。
#       区间放宽时采样层按组合数加权抖动；冷池为空等不可行场景会运行期放宽配额。

# -------- 蓝球（1~16） --------
blue_min: int = 1
blue_max: int = 16
blue_parity_rule = "不限"       # "不限"/"奇"/"偶"
blue_size_rule = "不限"         # "不限"/"小"(1-8)/"大"(9-16)
blue_miss_min: int = 0          # 蓝球允许最小遗漏
blue_miss_max: int = window_period  # 蓝球允许最大遗漏（= 遗漏窗口 43）
                                # 注：蓝球遗漏同样按 miss_cap 封顶，“<=43”恒真、永不产生过滤；
                                #     启动自检报 DEAD_FILTER。想真正生效就填具体值（如 25）。

# -------- 生成控制 --------
generate_count: int = 2         # 生成多少注
max_try_times: int = 10000     # 最大尝试次数，防死循环（是“尝试预算”，与成功注数分开计量）
enable_dedupe: bool = True     # True=对红球组合去重（同一注不重复出现）；False=保留重复（旧行为）
                               # 代价：需要更多尝试次数才能凑满目标注数；上限=合法空间大小

# -------- 注间分散度（默认关闭，保持旧行为） --------
ticket_overlap_max = None      # 任意两注红球最多重合几个；1=最多重 1 个；None=不限制
                               # 开启后每注生成时与已收注比较，超限就重试；
                               # 连续失败达预算（max(20,10*k) 次）会自动降级，避免凑不满注数
unique_blue: bool = False      # True=各注蓝球互不相同；可选蓝球少于注数时自动关闭

# -------- 历史完整组合排除（默认关闭；只排 6+1，不排红同蓝不同） --------
exclude_history_full: bool = True   # True=不生成与历史中奖号码「完全 6+1 相同」的注
                                    # 注意：这是产品约束（避免与历史号码雷同），
                                    #      只排除完整 6+1；红球相同、蓝球不同照常允许；
                                    #      不改变单注中奖概率，不宣称提高中奖率

# -------- 复式（默认不生成；红>6 或 蓝>1 才算复式） --------
compound_red: int = 0          # 复式红球个数 6–20；0=不复式（6+1 视为单式）
compound_blue: int = 0         # 复式蓝球个数 1–16；0=不复式
compound_count: int = 1        # 复式张数
compound_mode = "best"         # "best"=D1 通过率最高；"strict"=底层每注都必须过 D1
                               # 展开注数=C(红,6)*蓝，>100 注报错；strict 仅允许 ≤50 注

# -------- 大众度模块（只降低分奖风险，不提高中奖率） --------
enable_mass_module: bool = True    # True=按大众度加权抽号（偏向冷门组合）；False=纯随机
mass_candidate_pool: int = 2000    # 候选池大小：先攒这么多合法注，再按大众度加权无放回抽
mass_weight: float = 2.0           # 大众度惩罚强度：越大越偏向冷门组合；=0 等价于均匀随机
mass_baseline_samples: int = 5000  # 报表中“均匀随机合法注”对照的抽样次数
mass_seed = None                   # 大众度路径随机种子：None=每次不同；填整数=可复现
# =============================================================================


# ====================== 三、兼容层：全局参数适配器 ======================
def config_from_globals() -> Config:
    """把参数区读成 Config（唯一入口，避免各处各写一份）。"""
    return Config(
        window_period=window_period, miss_cap=miss_cap, recent_window=show_recent_cnt,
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
        min_hot=min_hot, max_hot=max_hot, min_warm=min_warm, max_warm=max_warm,
        min_cold=min_cold, max_cold=max_cold,
        min_single_miss=min_single_miss, max_single_miss=max_single_miss,
        enable_recent_high_freq=enable_recent_high_freq, high_freq_mode=high_freq_mode,
        recent_high_freq_threshold=recent_high_freq_threshold,
        recent_high_freq_top_k=recent_high_freq_top_k,
        min_need_high_freq_num=min_need_high_freq_num,
        blue_min=blue_min, blue_max=blue_max,
        blue_parity_rule=blue_parity_rule, blue_size_rule=blue_size_rule,
        blue_miss_min=blue_miss_min, blue_miss_max=blue_miss_max,
        generate_count=generate_count, max_try_times=max_try_times,
        dedupe=bool(enable_dedupe),
        ticket_overlap_max=ticket_overlap_max, unique_blue=bool(unique_blue),
        exclude_history_full=bool(exclude_history_full),
        compound_red=compound_red, compound_blue=compound_blue,
        compound_count=compound_count, compound_mode=compound_mode,
    ).resolve()


def split_hot_warm_cold_pool(miss_map):
    """按参数区阈值拆 热/温/冷 三池（返回 list，与旧版一致）。"""
    h, w, c = split_pools(miss_map, hot_threshold=hot_threshold,
                          warm_threshold=warm_threshold)
    return list(h), list(w), list(c)


def count_zone(nums):
    return _count_zone(nums, (zone1_range, zone2_range, zone3_range))


def count_hot_warm_cold(nums, miss):
    return _count_hwc(nums, miss, hot_threshold, warm_threshold)


def get_recent_high_freq_set(draw_list, recent_n, freq_thresh, mode="threshold", top_k=10):
    """取近N期高频红球集合（threshold 按次数阈值；topK 取前 K 个）。"""
    take = draw_list[-recent_n:] if len(draw_list) >= recent_n else draw_list
    cnt = defaultdict(int)
    for draw in take:
        for r in draw[0]:
            cnt[r] += 1
    sort_items = sorted(cnt.items(), key=lambda x: (-x[1], x[0]))
    if mode == "topK":
        return {num for num, _ in sort_items[:top_k]}
    return {num for num, c in cnt.items() if c >= freq_thresh}


def check_blue(blue_val, blue_miss):
    """蓝球校验：遗漏范围 + 奇偶 + 大小。"""
    hi = blue_miss_max
    if hi is None or hi >= miss_cap:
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


# ---------- 旧接口：红球整体校验 ----------
_GATE_CACHE = {"sig": None, "cfg": None, "preds": None}


def _gate_signature():
    return (min_odd, max_odd, min_even, max_even,
            min_zone_cnt, max_zone_cnt, min_repeat, max_repeat,
            allow_consecutive, max_consec_group, max_consec_len,
            min_sum, max_sum, enable_ac_filter, ac_min, ac_max,
            min_single_miss, max_single_miss, miss_cap,
            hot_threshold, warm_threshold,
            min_hot, max_hot, min_warm, max_warm, min_cold, max_cold,
            enable_recent_high_freq, min_need_high_freq_num)


def check_one_ticket_red(red, miss_map, last_red, high_freq_set):
    """红球全套校验：任一条件不满足即返回 False（签名与语义保持旧版）。"""
    sig = _gate_signature()
    if _GATE_CACHE["sig"] != sig:
        cfg = config_from_globals()
        _GATE_CACHE["sig"] = sig
        _GATE_CACHE["cfg"] = cfg
        _GATE_CACHE["preds"] = build_red_predicates(cfg)
    ctx = ConstraintContext(miss=miss_map,
                            last_red=tuple(sorted(int(v) for v in last_red)),
                            cfg=_GATE_CACHE["cfg"],
                            high_freq=frozenset(int(v) for v in high_freq_set))
    return check_red(red, ctx, _GATE_CACHE["preds"]) is None


def _resolve_quota_sample(rng=None, pool_sizes=None):
    """把参数区配额解析为本次要抽的 (热,温,冷)；区间放宽时启用配额抖动。

    实现已收敛到 ssq.sampler.resolve_quota，旧入口只做参数区适配。
    """
    return resolve_quota(config_from_globals(), rng, pool_sizes)


def try_sample_from_pool(hot_pool, warm_pool, cold_pool):
    """按配额从三个池取号；配额写错抛 ConfigError，池不足抛 PoolShortage。"""
    qh, qw, qc = _resolve_quota_sample(
        pool_sizes=(len(hot_pool), len(warm_pool), len(cold_pool)))
    if len(hot_pool) < qh:
        raise PoolShortage("hot", qh, len(hot_pool))
    if len(warm_pool) < qw:
        raise PoolShortage("warm", qw, len(warm_pool))
    if len(cold_pool) < qc:
        raise PoolShortage("cold", qc, len(cold_pool))
    return (random.sample(hot_pool, qh) + random.sample(warm_pool, qw)
            + random.sample(cold_pool, qc))


def generate_tickets(red_miss, blue_miss, last_red, high_freq_set):
    """主生成循环：采样 -> 红球校验 -> 蓝球校验 -> 收号（旧入口，签名/返回不变）。

    generate_count / max_try_times / check_one_ticket_red 均在“调用时”按全局名解析，
    便于外部检查器注入计数包装。
    """
    res = []
    try_cnt = 0
    fallback_cnt = 0
    dup_cnt = 0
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
                raise
            except (PoolShortage, QuotaInfeasible):
                red = None
            if red is None:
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


def generate_tickets_scored(red_miss, blue_miss, last_red, high_freq_set, *,
                            pool_size=None, seed=None, weight=None):
    """第二阶段入口：合法候选池内按大众度软加权抽号（不做硬过滤）。"""
    pool_size = int(mass_candidate_pool if pool_size is None else pool_size)
    lam = float(mass_weight if weight is None else weight)
    rng = random.Random(seed if seed is not None else mass_seed)
    hot_pool, warm_pool, cold_pool = split_hot_warm_cold_pool(red_miss)
    blues = [b for b in range(blue_min, blue_max + 1) if check_blue(b, blue_miss)]
    if not blues:
        print("\n⚠️ 蓝球过滤条件过严：1~16 没有一个蓝球符合，请放宽 blue_* 参数！")
        return []
    caps = (len(hot_pool), len(warm_pool), len(cold_pool))
    pool_ok = True
    if enable_hotpool_sample:
        try:
            _resolve_quota_sample(rng, caps)
        except QuotaInfeasible:
            pool_ok = False
            print(f"\n💡提示：冷热池定向采样条件不足（热{len(hot_pool)}/温{len(warm_pool)}/"
                  f"冷{len(cold_pool)}），本次已自动降级为【全局随机采样】")

    def draw_red():
        if enable_hotpool_sample and pool_ok:
            qh, qw, qc = _resolve_quota_sample(rng, caps)
            return (rng.sample(hot_pool, qh) + rng.sample(warm_pool, qw)
                    + rng.sample(cold_pool, qc))
        return rng.sample(range(1, 34), 6)

    def accept(red):
        return check_one_ticket_red(list(red), red_miss, last_red, high_freq_set)

    return generate_scored(rng, draw_red, blues, k=generate_count, pool_size=pool_size,
                           lam=lam, accept=accept, mass_fn=mass_score,
                           blue_picker=lambda r, bs: pick_blue(r, bs, lam),
                           max_attempts=max(20000, pool_size * 40))


# ====================== 四、主程序 ======================
def main() -> None:
    red_miss_map = build_red_miss_map(history_draws, window_period, miss_cap)
    blue_miss_map = build_blue_miss_map(history_draws, window_period, miss_cap)
    last_red = list(history_draws[-1][0])
    last_blue = history_draws[-1][1]
    high_freq_number_set = get_recent_high_freq_set(
        history_draws, show_recent_cnt, recent_high_freq_threshold,
        mode=high_freq_mode, top_k=recent_high_freq_top_k)
    hot_p, warm_p, cold_p = split_hot_warm_cold_pool(red_miss_map)

    print("=" * 92)
    print(f"双色球｜遗漏窗口{window_period}期｜报表窗口{show_recent_cnt}期")
    print(f"AC过滤:{'开启' if enable_ac_filter else '关闭'}｜"
          f"高频硬校验:{'开启' if enable_recent_high_freq else '关闭'}｜"
          f"冷热池定向采样:{'开启' if enable_hotpool_sample else '关闭'}")
    print(f"热池({len(hot_p)}个，遗漏≤{hot_threshold}): {hot_p}")
    print(f"温池({len(warm_p)}个，{hot_threshold}<遗漏≤{warm_threshold}): {warm_p}")
    print(f"冷池({len(cold_p)}个，遗漏>{warm_threshold}): {cold_p}")

    cfg_run = config_from_globals()
    ctx_run = build_context(history_draws, cfg_run)
    issues = audit(cfg_run, ctx_run)
    if issues:
        print("\n[启动自检]")
        for it in issues:
            print(f"  - [{it.code}] {it.message}")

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
    last_mass, _last_mass_reasons = mass_score(last_red, last_blue)
    print(f"上期开奖红球：{sorted(last_red)}，蓝球：{last_blue:02d}，和值{sum(last_red)}"
          f"｜AC:{calc_ac_value(last_red)}｜大众度：{last_mass:.3f}({mass_level(last_mass)})")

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

    if scored:
        print(render_mass_table(scored))
        mats = [s for _r, _b, s, _rs in scored]
        gen_mean = sum(mats) / len(mats)
        bmean, bsd, bn = mass_baseline(cfg_run, ctx_run, n=mass_baseline_samples, seed=20241214)
        z = (gen_mean - bmean) / (bsd / (len(mats) ** 0.5)) if bsd > 0 else 0.0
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
