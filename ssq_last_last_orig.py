import random
from typing import List, Tuple, Dict, Set, Optional
from collections import defaultdict

# ====================== 一、历史开奖数据区（每期只需追加一行） ======================
# 格式：((红球1,红球2,...,红球6), 蓝球)，红球顺序随意，代码内部自动排序
# 旧期放前面，【最新一期追加到列表末尾】，不要插到中间
# 建议：至少保存30期以上，遗漏统计才准确；旧数据不要删
history_draws = [
    ((5,6,8,9,24,25),12),

    ((3,4,10,13,16,25),9),
    ((4,11,20,27,28,30),15),
    ((11,12,13,19,20,31),3),
    ((2,4,13,14,15,30),8),
    ((6,11,13,14,22,30),14),
    ((1,5,9,17,24,33),4),
    ((6,11,13,14,20,28),16),
    ((9,12,15,26,30,33),6),
    ((2,5,16,19,26,32),14),
    ((6,7,14,22,31,32),5),

    ((1,4,11,12,17,29),11),
    ((3,4,20,24,29,30),11),
    ((7,18,23,24,29,31),10),
    ((4,13,14,18,22,24),3),
    ((10,19,24,27,28,33),12),
    ((4,11,14,22,26,27),4),
    ((5, 21, 22, 23, 28, 31), 14),
    ((12, 22, 23, 25, 27, 30), 4),
    ((13, 14, 16, 18, 20, 31), 3),
    ((2, 7, 20, 24, 26, 30), 2),

    ((1, 2, 4, 17, 19, 30), 9),
    ((4, 5, 20, 21, 26, 30), 12),
    ((3, 11, 17, 22, 23, 29), 9),
    ((4, 6, 10, 15, 26, 27), 11),
    ((9, 10, 13, 22, 29, 32), 12),
    ((13, 14, 19, 25, 29, 32), 12),
    ((5, 6, 10, 25, 27, 30), 11),
    ((3, 9, 16, 20, 25, 30), 5),
    ((1, 2, 6, 16, 20, 28), 2),
    ((1, 10, 19, 26, 31, 33), 15),

    ((5, 9, 13, 17, 18, 21), 11),
    ((7, 10, 11, 14, 21, 26), 13),
    ((4, 5, 10, 17, 21, 32), 8),
    ((2, 10, 16, 22, 26, 30), 8),
    ((9, 11, 22, 27, 30, 33), 5),
    ((2, 7, 9, 12, 18, 29), 12),
    ((2, 14, 19, 21, 24, 27), 10),
    ((2, 8, 15, 16, 23, 32), 3),
    ((1, 6, 7, 10, 12, 18), 2),
    ((10, 15, 20, 28, 32, 33), 1),

    ((1, 3, 5, 15, 21, 22), 8),
    ((7, 15, 17, 21, 27, 30), 14)
    # ((3,9,16,20,25,30),5),   #示例，新期往末尾追加
]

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

# -------- 近N期高频红球（两套选法 + 开关） --------
enable_recent_high_freq: bool = True   # True=硬校验；False=只打印集合，不参与过滤
high_freq_mode = "threshold"            # "threshold"=按次数阈值；"topK"=按次数排名取前K个
recent_high_freq_threshold = 7          # 阈值模式：31期每号均值5.64次，取7才有区分度(约8-11个号)
recent_high_freq_top_k = 10             # topK模式：取次数最多的前K个（建议8~12，集合大小稳定）
min_need_high_freq_num = 1              # 每注红球至少包含几个高频号；设2以上会明显变严

# -------- 冷热池定向采样（采样层：尽量按配额取号，失败自动降级） --------
enable_hotpool_sample: bool = True     # True=从热/温/冷三个池子按配额抽号；False=全局随机
sample_take_hot = 3                     # 从热池抽几个（与校验层 3热 对齐）
sample_take_warm = 2                    # 从温池抽几个（与校验层 2温 对齐）
sample_take_cold = 1                    # 从冷池抽几个（与校验层 1冷 对齐）
# 注意：三者之和必须=6；若某池号码不足配额，本次定向采样放弃，自动降级全局随机

# -------- 蓝球（1~16） --------
blue_min: int = 1
blue_max: int = 16
blue_parity_rule = "不限"       # "不限"/"奇"/"偶"
blue_size_rule = "不限"         # "不限"/"小"(1-8)/"大"(9-16)
blue_miss_min: int = 0          # 蓝球允许最小遗漏
blue_miss_max: int = window_period  # 蓝球允许最大遗漏

# -------- 生成控制 --------
generate_count: int = 3         # 生成多少注
max_try_times: int = 10000     # 最大尝试次数，防死循环
# =============================================================================


# ====================== 三、遗漏计算 ======================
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


# ====================== 四、指标计算 ======================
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


# ====================== 五、近N期统计（高频号 / 报表） ======================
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


# ====================== 六、校验 ======================
def check_one_ticket_red(red: List[int], miss_map: Dict[int, int],
                         last_red: List[int], high_freq_set: Set[int]) -> bool:
    """红球全套校验：任一条件不满足即返回False"""
    red_sorted = sorted(red)

    odd, even = calc_odd_even(red_sorted)
    if not (min_odd <= odd <= max_odd and min_even <= even <= max_even):
        return False

    z1, z2, z3 = count_zone(red_sorted)
    if not (min_zone_cnt <= z1 <= max_zone_cnt and
            min_zone_cnt <= z2 <= max_zone_cnt and
            min_zone_cnt <= z3 <= max_zone_cnt):
        return False

    if not (min_repeat <= count_repeat(red_sorted, last_red) <= max_repeat):
        return False

    cg, cl = count_consecutive_groups(red_sorted)
    if not allow_consecutive and cg > 0:
        return False
    if cg > max_consec_group or cl > max_consec_len:
        return False

    if not (min_sum <= sum(red_sorted) <= max_sum):
        return False

    if enable_ac_filter:
        if not (ac_min <= calc_ac_value(red_sorted) <= ac_max):
            return False

    for num in red_sorted:
        if not (min_single_miss <= miss_map[num] <= max_single_miss):
            return False

    h, w, c = count_hot_warm_cold(red_sorted, miss_map)
    if not (min_hot <= h <= max_hot and min_warm <= w <= max_warm and min_cold <= c <= max_cold):
        return False

    if enable_recent_high_freq:
        hit = sum(1 for x in red_sorted if x in high_freq_set)
        if hit < min_need_high_freq_num:
            return False
    return True


def check_blue(blue_val: int, blue_miss: Dict[int, int]) -> bool:
    """蓝球校验：遗漏范围 + 奇偶 + 大小"""
    if not (blue_miss_min <= blue_miss[blue_val] <= blue_miss_max):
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


# ====================== 七、采样与生成 ======================
def try_sample_from_pool(hot_pool: List[int], warm_pool: List[int],
                         cold_pool: List[int]) -> Optional[List[int]]:
    """
    冷热池定向采样：按配额从三个池子分别取号
    配额和≠6 或 某池数量不足 → 返回 None，由上层降级为全局随机
    """
    if sample_take_hot + sample_take_warm + sample_take_cold != 6:
        return None
    if len(hot_pool) < sample_take_hot:
        return None
    if len(warm_pool) < sample_take_warm:
        return None
    if len(cold_pool) < sample_take_cold:
        return None
    return (random.sample(hot_pool, sample_take_hot)
            + random.sample(warm_pool, sample_take_warm)
            + random.sample(cold_pool, sample_take_cold))


def generate_tickets(red_miss: Dict[int, int], blue_miss: Dict[int, int],
                     last_red: List[int], high_freq_set: Set[int]):
    """主生成循环：采样 -> 红球校验 -> 蓝球校验 -> 收号"""
    res = []
    try_cnt = 0
    fallback_cnt = 0  # 定向采样降级次数

    hot_pool, warm_pool, cold_pool = split_hot_warm_cold_pool(red_miss)
    valid_blues = [b for b in range(blue_min, blue_max + 1) if check_blue(b, blue_miss)]

    if not valid_blues:
        print("\n⚠️ 蓝球过滤条件过严：1~16 没有一个蓝球符合，请放宽 blue_* 参数！")
        return res

    while len(res) < generate_count and try_cnt < max_try_times:
        red = None
        if enable_hotpool_sample:
            red = try_sample_from_pool(hot_pool, warm_pool, cold_pool)
            if red is None:  # 池子不够 -> 软降级，退回全局随机
                red = random.sample(range(1, 34), 6)
                fallback_cnt += 1
        else:
            red = random.sample(range(1, 34), 6)

        if check_one_ticket_red(red, red_miss, last_red, high_freq_set):
            res.append((sorted(red), random.choice(valid_blues)))
        try_cnt += 1

    if fallback_cnt:
        print(f"\n💡提示：冷热池定向采样条件不足，有 {fallback_cnt} 次已自动降级为【全局随机采样】")
    if try_cnt >= max_try_times and len(res) < generate_count:
        print(f"\n⚠️ 警告：尝试{max_try_times}次仅找到 {len(res)} 组，条件过严！"
              f"建议先关 enable_ac_filter / enable_recent_high_freq / enable_hotpool_sample，再放宽冷热区间。")
    return res


# ====================== 八、主程序 ======================
if __name__ == "__main__":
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

    print("\n⚠️ 提醒：本程序仅历史统计娱乐，开奖完全随机，不提高中奖概率，理性小额娱乐！")
