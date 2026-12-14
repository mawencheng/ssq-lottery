"""指标层：AC / 奇偶 / 三区 / 重号 / 连号 / 冷热构成。纯函数。"""
from typing import Dict, List, Sequence, Tuple

DEFAULT_ZONES = ((1, 11), (12, 22), (23, 33))


def calc_ac_value(nums: Sequence[int]) -> int:
    """AC 值 = 两两差值去重后的数量 - 5。"""
    s = sorted(nums)
    diff_set = set()
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            diff_set.add(s[j] - s[i])
    return len(diff_set) - 5


def calc_odd_even(nums: Sequence[int]) -> Tuple[int, int]:
    odd = sum(1 for x in nums if x % 2 == 1)
    return odd, len(nums) - odd


def count_zone(nums: Sequence[int], zones: Sequence[Tuple[int, int]] = DEFAULT_ZONES) -> Tuple[int, ...]:
    """返回各区间出号数。"""
    return tuple(sum(1 for x in nums if lo <= x <= hi) for lo, hi in zones)


def count_repeat(nums: Sequence[int], last: Sequence[int]) -> int:
    return len(set(nums) & set(last))


def count_consecutive_groups(nums: Sequence[int]) -> Tuple[int, int]:
    """返回 (连号组数, 最长连号长度)。"""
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


def count_hot_warm_cold(nums: Sequence[int], miss: Dict[int, int],
                        hot_threshold: int = 3, warm_threshold: int = 8) -> Tuple[int, int, int]:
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
