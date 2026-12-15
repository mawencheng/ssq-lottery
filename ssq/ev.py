"""期望回报层：固定奖（三~六等奖）精确计算，浮动奖（一、二等奖）用历史均值估算。

所有金额单位：元。每注投注额 2 元。
浮动奖来源必须在输出里标注「估算」或「假设」，不得与事实混用。
"""
import csv
import os
from typing import Dict, List, Optional

from .probability import (FIXED_PRIZES, PRIZE_PROB, fixed_return_fraction,
                          total_win_fraction)

TICKET_COST = 2.0
DEFAULT_FALLBACK = {1: 5_000_000.0, 2: 150_000.0}


def load_prize_stats(path: Optional[str]) -> Dict[int, dict]:
    """读取 prizes.csv，统计各奖级单注奖金。

    只统计 prize>0 且 winners>0 的记录：奖金 0 表示该期该奖级无人中，
    不能当作“单注奖金”参与均值。
    """
    stats = {lv: {"n": 0, "mean": None, "min": None, "max": None} for lv in range(1, 7)}
    if not path or not os.path.exists(path):
        return stats
    vals = {lv: [] for lv in range(1, 7)}
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    lv = int(row["level"])
                    prize = int(row["prize"])
                    win = int(row["winners"])
                except (TypeError, ValueError, KeyError):
                    continue
                if lv in vals and prize > 0 and win > 0:
                    vals[lv].append(prize)
    except OSError:
        return stats
    for lv, v in vals.items():
        if v:
            stats[lv] = {"n": len(v), "mean": sum(v) / len(v),
                         "min": min(v), "max": max(v)}
    return stats


def floating_estimates(stats: Dict[int, dict],
                       fallback: Optional[Dict[int, float]] = None) -> Dict[int, dict]:
    """一、二等奖金额：有历史数据用均值（估算），否则用明确假设值。"""
    fb = dict(DEFAULT_FALLBACK)
    if fallback:
        fb.update(fallback)
    out = {}
    for lv in (1, 2):
        s = stats.get(lv) or {}
        if s.get("n"):
            out[lv] = {"amount": float(s["mean"]), "source": "estimate",
                       "label": f"估算（{s['n']} 期真实单注奖金均值）", "n": s["n"]}
        else:
            out[lv] = {"amount": float(fb[lv]), "source": "assume",
                       "label": "假设（无历史数据）", "n": 0}
    return out


def breakdown(floating: Dict[int, dict]) -> List[dict]:
    """逐奖级：概率、单注奖金、期望贡献、来源。"""
    rows = []
    for lv in range(1, 7):
        p = PRIZE_PROB[lv]
        if lv in FIXED_PRIZES:
            amt, src, label = float(FIXED_PRIZES[lv]), "fixed", "固定奖"
        else:
            amt = floating[lv]["amount"]
            src = floating[lv]["source"]
            label = floating[lv]["label"]
        rows.append({"level": lv, "prob": p, "amount": amt,
                     "contrib": float(p) * amt, "source": src, "label": label})
    return rows


def compute_ev(floating: Dict[int, dict]) -> dict:
    """固定奖精确 + 浮动奖估算，得到每注期望回报与期望亏损。"""
    fixed = fixed_return_fraction()
    floating_frac = sum(PRIZE_PROB[lv] * floating[lv]["amount"] for lv in (1, 2))
    ev = float(fixed) + float(floating_frac)
    return {
        "ticket_cost": TICKET_COST,
        "win_prob": float(total_win_fraction()),
        "fixed_return": float(fixed),
        "fixed_return_fraction": fixed,
        "floating_return": float(floating_frac),
        "ev": ev,
        "loss": TICKET_COST - ev,
        "return_rate": ev / TICKET_COST,
    }
