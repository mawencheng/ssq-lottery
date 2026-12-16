"""打分（大众度）层：把“这一注被别人同时选中的倾向”量化到 0~1。

形态判定复用已绑定的 ssq-pattern-mining 技能（scripts/patterns.py），
本层不重复实现同尾/连号/等差/位序互换等判定。
"""
import importlib
import math
import os
import random
import sys
from typing import Dict, List, Mapping, Sequence, Tuple

from .config import Config
from .constraints import ConstraintContext, build_red_predicates, check_red, valid_blues


def load_pattern_skill():
    """定位并导入 ssq-pattern-mining 的 patterns 模块；失败返回 None。"""
    roots = [
        os.environ.get("SSQ_PATTERN_SKILL", ""),
        "/data/user/skills/ssq-pattern-mining/scripts",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "skills", "ssq-pattern-mining", "scripts"),
    ]
    for root in roots:
        if root and os.path.isdir(root) and root not in sys.path:
            sys.path.append(root)
    try:
        return importlib.import_module("patterns")
    except Exception:
        return None


PATTERN_SKILL = load_pattern_skill()
PATTERN_MODE = "skill" if PATTERN_SKILL is not None else "builtin"


def builtin_pattern_hits(red: Sequence[int]) -> List[dict]:
    """技能不可用时的内置形态判定（与 mass_components 需要的字段对齐）。

    只覆盖打分用到的四类：连号、同尾、等差、对称（对称由 mass_components 直接算）。
    结果不依赖外部技能，保证 z 值可在任何环境复现。
    """
    b = sorted(int(x) for x in red)
    hits: List[dict] = []
    # 连号：每个长度 >=2 的连续段
    run = [b[0]] if b else []
    for x in b[1:]:
        if x == run[-1] + 1:
            run.append(x)
        else:
            if len(run) >= 2:
                hits.append({"family": "consecutive", "params": {"length": len(run)}})
            run = [x]
    if len(run) >= 2:
        hits.append({"family": "consecutive", "params": {"length": len(run)}})
    # 同尾：个位相同的号成组，pairs=C(k,2)
    tails: Dict[int, List[int]] = {}
    for x in b:
        tails.setdefault(x % 10, []).append(x)
    for group in tails.values():
        if len(group) >= 2:
            hits.append({"family": "tail_group",
                         "params": {"pairs": len(group) * (len(group) - 1) // 2,
                                    "size": len(group)}})
    # 等差三元组（d>=1；打分只统计 d>=2）
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            for k in range(j + 1, len(b)):
                d = b[j] - b[i]
                if d >= 1 and b[k] - b[j] == d:
                    hits.append({"family": "ap3", "params": {"d": d,
                                                             "triple": (b[i], b[j], b[k])}})
    return hits


def pattern_hits(red: Sequence[int]) -> List[dict]:
    """优先复用团队形态技能；技能不可用时走内置实现（不伪造、不静默归零）。"""
    if PATTERN_SKILL is not None:
        return PATTERN_SKILL.analyze(list(red))["hits"]
    return builtin_pattern_hits(red)


MASS_WEIGHTS = {
    "birth31": 0.20, "birth12": 0.15, "small": 0.14,
    "consec": 0.12, "tail": 0.10, "ap": 0.06, "sym": 0.07,
    "sum_mid": 0.12, "blue_small": 0.04,
}


def mass_components(red: Sequence[int], blue: int) -> Dict[str, float]:
    """9 个 0~1 分项：生日号(≤31/≤12)、小号、连号、同尾、等差、对称、和值中区、蓝球小号。"""
    b = sorted(int(x) for x in red)
    hits = pattern_hits(b)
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


def mass_reasons(red: Sequence[int], blue: int, c: Mapping[str, float]) -> List[str]:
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
    c = mass_components(red, blue)
    score = sum(MASS_WEIGHTS[k] * c[k] for k in MASS_WEIGHTS)
    return max(0.0, min(1.0, score)), mass_reasons(red, blue, c)


def blue_mass(blue: int) -> float:
    return 1.0 if blue <= 8 else (0.5 if blue <= 12 else 0.0)


def pick_blue(rng: random.Random, blues: Sequence[int], lam: float = 1.0) -> int:
    ws = [math.exp(-lam * blue_mass(b)) for b in blues]
    return rng.choices(list(blues), weights=ws, k=1)[0]


def weighted_sample(items: List[Tuple[float, ...]], k: int, rng: random.Random,
                    lam: float) -> List[Tuple[float, ...]]:
    """按 exp(-λ·score) 权重无放回抽 k 个；权重相同退化为均匀。"""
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
    """同采样分布的均匀随机合法注大众度均值/标准差（对照组）。

    与生成层共用配额抖动：区间锁死时退化为固定配额，区间放宽时逐注抖动。
    """
    from .sampler import effective_hwc_config, resolve_quota

    cfg = cfg.resolve()
    rng = random.Random(seed)
    pools = (ctx.profile.hot, ctx.profile.warm, ctx.profile.cold)
    eff_cfg, _reason = effective_hwc_config(cfg, pools)
    caps = tuple(len(p) for p in pools)
    preds = build_red_predicates(eff_cfg)
    blues = valid_blues(cfg) or [8]
    vals: List[float] = []
    tries = 0
    while len(vals) < n and tries < n * 60:
        tries += 1
        qh, qw, qc = resolve_quota(eff_cfg, rng, caps)
        red = tuple(sorted(rng.sample(list(pools[0]), qh)
                           + rng.sample(list(pools[1]), qw)
                           + rng.sample(list(pools[2]), qc)))
        if check_red(red, ctx, preds) is None:
            vals.append(mass_score(red, rng.choice(blues))[0])
    if not vals:
        return 0.0, 0.0, 0
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
    return mean, sd, len(vals)
