"""数据层：历史开奖的读取、校验。"""
import csv
import os
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Sequence, Tuple

Draw = Tuple[Tuple[int, ...], int]

PERIOD_MIN_YEAR = 2003     # 双色球自 2003 年开售


class DataError(ValueError):
    """历史数据缺失或格式错误：显式报错，不做静默修正。"""

    def __init__(self, code: str, message: str, line: Optional[int] = None):
        self.code = code
        self.line = line
        loc = f"第{line}行 " if line is not None else ""
        super().__init__(f"[{code}] {loc}{message}")


def load_draws_csv(path: str) -> List[Draw]:
    """读取并校验 draws.csv，返回 [((红1..红6), 蓝), ...]（保持文件顺序）。

    校验项：表头、8 或 9 列（第 9 列可选 date）、整数、期号格式/范围/严格递增、
    可选日期格式/年份一致/非递减、6 个红球不重复且 1..33、蓝球 1..16。
    缺文件 / 格式错一律抛 DataError（带行号）。
    """
    if not os.path.exists(path):
        raise DataError("DRAWS_MISSING",
                        f"找不到历史数据文件：{path}（可用环境变量 SSQ_DRAWS 指定路径）")
    rows: List[Draw] = []
    seen_period = {}
    prev_period = None
    prev_date = None
    max_year = date.today().year + 1
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                raise DataError("DRAWS_EMPTY", f"数据文件为空：{path}")
            head = [h.strip().lower() for h in header]
            if (len(head) not in (8, 9) or head[0] != "period"
                    or (len(head) == 9 and head[8] != "date")):
                raise DataError("DRAWS_HEADER",
                                f"表头应为 period,red1..red6,blue[,date]，实际 {header}", 1)
            has_date = len(head) == 9
            for lineno, cells in enumerate(reader, 2):
                if not any(c.strip() for c in cells):
                    continue
                if len(cells) != len(head):
                    raise DataError("DRAWS_COLUMNS",
                                    f"应为 {len(head)} 列，实际 {len(cells)} 列：{cells}", lineno)
                num_cells = cells[:8] if has_date else cells
                try:
                    vals = [int(c) for c in num_cells]
                except ValueError:
                    raise DataError("DRAWS_INT", f"存在非整数字段：{cells}", lineno)
                period_str = cells[0].strip()
                period, reds, blue = vals[0], vals[1:7], vals[7]
                if not (len(period_str) == 7 and period_str.isdigit()):
                    raise DataError("DRAWS_PERIOD_FORMAT",
                                    f"期号必须为 7 位数字（如 2026143）：{cells[0]!r}", lineno)
                year, seq = period // 1000, period % 1000
                if not (PERIOD_MIN_YEAR <= year <= max_year):
                    raise DataError("DRAWS_PERIOD_RANGE",
                                    f"期号年份必须在 {PERIOD_MIN_YEAR}..{max_year}：{period}", lineno)
                if not (1 <= seq <= 999):
                    raise DataError("DRAWS_PERIOD_RANGE",
                                    f"期号序号必须在 001..999：{period}", lineno)
                if period in seen_period:
                    raise DataError("DRAWS_PERIOD_DUP",
                                    f"期号 {period} 重复（首次出现在第{seen_period[period]}行）", lineno)
                if prev_period is not None and period <= prev_period:
                    raise DataError("DRAWS_PERIOD_ORDER",
                                    f"期号必须严格递增（旧期在前）：{period} <= {prev_period}", lineno)
                if has_date:
                    try:
                        d = date.fromisoformat(cells[8].strip())
                    except ValueError:
                        raise DataError("DRAWS_DATE_FORMAT",
                                        f"日期必须为 YYYY-MM-DD：{cells[8]!r}", lineno)
                    if d.year != year:
                        raise DataError("DRAWS_DATE_MISMATCH",
                                        f"日期 {d} 与期号年份 {year} 不一致", lineno)
                    if prev_date is not None and d < prev_date:
                        raise DataError("DRAWS_DATE_ORDER",
                                        f"日期必须非递减：{d} < {prev_date}", lineno)
                    prev_date = d
                if len(set(reds)) != 6:
                    raise DataError("DRAWS_RED_DUP", f"红球有重复：{reds}", lineno)
                if any(not (1 <= x <= 33) for x in reds):
                    raise DataError("DRAWS_RED_RANGE", f"红球必须在 1..33：{reds}", lineno)
                if not (1 <= blue <= 16):
                    raise DataError("DRAWS_BLUE_RANGE", f"蓝球必须在 1..16：{blue}", lineno)
                seen_period[period] = lineno
                prev_period = period
                rows.append((tuple(sorted(reds)), blue))
    except DataError:
        raise
    except OSError as e:
        raise DataError("DRAWS_IO", f"读取失败：{e}")
    if not rows:
        raise DataError("DRAWS_EMPTY", f"数据文件没有任何有效期：{path}")
    return rows


@dataclass(frozen=True)
class DrawIssue:
    index: int
    code: str
    detail: dict = field(default_factory=dict)
    level: str = "ERROR"

    def __str__(self) -> str:
        return f"[{self.level}] 第{self.index}期 {self.code} {self.detail}"


def validate_draws(draws: Sequence[Draw], window_period: int = 43) -> List[DrawIssue]:
    """二次校验（对内存中的 draws 列表）：范围 / 重复 / 窗口过短。"""
    issues: List[DrawIssue] = []
    seen: dict = {}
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
    if 0 < len(draws) < window_period:
        issues.append(DrawIssue(len(draws), "SHORT_WINDOW",
                                {"have": len(draws), "need": window_period}, level="WARN"))
    return issues
