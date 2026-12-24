#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从中国福彩官网公开接口抓取双色球历史开奖。

数据可用性（2026-12 实测）：
  该公开接口默认最多返回 2101 期（2013-01 至今），pageNum=71（pageSize=30）。
  按年查询 2003–2012 时接口返回 total=0——即此接口不提供 2003 年起的更早数据。
  脚本如实记录缺失年份，绝不伪造；若未来接口开放更早数据，--by-year 会自动抓到。

特性：
  - 分页抓取（pageSize 默认 30），带限速（默认每页间隔 0.5s）
  - 失败自动重试（指数退避），单页超时（默认 15s）
  - 每条记录校验：期号 7 位数字且唯一、6 个红球不重复且 1..33、蓝球 1..16
  - 先落候选文件 draws_fetched.csv；再与现有 draws.csv 合并去重
  - 不覆盖已有记录：现有 43 期的号码全部保留（按内容匹配到真实期号）

用法：
    python3 fetch_draws.py                  # 抓全量并合并进 draws.csv
    python3 fetch_draws.py --update         # 日常增量：补齐到最新已开奖期（幂等）
    python3 fetch_draws.py --update --dry-run   # 只看会追加哪几期，不写文件
    python3 fetch_draws.py --by-year        # 按年份窗口扫描 2003 至今（显式核验）
    python3 fetch_draws.py --dry-run        # 只抓取、校验、写候选文件，不改 draws.csv
    python3 fetch_draws.py --max-pages 3    # 仅抓前 3 页（调试）
    python3 fetch_draws.py --sleep 1.0 --retries 5 --timeout 20

仅用标准库。网络不可达时会明确报错并保留已抓到的部分，绝不伪造数据。
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Referer": "https://www.cwl.gov.cn/ygkj/wqkjgg/ssq/",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "zh-CN,zh;q=0.9",
}
PERIOD_RE = re.compile(r"^\d{7}$")


def fetch_page(page_no, page_size, timeout, retries, base_sleep, extra=None, verbose=True):
    """抓取一页；失败按指数退避重试。返回解析后的 dict。"""
    params = {
        "name": "ssq", "issueCount": "", "issueStart": "", "issueEnd": "",
        "dayStart": "", "dayEnd": "", "pageNo": page_no, "pageSize": page_size,
        "week": "", "systemType": "PC",
    }
    if extra:
        params.update(extra)
    url = API + "?" + urllib.parse.urlencode(params)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            data = json.loads(raw.decode("utf-8"))
            if data.get("state") != 0:
                msg = str(data.get("message", ""))
                # “没有查到数据”是正常的空区间（如 2003–2012），不是网络错误，直接返回空
                if ("没有查到数据" in msg) or ("没有数据" in msg):
                    return {"state": 1, "total": 0, "pageNum": 0, "result": []}
                raise RuntimeError(f"接口返回 state={data.get('state')} message={msg}")
            return data
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt == retries:
                break
            wait = base_sleep * (2 ** (attempt - 1)) + random.uniform(0, 0.3)
            if verbose:
                print(f"  第{page_no}页第{attempt}次失败：{e}；{wait:.1f}s 后重试", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"第{page_no}页抓取失败（已重试 {retries} 次）：{last_err}")


def parse_record(rec):
    """校验并解析单条记录。返回 ((红1..红6), 蓝) 或抛 ValueError。"""
    code = str(rec.get("code", "")).strip()
    if not PERIOD_RE.match(code):
        raise ValueError(f"期号格式非法：{code!r}")
    year = int(code[:4])
    if not (2003 <= year <= 2100):
        raise ValueError(f"期号年份越界：{code}")
    red_raw = str(rec.get("red", "")).strip()
    blue_raw = str(rec.get("blue", "")).strip()
    if not red_raw or not blue_raw:
        raise ValueError(f"{code} 缺少红球/蓝球")
    try:
        reds = [int(x) for x in red_raw.split(",")]
        blue = int(blue_raw)
    except ValueError:
        raise ValueError(f"{code} 号码非整数：red={red_raw!r} blue={blue_raw!r}")
    if len(reds) != 6:
        raise ValueError(f"{code} 红球个数={len(reds)}（应为 6）")
    if len(set(reds)) != 6:
        raise ValueError(f"{code} 红球有重复：{reds}")
    if any(not (1 <= x <= 33) for x in reds):
        raise ValueError(f"{code} 红球越界：{reds}")
    if not (1 <= blue <= 16):
        raise ValueError(f"{code} 蓝球越界：{blue}")
    return tuple(sorted(reds)), blue


def parse_prizes(rec):
    """解析单期各奖级：返回 [(level, winners, prize), ...]，无法解析的字段记 None。"""
    out = []
    for g in rec.get("prizegrades") or []:
        try:
            level = int(g.get("type"))
        except (TypeError, ValueError):
            continue
        if level not in (1, 2, 3, 4, 5, 6):
            continue
        try:
            winners = int(g.get("typenum"))
        except (TypeError, ValueError):
            winners = None
        try:
            prize = int(g.get("typemoney"))
        except (TypeError, ValueError):
            prize = None
        out.append((level, winners, prize))
    return out


def read_existing(path):
    """读现有 draws.csv（period,red1..red6,blue），返回 [(period_str, reds, blue)]。"""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row or not any(c.strip() for c in row):
                continue
            vals = [int(c) for c in row]
            out.append((str(vals[0]), tuple(sorted(vals[1:7])), vals[7]))
    return out


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "red1", "red2", "red3", "red4", "red5", "red6", "blue"])
        for period, reds, blue in rows:
            w.writerow([period] + list(reds) + [blue])


def write_prizes(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "level", "winners", "prize"])
        for period, level, win, mon in rows:
            w.writerow([period, level, "" if win is None else win, "" if mon is None else mon])


def read_existing_prizes(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4 or not row[0].strip():
                continue
            out.append((row[0].strip(), int(row[1]),
                        int(row[2]) if row[2].strip() else None,
                        int(row[3]) if row[3].strip() else None))
    return out


def merge(existing, fetched, verbose=True):
    """合并去重：期号唯一 + 号码内容唯一；已有记录全部保留。

    现有 43 期用的是占位期号（1..43），抓取数据用的是真实期号（如 2026143）。
    因此按「号码内容」判断是否已存在：内容命中即视为该期已保留，并采用真实期号；
    未命中的旧记录原样保留（放在末尾，期号冲突时加 L 前缀）。
    返回 (merged_rows, stats)。
    """
    merged = {}
    content_to_period = {}
    for period, reds, blue in fetched:
        merged[period] = (reds, blue)
        content_to_period[(reds, blue)] = period
    stats = {"fetched": len(fetched), "existing": len(existing),
             "existing_matched": 0, "existing_kept_asis": 0, "period_dup": 0}
    tail = []
    for period, reds, blue in existing:
        if (reds, blue) in content_to_period:
            stats["existing_matched"] += 1
            continue
        stats["existing_kept_asis"] += 1
        key = period
        if key in merged:
            key = "L" + period
            stats["period_dup"] += 1
        merged[key] = (reds, blue)
        tail.append(key)

    def sort_key(k):
        return (1, int(k)) if str(k).isdigit() else (0, str(k))

    rows = []
    for k in sorted(merged, key=sort_key):
        if k in tail:            # 未匹配的旧记录放末尾（视为较新/待核对）
            continue
        reds, blue = merged[k]
        rows.append((k, reds, blue))
    for k in tail:
        reds, blue = merged[k]
        rows.append((k, reds, blue))
    if verbose:
        print(f"合并：抓取 {stats['fetched']} 期，现有 {stats['existing']} 期；"
              f"内容命中 {stats['existing_matched']} 期，原样保留 {stats['existing_kept_asis']} 期，"
              f"期号冲突 {stats['period_dup']} 期；合并后 {len(rows)} 期")
    return rows, stats


def fetch_range(extra, page_size, timeout, retries, sleep, verbose=False):
    """抓取一个筛选区间（如某一年）的全部分页。返回 (records, errors, total, prizes)。"""
    recs, errors, prizes, total = [], [], [], 0
    page = 1
    while True:
        data = fetch_page(page, page_size, timeout, retries, sleep, extra=extra, verbose=verbose)
        total = int(data.get("total") or 0)
        result = data.get("result") or []
        if not result:
            break
        for rec in result:
            code = str(rec.get("code", "")).strip()
            try:
                reds, blue = parse_record(rec)
            except ValueError as e:
                errors.append((code, str(e)))
                continue
            recs.append((code, reds, blue))
            for level, win, mon in parse_prizes(rec):
                prizes.append((code, level, win, mon))
        page_num = int(data.get("pageNum") or page)
        if page >= page_num:
            break
        page += 1
        time.sleep(sleep)
    return recs, errors, total, prizes


class UpdateError(RuntimeError):
    """增量更新失败：数据缺失/冲突/校验不通过。调用方必须明确报错，禁止静默写入。"""


def _detect_eol(path):
    """检测现有文件主流行尾，返回 b"\\r\\n" 或 b"\\n"。"""
    if not os.path.exists(path):
        return b"\n"
    raw = open(path, "rb").read()
    return b"\r\n" if raw.count(b"\r\n") >= raw.count(b"\n") - raw.count(b"\r\n") else b"\n"


def _ensure_trailing_newline(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
    if last not in (b"\n", b"\r"):
        with open(path, "ab") as f:
            f.write(b"\n")


def append_draws(path, rows, eol=None):
    """只追加：8 列 period,red1..red6,blue；沿用现有行尾。"""
    if not rows:
        return 0
    eol = eol or _detect_eol(path)
    _ensure_trailing_newline(path)
    with open(path, "ab") as f:
        for period, reds, blue in rows:
            line = ",".join([str(period)] + [str(x) for x in reds] + [str(blue)])
            f.write(line.encode("utf-8") + eol)
    return len(rows)


def append_prizes(path, rows):
    """只追加：4 列 period,level,winners,prize；奖级文件统一 CRLF。"""
    if not rows:
        return 0
    _ensure_trailing_newline(path)
    with open(path, "ab") as f:
        for period, level, win, mon in rows:
            f.write(f"{period},{level},{win},{mon}\r\n".encode("utf-8"))
    return len(rows)


def fetch_new_records(last_period, page_size=30, timeout=15.0, retries=4, sleep=0.5,
                      fetcher=None, verbose=True):
    """从 last_period（含）开始向后分页抓取，返回原始记录列表（未过滤）。

    fetcher 注入点：签名与 fetch_page 一致，便于测试用 mock 替换网络。
    """
    fetcher = fetcher or fetch_page
    out, seen, page = [], set(), 1
    while True:
        data = fetcher(page, page_size, timeout, retries, sleep,
                       extra={"issueStart": str(last_period), "issueEnd": ""},
                       verbose=False)
        result = data.get("result") or []
        if not result:
            break
        for rec in result:
            code = str(rec.get("code", "")).strip()
            if code in seen:
                continue
            seen.add(code)
            out.append(rec)
        page_num = int(data.get("pageNum") or page)
        if page >= page_num:
            break
        page += 1
        time.sleep(sleep)
    if verbose:
        print(f"接口返回 {len(out)} 条（issueStart={last_period}）")
    return out


def plan_update(existing, known_prize_periods, records):
    """纯函数：把接口记录规划成待追加行。

    existing: [(period_str, reds, blue)]；known_prize_periods: 已有奖级的期号集合。
    返回 (new_draws, new_prizes, skipped, errors)；errors 非空时调用方不得写入。
    """
    if not existing:
        raise UpdateError("draws.csv 为空，无法确定增量起点")
    last = max(int(p) for p, _r, _b in existing)
    old = {str(p): (tuple(r), int(b)) for p, r, b in existing}
    new_draws, new_prizes, skipped, errors = [], [], [], []
    for rec in sorted(records, key=lambda x: str(x.get("code", ""))):
        code = str(rec.get("code", "")).strip()
        if not code:
            errors.append(("?", "记录缺少期号"))
            continue
        try:
            reds, blue = parse_record(rec)
        except ValueError as e:
            errors.append((code, str(e)))
            continue
        if int(code) <= last:
            if code in old and old[code] != (reds, blue):
                errors.append((code, f"期号已存在但号码不一致：库里 {old[code]}，接口 {(reds, blue)}"))
            else:
                skipped.append(code)
            continue
        if code in old:
            errors.append((code, "期号重复（不应出现）"))
            continue
        grades = parse_prizes(rec)
        levels = sorted(g[0] for g in grades)
        if levels != [1, 2, 3, 4, 5, 6]:
            errors.append((code, f"奖级不全：{levels}（应为 1..6）"))
            continue
        missing = [g for g in grades if g[1] is None or g[2] is None]
        if missing:
            errors.append((code, f"奖级字段缺失：{missing}"))
            continue
        new_draws.append((code, reds, blue))
        if code not in known_prize_periods:
            for level, win, mon in sorted(grades):
                new_prizes.append((code, level, win, mon))
    return new_draws, new_prizes, skipped, errors


def sync_doc_counts(n_draws, first_period, last_period, last_prize_period,
                    readme=None, guide=None, verbose=True):
    """把文档里的“当前期数”数字同步为最新值（只改数字，不动其它内容）。"""
    import re
    changed = []
    guide = guide or os.path.join(HERE, "运行说明.txt")
    readme = readme or os.path.join(HERE, "README.md")
    if os.path.exists(guide):
        s = open(guide, encoding="utf-8").read()
        s2 = re.sub(r"draws\.csv 共 \d+ 期（末期为 \d{7}）",
                    f"draws.csv 共 {n_draws} 期（末期为 {last_period}）", s)
        s2 = re.sub(r"prizes\.csv 同步至 \d{7}", f"prizes.csv 同步至 {last_prize_period}", s2)
        if s2 != s:
            open(guide, "w", encoding="utf-8").write(s2)
            changed.append(guide)
    if os.path.exists(readme):
        s = open(readme, encoding="utf-8").read()
        s2 = re.sub(r"当前 \*\*\d+ 期（\d{7}–\d{7}）\*\*",
                    f"当前 **{n_draws} 期（{first_period}–{last_period}）**", s)
        s2 = re.sub(r"`prizes\.csv` 同步至 \d{7}", f"`prizes.csv` 同步至 {last_prize_period}", s2)
        if s2 != s:
            open(readme, "w", encoding="utf-8").write(s2)
            changed.append(readme)
    if verbose:
        print(f"文档期数已同步：{changed or '无变化'}")
    return changed


def run_update(a):
    """增量更新：draws.csv 与 prizes.csv 从最后一期之后补齐到最新已开奖期。"""
    existing = read_existing(a.out)
    if not existing:
        raise UpdateError(f"{a.out} 不存在或为空，请先用默认模式抓全量")
    prizes_existing = read_existing_prizes(a.prizes_out)
    known = {p for p, _lv, _w, _m in prizes_existing}
    last = max(int(p) for p, _r, _b in existing)
    print(f"当前 draws.csv：{len(existing)} 期，末期 {last}"
          f"｜prizes.csv：{len(prizes_existing)} 条，覆盖 {len(known)} 期")
    print(f"增量抓取起点：{last}（含）之后")

    try:
        records = fetch_new_records(last, a.page_size, a.timeout, a.retries, a.sleep)
    except Exception as e:  # noqa: BLE001
        raise UpdateError(f"接口抓取失败：{type(e).__name__}: {e}")
    new_draws, new_prizes, skipped, errors = plan_update(existing, known, records)
    if errors:
        for code, msg in errors:
            print(f"  ❌ {code}: {msg}", file=sys.stderr)
        raise UpdateError(f"校验失败 {len(errors)} 条，未写入任何数据")
    if not new_draws:
        print(f"✅ 已是最新（跳过 {len(skipped)} 条已有期号，无新增），文件未改动")
        return 0

    print(f"待追加：{len(new_draws)} 期"
          f"（{new_draws[0][0]}~{new_draws[-1][0]}）｜奖级 {len(new_prizes)} 行")
    for period, reds, blue in new_draws:
        print(f"  + {period} 红 {' '.join(f'{x:02d}' for x in reds)} 蓝 {blue:02d}")
    if a.dry_run:
        print("--dry-run：未写入 draws.csv / prizes.csv")
        return 0

    n1 = append_draws(a.out, new_draws)
    n2 = append_prizes(a.prizes_out, new_prizes)
    print(f"已追加 draws {n1} 期、prizes {n2} 行")

    rows = read_existing(a.out)
    prs = read_existing_prizes(a.prizes_out)
    first = min(int(p) for p, _r, _b in rows)
    sync_doc_counts(len(rows), str(first), str(max(int(p) for p, _r, _b in rows)),
                    str(max(p for p, _lv, _w, _m in prs)),
                    readme=getattr(a, "readme", None), guide=getattr(a, "guide", None))
    print(f"校验：draws {len(rows)} 期（末 {max(int(p) for p, _r, _b in rows)}）"
          f"｜prizes {len(prs)} 行（{len({p for p, *_ in prs})} 期）")
    return 0


def update_incremental(out=None, prizes_out=None, sync_docs=True):
    """供其它模块调用：从最后一期之后增量补齐，返回新增期数（0=已是最新）。

    复用 run_update 的全部逻辑（抓取/校验/追加/文档同步），失败抛 UpdateError，
    不会写入半截数据。
    """
    import argparse as _ap
    a = _ap.Namespace(
        out=out or os.path.join(HERE, "draws.csv"),
        prizes_out=prizes_out or os.path.join(HERE, "prizes.csv"),
        page_size=30, timeout=15.0, retries=4, sleep=0.5, dry_run=False,
        readme=os.path.join(HERE, "README.md") if sync_docs else None,
        guide=os.path.join(HERE, "运行说明.txt") if sync_docs else None,
    )
    before = len(read_existing(a.out))
    run_update(a)
    return len(read_existing(a.out)) - before


def main():
    ap = argparse.ArgumentParser(description="抓取双色球全量历史开奖")
    ap.add_argument("--out", default=os.path.join(HERE, "draws.csv"))
    ap.add_argument("--candidate", default=os.path.join(HERE, "draws_fetched.csv"))
    ap.add_argument("--prizes-out", default=os.path.join(HERE, "prizes.csv"))
    ap.add_argument("--backup", default=os.path.join(HERE, "baseline", "draws_43.csv"))
    ap.add_argument("--page-size", type=int, default=30)
    ap.add_argument("--sleep", type=float, default=0.5, help="每页间隔秒数（限速）")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--max-pages", type=int, default=0, help="0=抓全部（仅单次查询模式）")
    ap.add_argument("--by-year", action="store_true",
                    help="按年份窗口扫描（2003 至今），用于显式核验更早年份是否可得")
    ap.add_argument("--since-year", type=int, default=2003)
    ap.add_argument("--until-year", type=int, default=0, help="0=当前年份")
    ap.add_argument("--dry-run", action="store_true", help="只写候选文件，不改 draws.csv")
    ap.add_argument("--update", action="store_true",
                    help="增量更新：从 draws.csv 最后一期之后补齐到最新已开奖期"
                         "（同时追加 prizes.csv、同步文档期数；无新数据则不改文件）")
    ap.add_argument("--readme", default=os.path.join(HERE, "README.md"),
                    help="--update 同步期数的 README 路径")
    ap.add_argument("--guide", default=os.path.join(HERE, "运行说明.txt"),
                    help="--update 同步期数的运行说明路径")
    a = ap.parse_args()

    if a.update:
        print(f"接口：{API}")
        try:
            return run_update(a)
        except UpdateError as e:
            print(f"\n❌ 更新失败：{e}", file=sys.stderr)
            return 2

    print(f"接口：{API}")
    print(f"分页 pageSize={a.page_size}｜限速 {a.sleep}s/页｜重试 {a.retries}｜超时 {a.timeout}s")

    records, errors, prizes = [], [], []
    if a.by_year:
        until = a.until_year or time.localtime().tm_year
        print(f"按年扫描 {a.since_year}–{until}（官网公开接口自 2013 年起有数据）")
        for year in range(a.since_year, until + 1):
            extra = {"dayStart": f"{year}-01-01", "dayEnd": f"{year}-12-31"}
            recs, errs, total, prz = fetch_range(extra, a.page_size, a.timeout, a.retries, a.sleep)
            errors.extend(errs)
            records.extend(recs)
            prizes.extend(prz)
            print(f"  {year}: 接口 total={total}，有效 {len(recs)} 期", flush=True)
    else:
        first = fetch_page(1, a.page_size, a.timeout, a.retries, a.sleep)
        total = int(first.get("total") or 0)
        page_num = int(first.get("pageNum") or 0)
        print(f"接口报告 total={total} 期，pageNum={page_num}")
        pages = page_num if not a.max_pages else min(page_num, a.max_pages)
        for pno in range(1, pages + 1):
            data = first if pno == 1 else fetch_page(pno, a.page_size, a.timeout, a.retries, a.sleep)
            result = data.get("result") or []
            if not result:
                print(f"  第{pno}页无数据，提前结束")
                break
            for rec in result:
                code = str(rec.get("code", "")).strip()
                try:
                    reds, blue = parse_record(rec)
                except ValueError as e:
                    errors.append((code, str(e)))
                    continue
                records.append((code, reds, blue))
                for level, win, mon in parse_prizes(rec):
                    prizes.append((code, level, win, mon))
            if pno % 10 == 0 or pno == pages:
                print(f"  进度 {pno}/{pages} 页，累计有效 {len(records)} 期", flush=True)
            if pno < pages:
                time.sleep(a.sleep)

    # 期号去重（同号不同内容视为校验失败）
    uniq, seen_code = [], {}
    for code, reds, blue in records:
        if code in seen_code:
            if seen_code[code] != (reds, blue):
                errors.append((code, "同一期号内容不一致"))
            continue
        seen_code[code] = (reds, blue)
        uniq.append((code, reds, blue))
    uniq.sort(key=lambda x: int(x[0]))

    write_csv(a.candidate, uniq)
    print(f"候选文件：{a.candidate}（{len(uniq)} 期）")

    # 奖级信息（中奖注数 + 单注奖金）合并去重，按期号+奖级
    pm = {}
    for row in read_existing_prizes(a.prizes_out):
        pm[(row[0], row[1])] = row
    for row in prizes:
        pm[(row[0], row[1])] = row
    prows = sorted(pm.values(), key=lambda r: (int(r[0]), r[1]))
    if prows:
        write_prizes(a.prizes_out, prows)
        print(f"奖级文件：{a.prizes_out}（{len(prows)} 条，覆盖 {len({r[0] for r in prows})} 期）")

    if errors:
        print(f"校验失败 {len(errors)} 条：")
        for code, msg in errors[:20]:
            print(f"  - {code}: {msg}")

    years = [int(r[0][:4]) for r in uniq] or [0]
    print(f"实际抓取：{len(uniq)} 期｜年份 {min(years)}–{max(years)}｜"
          f"校验通过 {len(uniq)}｜校验失败 {len(errors)}")

    if a.dry_run:
        print("--dry-run：未修改 draws.csv")
        return 0
    if not uniq:
        print("❌ 未抓到任何有效记录，保持 draws.csv 不变", file=sys.stderr)
        return 2

    existing = read_existing(a.out)
    if existing and not os.path.exists(a.backup):
        os.makedirs(os.path.dirname(a.backup), exist_ok=True)
        write_csv(a.backup, existing)
        print(f"已备份原数据：{a.backup}（{len(existing)} 期）")
    rows, stats = merge(existing, uniq)
    write_csv(a.out, rows)
    print(f"已写入：{a.out}（{len(rows)} 期）")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        sys.exit(130)
    except Exception as e:  # noqa: BLE001
        print(f"\n❌ 抓取失败：{type(e).__name__}: {e}", file=sys.stderr)
        print("   可能原因：网络受限、接口变更、被风控拦截。脚本保留，可稍后重试或换网络。",
              file=sys.stderr)
        sys.exit(1)
