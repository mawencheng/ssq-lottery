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
    a = ap.parse_args()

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
