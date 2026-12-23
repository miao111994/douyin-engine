#!/usr/bin/env python3
"""抖音热度嗅探引擎核心 v0.2（架构中立，纯标准库）。

输入：定时快照（JSONL 或 CSV），每行一条作品在某时刻的累计计数：
  work_id, topic, title, author, ts(ISO8601 或 epoch 秒),
  views, likes, comments, shares, saves
输出：按“短时增速”排序的候选队列（JSON / CSV）。

设计原则（按用户定义）：看短时间内增长速度，不看当日累计量。
所以累计播放再大、但最近一小时不动的作品，分数会输给
体量小但正在加速的作品——这正是热度嗅探要抓的苗头。
"""
import argparse, csv, json, math, sys
from collections import defaultdict
from datetime import datetime, timezone

METRICS = ["views", "likes", "comments", "shares", "saves"]
# 各指标在综合分里的权重：转发代表扩散，评论代表争议/反差先爆，
# 播放是基础盘，点赞最廉价所以权重最低。
WEIGHTS = {"views": 1.0, "likes": 0.6, "comments": 1.4, "shares": 1.6, "saves": 0.8}
ROUTE_BOOST = {}  # feedback.py 校准后由 --weights 注入，如 {"浪漫": 1.12}
ROUTE_KEYWORDS = {
    "娱乐": ["搞笑", "整活", "名场面", "直播", "连麦"],
    "浪漫": ["相爱", "告白", "遗憾", "错过", "心动", "恋人", "故事"],
    "幽默": ["笑死", "反转笑", "段子", "梗"],
    "反差": ["没想到", "居然", "反转", "打脸", "前后", "对比"],
}

def parse_ts(v):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("Z", "+00:00")
    try:
        return float(s)
    except ValueError:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()

def load_snapshots(path):
    rows = []
    if path.endswith(".csv"):
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    out = []
    for r in rows:
        if not r.get("work_id") or r.get("ts") in (None, ""):
            continue
        rec = {"work_id": str(r["work_id"]), "topic": r.get("topic", ""),
               "title": r.get("title", ""), "author": r.get("author", ""),
               "ts": parse_ts(r["ts"])}
        for m in METRICS:
            v = r.get(m)
            rec[m] = float(v) if v not in (None, "") else None
        out.append(rec)
    return out

def velocity(prev, cur, metric):
    """每小时增量；任一端缺失或时间不前进则返回 None（不静默当 0）。"""
    if prev[metric] is None or cur[metric] is None:
        return None
    dt_h = (cur["ts"] - prev["ts"]) / 3600.0
    if dt_h <= 0:
        return None
    return max(cur[metric] - prev[metric], 0.0) / dt_h

def route_tags(title, topic):
    text = f"{topic} {title}"
    return [r for r, kws in ROUTE_KEYWORDS.items() if any(k in text for k in kws)]

def score_work(snaps):
    """snaps: 同一作品按时间升序的快照，至少 2 条。"""
    latest, prev = snaps[-1], snaps[-2]
    vel = {m: velocity(prev, latest, m) for m in METRICS}
    # 加速度：最近一段增速 vs 上一段增速（需要 3 条快照）
    accel = {}
    if len(snaps) >= 3:
        for m in METRICS:
            v_old = velocity(snaps[-3], snaps[-2], m)
            if v_old is not None and vel[m] is not None:
                accel[m] = vel[m] / max(v_old, 1.0)
    # 综合分：对增速取 log 压缩，避免大体量作品靠绝对增量碾压；
    # 再乘加速度加成（封顶，避免噪声放大）。
    score, parts = 0.0, {}
    for m in METRICS:
        if vel[m] is None:
            continue
        base = WEIGHTS[m] * math.log1p(vel[m])
        boost = min(accel.get(m, 1.0), 3.0) ** 0.5 if m in accel else 1.0
        parts[m] = round(base * boost, 3)
        score += base * boost
    tags = route_tags(latest["title"], latest["topic"])
    score *= 1.0 + 0.15 * sum(ROUTE_BOOST.get(t, 1.0) for t in tags)  # 路线契合加成，校准后各路线不同
    # 新增播放的互动转化比：播放增速是分母，赞/评/转/藏增速为分子。
    # views 缺失或不增长时全为 None，不编造比率。
    ratios = {}
    for m in ("likes", "comments", "shares", "saves"):
        ratios[m] = (round(vel[m] / vel["views"], 4)
                     if vel["views"] and vel["views"] > 0
                     and vel[m] is not None else None)
    share_ratio = ratios["shares"]
    return {
        "work_id": latest["work_id"], "topic": latest["topic"],
        "title": latest["title"], "author": latest["author"],
        "route_tags": tags,
        "velocity_per_hour": {m: (round(vel[m], 1) if vel[m] is not None else None) for m in METRICS},
        "acceleration": {m: round(a, 2) for m, a in accel.items()},
        "share_ratio_of_new_views": share_ratio,
        "engagement_ratio_of_new_views": ratios,
        "score_parts": parts,
        "score": round(score, 3),
        "snapshots_used": len(snaps),
        "cumulative_views": latest["views"],
        "cumulative": {m: latest[m] for m in METRICS},
    }

def rank(snapshots, min_score=0.0):
    by_work = defaultdict(list)
    for s in snapshots:
        by_work[s["work_id"]].append(s)
    ranked, skipped = [], []
    for wid, snaps in by_work.items():
        snaps.sort(key=lambda x: x["ts"])
        if len(snaps) < 2:
            skipped.append({"work_id": wid, "reason": "快照不足2条，无法算增速"})
            continue
        r = score_work(snaps)
        if r["score"] >= min_score:
            ranked.append(r)
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked, skipped

def main(argv=None):
    ap = argparse.ArgumentParser(description="抖音热度嗅探：快照差分算增速，输出候选队列")
    ap.add_argument("input", help="快照文件 .jsonl 或 .csv")
    ap.add_argument("--min-score", type=float, default=0.0, help="低于此分不进队列（告警阈值）")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", help="结果写入此 JSON 文件（默认打印到 stdout）")
    ap.add_argument("--weights", help="feedback.py 输出的 calibrated_weights.json")
    a = ap.parse_args(argv)
    if a.weights:
        cal = json.load(open(a.weights, encoding="utf-8"))
        WEIGHTS.update(cal.get("weights") or {})
        ROUTE_BOOST.update(cal.get("route_boost") or {})
    ranked, skipped = rank(load_snapshots(a.input), a.min_score)
    result = {"queue": ranked[: a.top], "skipped": skipped}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
        print(f"候选 {len(result['queue'])} 条，跳过 {len(skipped)} 条 -> {a.out}")
    else:
        print(text)
    return 0

if __name__ == "__main__":
    sys.exit(main())
