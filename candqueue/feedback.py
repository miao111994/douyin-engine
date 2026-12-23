#!/usr/bin/env python3
"""引擎闭环的“学习”环：发布后涨粉数据 -> 校准下一轮权重。

输入 published.jsonl，每行一条已发布作品（发布后固定时点快照，如 24h）：
  work_id, route_tags[], score_parts{views,likes,comments,shares,saves},
  views, followers_gained
score_parts 直接抄候选队列里该作品的那份，route_tags 同理——
这样校准的是“当初为什么选它”，不是事后诸葛。

输出 calibrated_weights.json，heat_engine.py --weights 直接加载：
  {"weights": {...}, "route_boost": {"浪漫": 1.12, ...}, "report": {...}}

原则：
- 样本 <5 条不校准，原样输出初版权重并写明原因，不拿噪声改引擎；
- 效率 = 每千播放涨粉数，与全体中位数比；单条影响封顶，
  一条爆款不能把某个指标权重一夜翻倍；
- 路线加成用 n/(n+3) 收缩，样本少的路线只轻微动。
"""
import argparse, json, statistics, sys

METRICS = ["views", "likes", "comments", "shares", "saves"]
BASE_WEIGHTS = {"views": 1.0, "likes": 0.6, "comments": 1.4, "shares": 1.6, "saves": 0.8}
ROUTES = ["娱乐", "浪漫", "幽默", "反差"]
MIN_SAMPLES = 5
LEARN_RATE = 0.5
CLIP = (0.7, 1.4)  # 单轮权重乘子上下限


def load_published(path):
    rows, skipped = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            views, gained = r.get("views"), r.get("followers_gained")
            if not views or gained is None:
                skipped.append({"line": i, "work_id": r.get("work_id"),
                                "reason": "缺 views 或 followers_gained，无法算涨粉效率"})
                continue
            r["efficiency"] = gained / views * 1000.0  # 每千播放涨粉
            rows.append(r)
    return rows, skipped


def calibrate(rows, base=None, learn_rate=LEARN_RATE):
    base = dict(base or BASE_WEIGHTS)
    if len(rows) < MIN_SAMPLES:
        return {"weights": base, "route_boost": {r: 1.0 for r in ROUTES},
                "report": {"calibrated": False, "samples": len(rows),
                           "reason": f"样本 {len(rows)} 条 < {MIN_SAMPLES}，不校准，保留初版权重"}}
    median_eff = statistics.median(r["efficiency"] for r in rows) or 1e-9
    # 指标权重：按每条作品 score_parts 的构成占比，把它的效率偏差分摊给各指标
    delta = {m: 0.0 for m in METRICS}
    weight_sum = {m: 0.0 for m in METRICS}
    for r in rows:
        ratio = min(max(r["efficiency"] / median_eff, 0.2), 5.0)  # 单条影响封顶
        parts = r.get("score_parts") or {}
        total = sum(parts.get(m, 0.0) for m in METRICS)
        if total <= 0:
            continue
        for m in METRICS:
            share = parts.get(m, 0.0) / total
            delta[m] += share * (ratio - 1.0)
            weight_sum[m] += share
    # 中心化：只做指标间的相对再分配，不让全体权重一起缩水/膨胀
    avgs = {m: (delta[m] / weight_sum[m] if weight_sum[m] else 0.0) for m in METRICS}
    center = sum(avgs[m] * weight_sum[m] for m in METRICS) / max(sum(weight_sum.values()), 1e-9)
    weights = {}
    for m in METRICS:
        avg = avgs[m] - center
        mult = min(max(1.0 + learn_rate * avg, CLIP[0]), CLIP[1])
        weights[m] = round(base[m] * mult, 4)
    # 路线加成：该路线作品平均效率 vs 全体中位数，样本收缩
    route_boost = {}
    for route in ROUTES:
        rs = [r for r in rows if route in (r.get("route_tags") or [])]
        if not rs:
            route_boost[route] = 1.0
            continue
        avg_ratio = statistics.mean(min(r["efficiency"] / median_eff, 5.0) for r in rs)
        shrink = len(rs) / (len(rs) + 3.0)
        boost = 1.0 + shrink * learn_rate * (avg_ratio - 1.0)
        route_boost[route] = round(min(max(boost, 0.8), 1.3), 4)
    ranked = sorted(rows, key=lambda r: r["efficiency"], reverse=True)
    return {"weights": weights, "route_boost": route_boost,
            "report": {"calibrated": True, "samples": len(rows),
                       "median_followers_per_1k_views": round(median_eff, 3),
                       "best": [{"work_id": r.get("work_id"),
                                 "per_1k": round(r["efficiency"], 3),
                                 "route_tags": r.get("route_tags")} for r in ranked[:3]],
                       "worst": [{"work_id": r.get("work_id"),
                                  "per_1k": round(r["efficiency"], 3),
                                  "route_tags": r.get("route_tags")} for r in ranked[-3:]]}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="发布后涨粉数据校准引擎权重")
    ap.add_argument("input", help="已发布作品数据 .jsonl")
    ap.add_argument("--base", help="上一轮 calibrated_weights.json（默认初版权重）")
    ap.add_argument("--out", default="calibrated_weights.json")
    a = ap.parse_args(argv)
    base = None
    if a.base:
        base = json.load(open(a.base, encoding="utf-8")).get("weights")
    rows, skipped = load_published(a.input)
    result = calibrate(rows, base)
    result["report"]["skipped"] = skipped
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"-> {a.out}（下一轮: heat_engine.py snapshots.jsonl --weights {a.out}）",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
