#!/usr/bin/env python3
"""证据选材 v2（2026-12-21 重建）。

旧评分问题：累计量封顶后头部条目同分、增速全 0 仍可排第一、
源片质量/烧录不进排名、拆解完整度只看 6 个浅字段。结果是
「看起来爆」代替「证据证明正在爆且能干净复刻」。

v2 原则：
- 增速是主证据（用户热度定义）：播放/赞/藏/转/评每小时增量在
  候选池内取分位；无双快照增速者总分封顶 59、只进观察车道，
  不得作当日主选。累计量只占 15 分。
- 转化效率（赞/藏/转/评 ÷ 播放）池内分位，占 20 分。
- 源片质量硬门：source_gate reject 或烧录字幕/贴纸残留直接排除；
  conditional 扣分且须显式 waiver 才可进主选车道。
- 拆解完整度看扩展字段（钩子/高光秒/字幕/BGM 语义/标题/封面/
  评论触发/模板参数/可复刻性），占 10 分；路线契合 10 分。
- 每项输出 score_parts 与 evidence_gaps，缺证据明说不编造。
"""
import math

WEIGHTS = {"velocity": 30.0, "conversion": 20.0, "scale": 15.0,
           "source_quality": 15.0, "teardown_replicability": 10.0,
           "route": 10.0}
VELOCITY_METRICS = ("views", "likes", "saves", "shares", "comments")
VELOCITY_WEIGHTS = {"views": 0.34, "likes": 0.16, "saves": 0.18,
                    "shares": 0.20, "comments": 0.12}
TEARDOWN_FIELDS_V2 = (
    "hook_type", "hook_first3s", "duration_structure", "title_formula",
    "title_design", "cover_layout", "bgm_title", "bgm_semantic",
    "bgm_beat_s", "subtitle_style", "highlight_at_s", "highlight_effect",
    "comment_triggers", "template_params", "replicability",
)
NO_VELOCITY_CAP = 59.0


def _percentiles(values):
    """{id: value|None} -> {id: 0..1 分位}，缺失不参与也不得 0 分冒充。"""
    present = sorted((v, k) for k, v in values.items() if v is not None)
    if not present:
        return {}
    if len(present) == 1:
        return {present[0][1]: 0.5}
    out, i = {}, 0
    while i < len(present):
        j = i
        while j + 1 < len(present) and present[j + 1][0] == present[i][0]:
            j += 1
        rank = (i + j) / 2.0 / (len(present) - 1)
        for k in range(i, j + 1):
            out[present[k][1]] = rank
        i = j + 1
    return out


def _stats(entry):
    s = dict(entry.get("stats_snapshot") or {})
    s.update({k: v for k, v in (entry.get("latest_stats") or {}).items()
              if v is not None})
    return s


def _velocity(entry):
    v = entry.get("velocity_per_hour") or {}
    return {m: v.get(m) for m in VELOCITY_METRICS}


def _source_score(entry, gaps):
    q = entry.get("source_quality") or {}
    verdict = q.get("verdict")
    if q.get("burned_subtitles") or q.get("burned_stickers"):
        gaps.append("源片带烧录字幕/贴纸")
        return 0.0, "excluded"
    if verdict == "reject":
        gaps.append("源片质量门 reject")
        return 0.0, "excluded"
    if verdict == "pass":
        base, lane = 1.0, "main"
    elif verdict == "conditional":
        base = 0.45
        lane = "main" if q.get("waiver") else "observe"
        if not q.get("waiver"):
            gaps.append("源片 conditional 且无 waiver")
    else:
        base, lane = 0.25, "observe"
        gaps.append("源片质量未实测")
    # 裁切放大倍率与等效码率是糊的根因，进源质分不只看 verdict。
    mag = q.get("crop_magnification")
    if isinstance(mag, (int, float)) and mag > 1.0:
        base *= max(0.35, 1.0 - 0.35 * (mag - 1.0))
        if mag >= 1.6:
            gaps.append(f"裁切放大 {mag:.2f}x 糊风险")
    bpp = q.get("effective_bpp")
    if isinstance(bpp, (int, float)) and bpp < 0.024:
        base *= 0.6
        gaps.append("等效 bpp 低于警告线")
    return round(base, 4), lane


def _teardown_score(entry, gaps):
    known = [f for f in TEARDOWN_FIELDS_V2 if entry.get(f) not in (None, "", [])]
    missing = [f for f in TEARDOWN_FIELDS_V2 if f not in known]
    if missing:
        gaps.append("拆解缺字段:" + ",".join(missing[:6]))
    completeness = len(known) / len(TEARDOWN_FIELDS_V2)
    dur = entry.get("duration_s")
    if isinstance(dur, (int, float)):
        replicability = 1.0 if 12 <= dur <= 45 else 0.65 if dur <= 60 else 0.35
    else:
        replicability = 0.5
        gaps.append("时长未知")
    if entry.get("aspect_ratio") in ("9:16", "vertical"):
        replicability = min(1.0, replicability + 0.15)
    return round(0.7 * completeness + 0.3 * replicability, 4)


def rank_candidates(entries):
    """entries: 拆解库条目（可带 latest_stats/velocity_per_hour/
    source_quality）。返回按总分排序的候选，每条带 lane 与证据缺口。"""
    ids = list(range(len(entries)))
    vel_pct = {m: _percentiles({i: _velocity(e)[m] for i in ids
                                for e in [entries[i]]})
               for m in VELOCITY_METRICS}
    scale_raw, conv_raw = {}, {}
    for i, e in enumerate(entries):
        s = _stats(e)
        views = s.get("views")
        scale_raw[i] = (math.log10(views) if views else None)
        if views:
            conv_raw[i] = sum((s.get(m) or 0) / views
                              for m in ("likes", "saves", "shares", "comments"))
    scale_pct = _percentiles(scale_raw)
    conv_pct = _percentiles(conv_raw)

    out = []
    for i, e in enumerate(entries):
        gaps = []
        vel_parts, vel_w = {}, 0.0
        for m in VELOCITY_METRICS:
            if i in vel_pct[m]:
                vel_parts[m] = round(vel_pct[m][i], 4)
                vel_w += VELOCITY_WEIGHTS[m]
        has_velocity = vel_w >= 0.5  # 至少播放+一类互动有增速
        velocity = (sum(VELOCITY_WEIGHTS[m] * vel_parts[m]
                        for m in vel_parts) / vel_w) if vel_parts else 0.0
        if not has_velocity:
            gaps.append("无双快照增速证据")
        conversion = conv_pct.get(i, 0.0)
        if i not in conv_pct:
            gaps.append("播放/互动转化未知")
        scale = scale_pct.get(i, 0.0)
        source, lane = _source_score(e, gaps)
        teardown = _teardown_score(e, gaps)
        tags = e.get("route_tags") or []
        route = min(1.0, 0.45 * len(tags)) if tags else 0.0
        parts = {
            "velocity": round(WEIGHTS["velocity"] * velocity, 3),
            "conversion": round(WEIGHTS["conversion"] * conversion, 3),
            "scale": round(WEIGHTS["scale"] * scale, 3),
            "source_quality": round(WEIGHTS["source_quality"] * source, 3),
            "teardown_replicability": round(
                WEIGHTS["teardown_replicability"] * teardown, 3),
            "route": round(WEIGHTS["route"] * route, 3),
        }
        total = round(sum(parts.values()), 3)
        if lane != "excluded" and not has_velocity:
            total = min(total, NO_VELOCITY_CAP)
            lane = "observe"
        out.append({
            "creator": e.get("creator"), "work_title": e.get("work_title"),
            "source_url": e.get("source_url"), "score": total,
            "score_parts": parts, "lane": lane,
            "has_velocity_evidence": has_velocity,
            "velocity_percentiles": vel_parts,
            "evidence_gaps": gaps,
        })
    lane_order = {"main": 0, "observe": 1, "excluded": 2}
    out.sort(key=lambda c: (lane_order[c["lane"]], -c["score"]))
    return out
