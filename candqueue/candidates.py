#!/usr/bin/env python3
"""候选队列接线（决策 9/10/18/22/25-29，ADR-0002 模仿复刻为先）。

输入：对标拆解库 teardowns（benchmark/library.py 的条目）；
可选输入：增速快照 snapshots（heat_engine 格式，作辅助验证）、
已用/已发历史 history.jsonl（去重与 3 天冷却）、取源注册表 registry。

输出：排序后的候选队列。每个候选带透明的 score_parts、模板建议、
下一步动作。诚实边界：
- source_url 是报道/参考页而非视频页的条目只能进 reference_only 车道，
  next_action=find_material_from_reference，绝不冒充可直接取源剪辑；
- 没有增速快照匹配的候选标 velocity=unverified（模仿为先可先行，
  增速只是辅助验证，见 ADR-0002），不编造增速；
- 粉丝数未知不扣分也不加分，score_parts 里记 0 并注明 unknown。
"""
import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timezone

# 腰部博主定选题/素材（更接近新号可复刻），头部定打法/系列（决策 26），
# 故素材候选分里 waist 略高于 head；unknown 不奖不罚。
TIER_SCORE = {"waist": 1.2, "head": 1.0, "unknown": 0.6}
TEARDOWN_FIELDS = ["hook_type", "duration_structure", "title_formula",
                   "cover_layout", "music_beat_points", "comment_triggers"]
VIDEO_URL_RE = re.compile(
    r"(douyin\.com/video/|iesdouyin\.com/share/video/|"
    r"huya\.com/(?:video|material)/play/|bilibili\.com/video/|b23\.tv/)")
DOUYIN_ID_RE = re.compile(r"(?:douyin\.com/video/|share/video/)(\d+)")


def canonical_id(url):
    """与 sourcing/base.py 一致的规范 id 口径（抖音/虎牙/B站）。"""
    m = DOUYIN_ID_RE.search(url or "")
    if m:
        return f"douyin:{m.group(1)}"
    m = re.search(r"huya\.com/(?:video|material)/play/(\d+)", url or "")
    if m:
        return f"huya:{m.group(1)}"
    m = re.search(r"bilibili\.com/video/(BV[0-9A-Za-z]+)", url or "")
    if m:
        return f"bilibili:{m.group(1)}"
    from urllib.parse import urlparse
    p = urlparse(url or "")
    return f"{p.netloc}{p.path}".rstrip("/") or None


def source_kind(url):
    return "video_url" if VIDEO_URL_RE.search(url or "") else "reference_only"


def suggest_template(entry):
    """浪漫故事 vs 幽默反差口播（决策 6）。规则透明、可测。"""
    tags = entry.get("route_tags") or []
    text = " ".join(str(entry.get(f) or "") for f in
                    ("work_title", "hook_type", "teardown_notes"))
    romantic = (2 if "浪漫" in tags else 0) + \
        (1 if any(k in text for k in ("爱情", "安全感", "相爱", "遗憾", "心动")) else 0)
    humor = (2 if "幽默" in tags else 0) + (1 if "反差" in tags else 0) + \
        (1 if any(k in text for k in ("搞笑", "笑死", "名场面", "整活")) else 0)
    if romantic == 0 and humor == 0:
        return "humor" if "娱乐" in tags else "romantic"
    return "romantic" if romantic >= humor else "humor"


def _parse_day(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def score_entry(entry, velocity=None, latest_stats=None, route_boost=None):
    """模仿为先的基础分 + 播放/互动量级弱信号 + 可选增速验证加成。

    量级分封顶（播放≤0.9、赞藏≤0.6）：对标遴选要看播放/点赞/收藏
    最高梯队，但累计量不能盖过增速与可复刻性（用户热度定义=增速）。
    stats 未知记 0 不奖不罚。返回 (score, parts)。"""
    parts = {}
    parts["tier"] = TIER_SCORE.get(entry.get("tier"), 0.6)
    tags = entry.get("route_tags") or []
    # 学习环 route_boost 消费端（2026-12-21 接线）：校准产出必须能
    # 改变主候选排名，否则学习环是死胡同。无校准文件时 boost=1。
    boosts = [route_boost[t] for t in tags
              if route_boost and isinstance(route_boost.get(t), (int, float))]
    boost = sum(boosts) / len(boosts) if boosts else 1.0
    parts["route_match"] = round(0.3 * len(tags) * boost, 3)
    parts["route_boost_applied"] = round(boost, 4)
    known = sum(1 for f in TEARDOWN_FIELDS if entry.get(f))
    parts["teardown_completeness"] = round(0.9 * known / len(TEARDOWN_FIELDS), 3)
    followers = entry.get("followers")
    # 粉丝量级只作弱信号且封顶：报道数新旧不一，不能让大号碾压腰部可复刻性。
    parts["followers_log"] = (round(min(math.log10(followers) - 5, 2.5) * 0.2, 3)
                              if followers else 0.0)
    parts["source_availability"] = 0.8 if source_kind(entry["source_url"]) == "video_url" else -0.8
    # 无快照时回退拆解库 stats_snapshot（前30深拆实测播放/赞评转藏），
    # 否则量级分恒0、对标遴选失效；快照更新时以快照为准。
    stats = dict(entry.get("stats_snapshot") or {})
    stats.update({k: v for k, v in (latest_stats or {}).items() if v is not None})
    views = stats.get("views")
    parts["play_scale"] = (round(min(max(math.log10(views) - 4, 0.0), 3.0)
                                 * 0.3, 3) if views else 0.0)
    engage = (stats.get("likes") or 0) + (stats.get("saves") or 0)
    parts["engage_scale"] = (round(min(max(math.log10(engage) - 3, 0.0), 3.0)
                                   * 0.2, 3) if engage else 0.0)
    # 转化分（前30量化：赞播比中位3.16%，≥4%共8条优先复刻）：封顶0.3，
    # 只奖转化效率，不让累计量盖过增速。
    # 有播放+点赞实数就现算，防快照覆盖后旧 like_view_ratio 残留
    ratio = (stats["likes"] / views) if views and stats.get("likes") \
        else stats.get("like_view_ratio")
    parts["conversion"] = 0.3 if (ratio or 0) >= 0.04 else (
        0.15 if (ratio or 0) >= 0.03 else 0.0)
    parts["velocity"] = 0.0
    if velocity is not None:
        # 增速是辅助验证：加成封顶，不能盖过对标本身的选题判断。
        parts["velocity"] = round(min(velocity.get("score", 0.0), 6.0) * 0.25, 3)
    # route_boost_applied 只是透明标注（已乘进 route_match），不是加分项；
    # 2026-12-21 20:25 轮发现它被 sum 误计 +1.0/条（boost≠1 时还重复计）。
    total = sum(v for k, v in parts.items() if k != "route_boost_applied")
    return round(total, 3), parts


def platform_of(url):
    if "huya.com/material/" in (url or ""):
        return "huya_material"
    for name, pat in (("douyin", "douyin.com"), ("huya", "huya.com"),
                      ("bilibili", "bilibili.com")):
        if pat in (url or ""):
            return name
    return None


def normalize_creator(name):
    """创作者归一化键：拆解库里同一人有带不可见字符/798 后缀的多个
    写法（童锦程实测 7 种共 16 条），精确字符串匹配会让 3 天冷却与
    去重漏掉大半（2026-12-21 20:25 轮实测仅 5/16 被排除）。"""
    cleaned = "".join(
        ch for ch in str(name or "")
        if unicodedata.category(ch) not in ("Cf", "Mn", "Me")
        and not ("︀" <= ch <= "️"))
    cleaned = re.sub(r"[\s\-_·]+", "", cleaned)
    return re.sub(r"798$", "", cleaned)


def ip_family(entry):
    """单 IP 不超过半数产出（决策 18）的粗粒度家族键。"""
    text = f"{entry.get('creator', '')} {entry.get('work_title', '')}"
    person = normalize_creator(entry.get("creator"))
    # 童锦程即 798 系（history 记为童锦程798），无 798 字样也归 798 家族，
    # 否则主备可同为 798 圈却不触发多样性警告。
    if "798" in text or person == "童锦程":
        return "798"
    return person or entry.get("creator")


def build_candidates(teardowns, snapshots=None, history=None, registry=None,
                     now=None, cooldown_days=3, min_base_views=1000,
                     known_blockers=None, route_boost=None,
                     local_source_ids=None):
    """生成候选队列。返回 {queue, observation, excluded} 三个车道。

    - queue: 可推进（取源/找素材/剪辑）的候选，按分排序；
    - observation: 增速快照显示基数太小（决策 10 最低基数门槛）；
    - excluded: 已用源（一个源只剪一次，决策 22）或同人物冷却期内。
    """
    now = now or datetime.now(timezone.utc)
    velocity_by_id, latest_stats = {}, {}

    def _keys(wid):
        wid = str(wid)
        keys = {wid}
        m = DOUYIN_ID_RE.search(wid)
        raw = m.group(1) if m else (wid.split("douyin:")[-1]
                                    if wid.startswith("douyin:") else
                                    wid if wid.isdigit() else None)
        if raw:
            keys |= {raw, f"douyin:{raw}",
                     f"https://www.douyin.com/video/{raw}"}
        return keys

    if snapshots:
        from candqueue.heat_engine import rank as heat_rank
        ranked, _skipped = heat_rank(snapshots)
        for r in ranked:
            for k in _keys(r["work_id"]):
                velocity_by_id[k] = r
        for snap in snapshots:
            for k in _keys(snap.get("canonical_id") or snap["work_id"]):
                if k not in latest_stats or \
                        snap["ts"] >= latest_stats[k]["ts"]:
                    latest_stats[k] = snap
    used_sources, recent_creators = set(), {}
    for h in history or []:
        if h.get("source_url"):
            used_sources.add(h["source_url"])
        cid = canonical_id(h.get("source_url") or "")
        if cid:
            used_sources.add(cid)
        when = _parse_day(h.get("published_at") or h.get("used_at") or h.get("date"))
        person = normalize_creator(h.get("creator"))
        if person and when:
            if person not in recent_creators or when > recent_creators[person]:
                recent_creators[person] = when
    ready_sources = {r.get("canonical_id") for r in (registry or [])
                     if r.get("success") and r.get("canonical_id")}
    # 本地已缓存原片（data/sources/*.mp4）同样算已取源：registry 只记了
    # 21 条，缓存池实有 61 条，不认缓存会把 next_action 误报 fetch_source，
    # 诱发重复取源浪费护栏（2026-12-21 20:25 轮实测队列 34 条本地已有）。
    ready_sources |= set(local_source_ids or ())

    queue, observation, excluded = [], [], []
    for entry in teardowns:
        url = entry["source_url"]
        cid = canonical_id(url)
        velocity = velocity_by_id.get(cid) or velocity_by_id.get(url)
        latest = latest_stats.get(cid) or latest_stats.get(url)
        score, parts = score_entry(entry, velocity, latest, route_boost=route_boost)
        template = suggest_template(entry)
        kind = source_kind(url)
        # known_blockers 里抖音条目写的是「已打通…」状态说明而非阻塞，
        # 原样当 blocker 会让全部抖音 fetch_source actionable=False、
        # pick_daily 跳过队列前列去选低位条目（20:25 轮实测主选第 31 位）。
        raw_blocker = (known_blockers or {}).get(platform_of(url))
        fetch_note = raw_blocker if (raw_blocker or "").startswith("已打通") else None
        fetch_blocker = None if fetch_note else raw_blocker
        cand = {
            "candidate_id": "cand_" + hashlib.sha1(
                f"{entry['creator']}|{url}".encode()).hexdigest()[:10],
            "creator": entry["creator"], "tier": entry.get("tier"),
            "work_title": entry.get("work_title"), "source_url": url,
            "canonical_id": cid, "source_kind": kind,
            "platform": platform_of(url), "ip_family": ip_family(entry),
            "fetch_blocker": fetch_blocker, "fetch_note": fetch_note,
            "local_source_cached": bool(cid and cid in ready_sources),
            "route_tags": entry.get("route_tags") or [],
            "template": template,
            "suggested_duration_s": 20 if template == "romantic" else 45,
            "replicate": {  # 复刻结构与选题，不复刻成片（决策 25）
                "hook_type": entry.get("hook_type"),
                "title_formula": entry.get("title_formula"),
                "duration_structure": entry.get("duration_structure"),
                "cover_layout": entry.get("cover_layout"),
                "music_beat_points": entry.get("music_beat_points"),
                "comment_triggers": entry.get("comment_triggers"),
            },
            "score": score, "score_parts": parts,
            "velocity_status": "verified" if velocity else "unverified",
            "velocity": ({"score": velocity["score"],
                          "velocity_per_hour": velocity["velocity_per_hour"],
                          "acceleration": velocity["acceleration"],
                          "cumulative_views": velocity.get("cumulative_views"),
                          "engagement_ratio_of_new_views":
                              velocity.get("engagement_ratio_of_new_views"),
                          # METRICS 键增速构成，发布登记抄为 velocity_parts，
                          # 否则学习环指标权重无源（2026-12-21 审计）
                          "score_parts": velocity.get("score_parts")}
                         if velocity else None),
            "play_count": (latest or entry.get("stats_snapshot") or {}).get("views"),
            "stats_latest": ({m: (latest or entry.get("stats_snapshot")).get(m)
                              for m in ("views", "likes", "comments", "shares",
                                        "saves", "ts")}
                             if (latest or entry.get("stats_snapshot")) else None),
            "followers_known": entry.get("followers") is not None,
        }
        if url in used_sources or (cid and cid in used_sources):
            cand["exclude_reason"] = "源已用过：一个源只剪一次（决策22）"
            excluded.append(cand)
            continue
        last = recent_creators.get(normalize_creator(entry["creator"]))
        if last and (now - last).total_seconds() < cooldown_days * 86400:
            # 冷却例外：新增速爆发（决策22）——须有已验证增速且加速度明显，
            # 且在候选上显式标记，确认包里要说明。
            accel = max((velocity or {}).get("acceleration", {}).values(),
                        default=0)
            if velocity and accel >= 2.0:
                cand["cooldown_override"] = "新增速爆发，突破3天冷却（决策22，确认包需标注）"
            else:
                cand["exclude_reason"] = (
                    f"同人物 {cooldown_days} 天冷却期内（上次 {last.date()}，决策22）")
                excluded.append(cand)
                continue
        base = (latest or {}).get("views")
        if base is not None and base < min_base_views:
            cand["observation_reason"] = (
                f"播放基数 {int(base)} < {min_base_views}，进观察区（决策10）")
            observation.append(cand)
            continue
        if cid and cid in ready_sources:
            cand["next_action"] = "edit_from_fetched_source"
        elif kind == "video_url":
            cand["next_action"] = "fetch_source"
        else:
            cand["next_action"] = "find_material_from_reference"
        cand["actionable"] = cand["next_action"] == "edit_from_fetched_source" or (
            cand["next_action"] == "fetch_source" and not cand["fetch_blocker"])
        queue.append(cand)
    for lane in (queue, observation, excluded):
        lane.sort(key=lambda c: c["score"], reverse=True)
    return {"queue": queue, "observation": observation, "excluded": excluded}


def pick_daily(queue):
    """每日 1 主 + 1 备（决策 21）：备选优先换人物、换模板，避免同 IP 占满（决策 18）。"""
    if not queue:
        return {"primary": None, "backup": None, "status": "empty"}
    actionable = [c for c in queue if c.get("actionable")]
    pool = actionable or queue
    primary = pool[0]
    rest = [c for c in pool if c is not primary]
    backup = next((c for c in rest
                   if c.get("ip_family") != primary.get("ip_family")
                   and c["template"] != primary["template"]), None) \
        or next((c for c in rest
                 if c.get("ip_family") != primary.get("ip_family")), None) \
        or (rest[0] if rest else None)
    # 2026-12-21首日主备同为童锦程/同模板被驳回:同IP同模板不再静默
    # 当正常备选,必须显式警告,优先扩素材池换IP/换模板(决策18/21)。
    warning = None
    if backup and backup.get("ip_family") == primary.get("ip_family"):
        warning = ("主备同IP家族"
                   + ("且同模板" if backup["template"] == primary["template"] else "")
                   + ":多样性不足,应扩素材池换IP/换模板后再送确认")
    return {"primary": primary, "backup": backup,
            "status": "ready" if actionable else "no_actionable_candidate",
            "actionable_count": len(actionable),
            "diversity_warning": warning}


def load_jsonl(path):
    if not path:
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
