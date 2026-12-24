"""高光时刻判断 v4（2026-12-22，v3 盲测浪漫子集失败后机制改版）。

依据：hidden_files/highlight-v3/romance-diagnosis.md（浪漫 LLM
2/21，候选池缺真值 7/21、提示压制立题型真值致晚选、子类型混杂）
与 judge-stability.md（双判 Borda 唯一增命中、分歧是强不确定信号、
独立打乱才测真一致率）。常数全部结构先验，未在已揭盲集调参拟合；
2026-12-24 起供生产定秒（渲染前判读决策，分歧/低置信回退 B1，
见 highlight_production 与 judge-sync-design）。

机制：
1. 子类型路由：话语结构信号（说话人数、desc 与正文重合、分句长度
   分布）+ 品类 → romance_thesis_monologue（立题命题型）/
   romance_close_monologue（独白收束型）/ romance_reading（朗读型）/
   lianmai_reaction（连麦反应型）/ humor_contrast（幽默反差）/
   performance / monologue_close。各子类型独立判读提示。
2. 浪漫删「立题句不得第一」：双轨判读——先标每候选立题/展开/
   收束，再同类内比命题强度与独立成段性；立题句与 desc/标题同句
   为强证据（创作者自选钩子）。desc 同源增益须单独报无 desc 消融
   （packet 带 desc 标记，调用方消融时传 desc=None）。
3. 候选 span 化：相邻分句合并至语义完整命题 span（悬空结尾、
   无标点短碎片、指代/连词续接），锚点 onset=span 首句起点、
   anchor=span 完成点；ASR 碎片先重组再进池，消「差一句」近失。
4. 提名分段配额：全片分 3–4 段各提名，池大小随时长挂钩
   （≤35s:12 / ≤60s:16 / >60s:20），保证时间覆盖，治长片/连麦
   top12 提名结构性失效。oracle_coverage() 供预注册池召回门。
5. 双判读者集成：A/B 独立打乱 seed + 字母重映射，互不见排名/
   规则分；同峰共识定秒；分歧互入 top3 → Borda 融合标
   low_consensus；硬分歧/弃权/低置信 → 第三判裁决（2/3 多数峰
   胜，三方各异弃权 recall_pool）。confidence 不作仲裁权重。
6. 结构弃权：浪漫池内无 desc 对齐命题且无完整 span → 回退
   recall_pool 并标注，不硬选收束句（置信与命中无关，弃权看结构）。
"""
import copy
import json
import math
import re
import statistics

from editing import highlight_v2 as _v2
from editing import highlight_v3 as _v3

LLM_MIN_CONFIDENCE = _v3.LLM_MIN_CONFIDENCE
SAME_PEAK_TOL_S = 1.5          # 同峰容差（judge-stability 预注册建议）
POOL_SIZE_BY_DURATION = ((35, 12), (60, 16), (float("inf"), 20))
SEGMENTS_BY_DURATION = ((35, 3), (float("inf"), 4))

_DANGLING_END = _v3._DANGLING_END
_CONTINUATION_START = re.compile(
    r"^(所以|但是|然后|因为|就是|其实|而且|结果|而是|才是|就是说|"
    r"这|那|它|他|她|他们|她们|这样|那样)")
_TERMINAL_PUNCT = ("。", ".", "！", "!", "？", "?")


# ---------- 候选 span 化 ----------
def merge_spans(clauses, max_span_chars=42, max_span_s=12.0):
    """相邻分句 → 完整命题 span。合并条件（任一，结构规则）：
    前句悬空结尾（连词/的话…）；前句无终止标点且短（<8 字碎片）；
    后句以续接词开头且前句无终止标点。说话人变化不合并。
    span 上限字数/秒数防整段吞并。返回新分句列表，带
    clause_idxs/span_text，start/end/punct 取首尾句。"""
    spans = []
    for idx, c in enumerate(clauses or []):
        if spans and _should_merge(spans[-1], c, max_span_chars,
                                   max_span_s):
            s = spans[-1]
            s["end"] = c["end"]
            s["text"] = s["text"] + c["text"]
            s["punct"] = c.get("punct", "")
            s["clause_idxs"].append(idx)
        else:
            spans.append({"start": c["start"], "end": c["end"],
                          "text": c["text"], "punct": c.get("punct", ""),
                          "speaker": c.get("speaker"),
                          "clause_idxs": [idx]})
    for s in spans:
        s["span_text"] = s["text"]
        if s.get("speaker") is None:
            s.pop("speaker", None)
    return spans


def _should_merge(prev_span, nxt, max_chars, max_s):
    if prev_span.get("speaker") is not None \
            and nxt.get("speaker") is not None \
            and prev_span["speaker"] != nxt["speaker"]:
        return False
    if len(prev_span["text"]) + len(nxt["text"]) > max_chars:
        return False
    if nxt["end"] - prev_span["start"] > max_s:
        return False
    if nxt["start"] - prev_span["end"] > 1.5:
        return False                      # 长停顿是段落边界，不合并
    prev_text = prev_span["text"]
    if _DANGLING_END.search(prev_text):
        return True
    if prev_span.get("punct") in _TERMINAL_PUNCT:
        return False
    if len(prev_text) < 8:
        return True                       # ASR 碎片重组
    if _CONTINUATION_START.search(nxt["text"]):
        return True
    return False


# ---------- 子类型路由 ----------
def route_subtype(category, clauses, duration_s, desc=None):
    """话语结构路由，返回 (subtype, signals)。不用真值、不用品类
    一刀切：说话人数、desc 重合、分句长度分布为可观测信号。"""
    clauses = clauses or []
    speakers = {c.get("speaker") for c in clauses
                if c.get("speaker") is not None}
    lengths = [len(c["text"]) for c in clauses] or [0]
    median_len = statistics.median(lengths)
    anchor = _v2.desc_anchor_text(desc)
    desc_overlap = max((_v2._dice(anchor, c["text"]) for c in clauses),
                       default=0.0) if anchor else 0.0
    signals = {"speakers": len(speakers),
               "median_clause_chars": median_len,
               "desc_overlap": round(desc_overlap, 3),
               "desc_present": bool(anchor)}
    if category == "performance":
        return "performance", signals
    if len(speakers) >= 2:
        return "lianmai_reaction", signals
    if category in ("humor", "comedy", "funny"):
        return "humor_contrast", signals
    if category in ("romantic", "romance", "emotion", "emotional"):
        if desc_overlap >= _v2.DESC_ANCHOR_DICE:
            return "romance_thesis_monologue", signals
        # 朗读型：长分句、低碎片（文案朗读/独白长句结构先验）
        if median_len >= 16:
            return "romance_reading", signals
        return "romance_close_monologue", signals
    return "monologue_close", signals


# ---------- 分段配额提名 ----------
def pool_size_for(duration_s):
    for limit, size in POOL_SIZE_BY_DURATION:
        if duration_s <= limit:
            return size
    return 20


def quota_pool(scored_pool, duration_s, pool_size=None):
    """分段配额提名：全片分段各提名保证时间覆盖，段内按规则序，
    配额余量与空段名额由全片规则序回填。返回池（规则序）+
    每候选 segment_id。scored_pool 须已按规则序（v3 scored_pool）。"""
    pool_size = pool_size or pool_size_for(duration_s or 0)
    n_seg = next(n for limit, n in SEGMENTS_BY_DURATION
                 if (duration_s or 0) <= limit)
    seg_len = (duration_s or 0) / n_seg if duration_s else 0

    def seg_of(c):
        if not seg_len:
            return 0
        return min(int(c["onset_s"] // seg_len), n_seg - 1)

    quota = math.ceil(pool_size / n_seg)
    picked, per_seg = [], {}
    for c in scored_pool:                 # 第一遍：段配额
        if len(picked) >= pool_size:
            break
        s = seg_of(c)
        if per_seg.get(s, 0) < quota:
            picked.append({**c, "segment_id": s})
            per_seg[s] = per_seg.get(s, 0) + 1
    if len(picked) < pool_size:           # 回填：全片规则序
        chosen = {id(c) for c in picked}
        # picked 是副本，用 onset+proposition 判重
        keys = {(c["onset_s"], c["proposition"]) for c in picked}
        for c in scored_pool:
            if len(picked) >= pool_size:
                break
            if (c["onset_s"], c["proposition"]) not in keys:
                picked.append({**c, "segment_id": seg_of(c)})
                keys.add((c["onset_s"], c["proposition"]))
    order = {(c["onset_s"], c["proposition"]): i
             for i, c in enumerate(scored_pool)}
    picked.sort(key=lambda c: order[(c["onset_s"], c["proposition"])])
    return picked


def oracle_coverage(pool, truth_s, tol_s=SAME_PEAK_TOL_S):
    """预注册池召回门指标：真值是否在池内候选 onset ±tol 内。
    仅供盲测审计，生产不用真值。"""
    return any(abs(c["onset_s"] - truth_s) <= tol_s for c in pool)


# ---------- v4 主评分（span 化 + 配额池） ----------
def score_candidates_v4(duration_s, segments=None, rms=None,
                        frame_diff=None, laugh_feat=None,
                        category="mixed", top_n=3, event_windows=None,
                        desc=None, extra_laugh_onsets=None):
    """span 化后走 v3 评分，提名池改分段配额。result 兼容 v3
    packet 接口（rerank_pool=配额池），另带 subtype/span 信息。"""
    clauses = list(segments or [])
    subtype, route_signals = route_subtype(category, clauses,
                                           duration_s, desc)
    spans = merge_spans(clauses)
    result = _v3.score_candidates_v3(
        duration_s, segments=spans, rms=rms, frame_diff=frame_diff,
        laugh_feat=laugh_feat, category=category, top_n=top_n,
        event_windows=event_windows, desc=desc, rerank=False,
        extra_laugh_onsets=extra_laugh_onsets)
    pool = quota_pool(result.get("scored_pool") or [], duration_s)
    for c in pool:                        # span 元信息回填
        i = c.get("clause_idx")
        if i is not None and 0 <= i < len(spans):
            c["span_clause_idxs"] = spans[i]["clause_idxs"]
            c["span_text"] = spans[i]["span_text"]
    result["rerank_pool"] = pool
    result["subtype"] = subtype
    result["route_signals"] = route_signals
    result["spans"] = [{"start": s["start"], "end": s["end"],
                        "text": s["text"],
                        "clause_idxs": s["clause_idxs"]} for s in spans]
    result["pool_size"] = len(pool)
    # 结构弃权：浪漫池内无 desc 对齐且无完整 span → 不硬选
    if subtype.startswith("romance") and pool \
            and not any(c.get("desc_anchor") for c in pool) \
            and not any(c.get("complete") for c in pool):
        result["abstain"] = True
        result["abstain_reasons"] = list(
            result.get("abstain_reasons") or []) + \
            ["romance_no_aligned_or_complete_span"]
        result["route_decision"] = "recall_pool"
    result["note"] = ("v4: span化候选+分段配额池+子类型路由；"
                      "onset=span首句起点，anchor=span完成点；"
                      "新盲测须报oracle池召回与desc消融")
    return result


# ---------- 子类型判读提示 ----------
_CRITERIA = {
    "romance_thesis_monologue": (
        "浪漫独白双轨判读：先把每候选标为立题/展开/收束哪一类"
        "（labels 字段），再排序。立题命题句本身可以是高光，"
        "不得因「立题句」降级；同类内比命题强度、具体性与独立"
        "成段性。立题句与标题/描述同句或近同句是强证据"
        "（创作者自选钩子）。展开句无独立命题时靠后。"
        "收束句须有命题增量，仅「最像结尾」不构成高光。"),
    "romance_close_monologue": (
        "浪漫独白双轨判读：先标立题/展开/收束（labels 字段），"
        "再排序。立题命题句可以是高光，不得因立题降级；"
        "同类内比命题强度与独立成段性。收束句看命题是否落地"
        "增量，仅语气收尾不构成高光；展开碎片靠后。"),
    "romance_reading": (
        "浪漫朗读判读：候选为完整命题 span。比命题完整性、"
        "情感落点与独立成段性；立题句与收束句同等竞争，"
        "不得因立题降级，也不得只选最像结尾的句子。"
        "意象句须有命题落点才靠前。"),
    "lianmai_reaction": (
        "连麦反应判读：payoff 是表态/反转/异人反应落地。"
        "判据：setup 是否成立（提问/铺垫/指代）；本句表态或"
        "反转是否落地；after 是否有异人反应/笑声/收束佐证。"
        "择偶条件罗列、闲聊流水、整活句无表态落点时靠后。"),
    "humor_contrast": (
        "幽默反差判读：setup→punchline 结构。判据：setup 是否"
        "成立；本句 punchline/反转是否落地（非立题、铺垫、"
        "悬空碎片）；after 是否有笑声/反应佐证；命题是否具体。"
        "立题句命题词再强，若无反转落地不得排第一。"),
    "performance": (
        "表演判读：payoff 是表演崩塌/反应峰值。比反应强度、"
        "笑声紧随与独立成段性；无反应佐证的命题句靠后。"),
    "monologue_close": (
        "独白判读：先标立题/展开/收束（labels 字段），再同类内"
        "比命题强度与独立成段性；立题句不因立题降级。"),
}


def build_packet_v4(result, duration_s=None, desc=None, seed=None):
    """配额池匿名打包（复用 v3 匿名化），packet 带 subtype。
    desc=None 即无 desc 消融臂，须单独报。"""
    packet, mapping = _v3.build_llm_packet(
        result, category=result.get("category"),
        duration_s=duration_s, desc=desc, seed=seed)
    packet["subtype"] = result.get("subtype", "monologue_close")
    packet["desc_ablation"] = desc is None
    return packet, mapping


def render_prompt_v4(packet):
    subtype = packet.get("subtype", "monologue_close")
    criteria = _CRITERIA.get(subtype, _CRITERIA["monologue_close"])
    return (
        "你是短视频高光时刻判读者。下面是同一条视频的候选 span 池"
        "（字母匿名、顺序已打乱），每条含 setup_text（前文）、"
        "proposition（候选完整命题 span）、after_text（后文）"
        "与起止秒。\n"
        f"子类型：{subtype}；时长：{packet.get('duration_s')}s；"
        f"标题/描述：{packet.get('desc') or '（无）'}\n"
        f"{criteria}\n"
        "若池内无完整高光，abstain 置 true，不要硬选。\n"
        "只输出一个 JSON 对象，不要解释性文字："
        '{"ranking": ["<字母>", ...], '
        '"labels": {"<字母>": "立题/展开/收束"}, '
        '"confidence": 0到1的小数, "abstain": true或false, '
        '"top1_reason": "一句话理由"}。'
        "ranking 必须恰好包含全部候选字母各一次，按高光强度降序。\n"
        + json.dumps(packet["candidates"], ensure_ascii=False, indent=1))


def parse_ranking_v4(raw, packet):
    """v3 严格解析 + labels 校验（可选字段，字母须在池内）。"""
    parsed = _v3.parse_llm_ranking(raw, packet)
    data = raw if isinstance(raw, dict) else {}
    labels = data.get("labels") or {}
    if labels:
        letters = {c["letter"] for c in packet["candidates"]}
        if not isinstance(labels, dict) \
                or not set(labels) <= letters \
                or not all(isinstance(v, str) for v in labels.values()):
            raise ValueError(f"labels 非法: {labels!r}")
    parsed["labels"] = labels
    return parsed


# ---------- 双判读者集成 ----------
def _candidate_key(cand):
    return (cand.get("onset_s"), cand.get("anchor_s"),
            cand.get("proposition"))


def _judge_once(result, judge_fn, duration_s, desc, seed):
    """单判读：独立打乱 packet → 解析 → 排名映射回候选 key 序。"""
    packet, mapping = build_packet_v4(result, duration_s=duration_s,
                                      desc=desc, seed=seed)
    raw = judge_fn(packet, render_prompt_v4(packet))
    parsed = parse_ranking_v4(raw, packet)
    ranked_keys = [_candidate_key(mapping["letters"][letter])
                   for letter in parsed["ranking"]]
    return {"packet": packet, "mapping": mapping, "parsed": parsed,
            "ranked_keys": ranked_keys}


def _borda(rankings_keys):
    """全排名 Borda 融合（等权，confidence 不作权重）。"""
    scores = {}
    for keys in rankings_keys:
        n = len(keys)
        for rank, key in enumerate(keys):
            scores[key] = scores.get(key, 0) + (n - rank)
    return sorted(scores, key=lambda k: -scores[k]), scores


def _same_peak(key_a, key_b, tol=SAME_PEAK_TOL_S):
    return key_a == key_b or abs((key_a[0] or 0) - (key_b[0] or 0)) <= tol


def _apply_fused(result, fused_keys, pool_by_key, top_n, abstain,
                 reasons, ensemble):
    out = copy.deepcopy(result)
    ranked = [dict(pool_by_key[k]) for k in fused_keys
              if k in pool_by_key]
    duration_s = ensemble.get("duration_s") or 0
    min_gap = max(4.0, min(duration_s * 0.08, 12.0)) if duration_s else 4.0
    picked, used_seg = [], set()
    for c in ranked:
        if len(picked) >= top_n:
            break
        if c.get("segment_id") in used_seg and len(ranked) > top_n:
            continue
        if all(abs(c["anchor_s"] - p["anchor_s"]) >= min_gap
               for p in picked):
            picked.append(c)
            used_seg.add(c.get("segment_id"))
    if len(picked) < top_n:
        for c in ranked:
            if len(picked) >= top_n:
                break
            if c not in picked and all(
                    abs(c["anchor_s"] - p["anchor_s"]) >= min_gap
                    for p in picked):
                picked.append(c)
    if not picked:
        abstain = True
        reasons = reasons + ["no_candidate"]
    for c in picked:
        c["confidence"] = "low" if abstain else "medium"
    out["candidates"] = picked
    out["llm_ranked_pool"] = ranked
    out["abstain"] = abstain
    out["abstain_reasons"] = reasons
    out["route_decision"] = "recall_pool" if abstain else "定秒"
    out["ensemble"] = ensemble
    return out


def rerank_dual_judge(result, judge_a, judge_b, judge_c=None,
                      duration_s=None, desc=None, seed=0, top_n=3,
                      third_on="hard_disagreement",
                      min_confidence=LLM_MIN_CONFIDENCE):
    """双判读者集成编排（零付费，judge 由生产方注入 agent 判读）。

    A/B 独立打乱（seed / seed+7919）字母重映射，互不见排名。
    - 同峰且双方非弃权、置信达标 → 共识，Borda 融合定秒；
    - 分歧互入 top3 → Borda 定秒标 low_consensus
      （third_on="any_disagreement" 时改派第三判）；
    - 硬分歧（top1 不互入 top3）/任一弃权/低置信 → 第三判
      （seed+104729）；三方 top1 两两同峰者胜（2/3 多数峰），
      三方各异 → 弃权 recall_pool；无第三判或第三判失败 →
      弃权，不回填 B1/规则定秒充数。
    - 单判读失败 → 另一判读单判降级标注；双失败 → 规则序回退。
    ensemble 字段记录 agreement/触发/判读次数供覆盖率审计。
    """
    pool = result.get("rerank_pool") or result.get("candidates") or []
    pool_by_key = {_candidate_key(c): c for c in pool}
    ensemble = {"duration_s": duration_s, "judges_called": 0,
                "agreement": None, "decision": None,
                "desc_ablation": desc is None,
                "subtype": result.get("subtype")}
    if len(pool) < 2:
        out = copy.deepcopy(result)
        ensemble["decision"] = "skipped_single_or_empty"
        out["ensemble"] = ensemble
        return out
    if "romance_no_aligned_or_complete_span" in (
            result.get("abstain_reasons") or []):
        # 结构弃权优先于判读：池本身不合格，不派判读硬选
        out = copy.deepcopy(result)
        ensemble["decision"] = "structural_abstain"
        out["ensemble"] = ensemble
        return out

    judges = {}
    for name, fn, sd in (("a", judge_a, seed),
                         ("b", judge_b, seed + 7919)):
        ensemble["judges_called"] += 1
        try:
            judges[name] = _judge_once(result, fn, duration_s, desc, sd)
        except Exception as exc:
            judges[name] = {"error": f"{type(exc).__name__}: {exc}"}
    ok = {k: v for k, v in judges.items() if "ranked_keys" in v}
    ensemble["judge_errors"] = {k: v["error"] for k, v in judges.items()
                                if "error" in v}
    if not ok:
        out = copy.deepcopy(result)
        ensemble["decision"] = "fallback_rule_order"
        out["ensemble"] = ensemble
        return out
    if len(ok) == 1:                      # 单判降级，不伪造共识
        only = next(iter(ok.values()))
        ensemble["decision"] = "single_judge_degraded"
        abstain = only["parsed"]["abstain"] or (
            only["parsed"]["confidence"] is not None
            and only["parsed"]["confidence"] < min_confidence)
        reasons = ["llm_abstain"] if abstain else []
        return _apply_fused(result, only["ranked_keys"], pool_by_key,
                            top_n, abstain, reasons, ensemble)

    ja, jb = judges["a"], judges["b"]
    top_a, top_b = ja["ranked_keys"][0], jb["ranked_keys"][0]
    same = _same_peak(top_a, top_b)
    mutual_top3 = top_a in jb["ranked_keys"][:3] \
        and top_b in ja["ranked_keys"][:3]
    weak = any(j["parsed"]["abstain"] or (
        j["parsed"]["confidence"] is not None
        and j["parsed"]["confidence"] < min_confidence)
        for j in (ja, jb))
    ensemble["agreement"] = "same_peak" if same else "disagree"
    ensemble["mutual_top3"] = mutual_top3
    fused, borda_scores = _borda([ja["ranked_keys"], jb["ranked_keys"]])
    ensemble["borda_top_gap"] = (
        borda_scores[fused[0]] - borda_scores[fused[1]]
        if len(fused) > 1 else None)

    if same and not weak:
        ensemble["decision"] = "consensus"
        return _apply_fused(result, fused, pool_by_key, top_n,
                            False, [], ensemble)
    if not same and mutual_top3 and not weak \
            and third_on != "any_disagreement":
        ensemble["decision"] = "borda_low_consensus"
        return _apply_fused(result, fused, pool_by_key, top_n,
                            False, ["low_consensus"], ensemble)

    # 硬分歧/弱判读 → 第三判裁决
    if judge_c is None:
        ensemble["decision"] = "abstain_no_third_judge"
        return _apply_fused(result, fused, pool_by_key, top_n, True,
                            ["judge_disagreement_no_third"], ensemble)
    ensemble["judges_called"] += 1
    try:
        jc = _judge_once(result, judge_c, duration_s, desc, seed + 104729)
    except Exception as exc:
        ensemble["judge_errors"]["c"] = f"{type(exc).__name__}: {exc}"
        ensemble["decision"] = "abstain_third_judge_failed"
        return _apply_fused(result, fused, pool_by_key, top_n, True,
                            ["third_judge_failed"], ensemble)
    tops = [top_a, top_b, jc["ranked_keys"][0]]
    majority = any(_same_peak(tops[i], tops[j])
                   for i in range(3) for j in range(i + 1, 3))
    fused3, _ = _borda([ja["ranked_keys"], jb["ranked_keys"],
                        jc["ranked_keys"]])
    if not majority:
        ensemble["decision"] = "abstain_three_way_disagreement"
        return _apply_fused(result, fused3, pool_by_key, top_n, True,
                            ["three_way_disagreement"], ensemble)
    ensemble["decision"] = "third_judge_majority"
    weak_c = jc["parsed"]["abstain"] or (
        jc["parsed"]["confidence"] is not None
        and jc["parsed"]["confidence"] < min_confidence)
    return _apply_fused(result, fused3, pool_by_key, top_n,
                        bool(weak and weak_c),
                        ["low_consensus"] if weak else [], ensemble)
