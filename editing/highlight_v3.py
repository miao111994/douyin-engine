"""高光时刻判断 v3（2026-12-22，盲测 FAIL 后机制改版）。

v2.1 盲测 n=44 判定 FAIL：候选生成没失败（真值最近候选 ±1.5s 内
42/44），排序失败且随时长恶化（≥60s 命中 0/24，有符号中位 −6.52s）。
诊断见 hidden_files/highlight-v3/diagnosis.md，GitHub 机制审计见
github-mechanisms.md（只借思想独立重实现，不抄 AGPL 代码）。

v3 按实验顺序实现的机制（常数全部为先验/结构论证，未在盲测集上
回调拟合；拟合集与盲测集只作回归观察）：

1. 漏斗两级筛选 + temporal NMS 跨峰：长片先用廉价信号做窗口提名
   （文本命题密度+响度/画面突出+笑声），第二级只在提名窗口内精排
   定秒；窗口外候选只进召回池。top3 优先来自不同峰（不同提名窗），
   治长片全片同台竞争与 top3 挤同一早期峰。
2. setup/payoff 完整性门控：候选后 6s 内须有 payoff/反应/收束证据
   （笑声、反应句、停顿收尾、话题转场、片尾）；结尾悬空（连词收尾、
   疑问无答、指代悬空）的孤立命题句降级，不得压过完整候选定秒。
   anchor 改 payoff 完成点（分句结束时刻），onset_s 保留分句首
   token 供剪辑 setup 起点；emphasis 落完成点附近。
3. 文本去饱和：特征按片内基线率缩放（出现率越高单次命中价值越低，
   保留 0.25 地板），取消百分位满格保证，绝对分主导、百分位只作
   0.01 量级 tie-break。评分窗口与锚点解耦：±1 分句窗口算特征，
   锚点仍落 payoff 分句。
4. 篇章进展特征：主题复现（与前文分句的 bigram 相似）+ 同主题最后
   一次出现 + 其后收束（停顿/转场/片尾），替代位置常数。首现立题
   句复现分 = 0，收束复现句得满——治偏早与选晚两头。
5. 说话人轮次：clauses 可带 speaker 标签（本地 diarization 见
   diarize_local，sherpa-onnx pyannote 分割 + 3D-Speaker 声纹，
   模型在 ~/.cache/rea-video/models，零付费）。异人反应紧随
   （payoff 后 3s 内他人短反应/笑声）加分；候选窗说话人切换过密
   （tangle）惩罚；无标签时如实标 speaker_status=missing，不伪造。
6. 弃权路由：最佳分低、与次名差距小、无完整候选或 tangle 过高时
   abstain=True、route=recall_pool，输出 B0 信号峰 + 跨峰候选召回集
   供下游/人工选，不强行定秒。desc 锚点降级为小证据加成，不再
   硬门置顶（盲测命中 1/44 零增益）。

子类型路由按输入侧可观测属性：说话人数 ≥2 → lianmai_reaction；
时长 ≤35s → short_segment；其余 monologue_close。路由只调特征组
先验权重，不看真值。

7. LLM listwise 重排接口（第四步）：rerank_llm 把 top12 候选池
   匿名化打包给 agent 判读（零付费），排名严格校验后回填定秒，
   弃权与 LLM 置信对齐，判读失败回退规则重排原序。生产调用
   方式见 hidden_files/highlight-v3/step4-interface.md。
"""
import copy
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from editing import highlight_v2 as _v2

# 先验权重（结构论证：文本仍是主证据但不再独大；完整性/进展是
# payoff 定义性结构；反应是现场证据；信号路只投票）。
ROUTE_WEIGHTS = {
    "monologue_close": {"text": 0.42, "completeness": 0.20,
                        "progress": 0.18, "reaction": 0.08,
                        "signal": 0.05, "pause": 0.07},
    "lianmai_reaction": {"text": 0.32, "completeness": 0.20,
                         "progress": 0.10, "reaction": 0.24,
                         "signal": 0.08, "pause": 0.06},
    "short_segment": {"text": 0.46, "completeness": 0.20,
                      "progress": 0.12, "reaction": 0.10,
                      "signal": 0.05, "pause": 0.07},
    "performance": {"text": 0.12, "completeness": 0.10,
                    "progress": 0.05, "reaction": 0.45,
                    "signal": 0.23, "pause": 0.05},
}
DESC_EVIDENCE_BONUS = 0.05      # desc 降级：证据之一，非硬门
ABSTAIN_SCORE_MIN = 0.22  # 与完整性无常数分后的总分尺度匹配        # 最佳总分低于此弃权
ABSTAIN_MARGIN_MIN = 0.02       # 与次名（异峰）差距低于此弃权
TANGLE_PER_MIN = 10.0           # 说话人切换/分钟上限（借 hotclip 思想）

_DANGLING_END = re.compile(r"(因为|所以|但是|然后|就是|如果|虽然|而且|"
                           r"的话|的时候|之后|之前)$")
_REACTION_WORD = re.compile(r"哈哈+|呵呵|笑死|绷不住|破防|哇|天呐|天哪|"
                            r"真的假的|不是吧|我去|卧槽|绝了|离谱")
_CLOSING_WORD = re.compile(r"就这样|到此|最后|总之|所以说|这就是|"
                           r"记住了|明白了吗|懂了吗|好了")


# ---------- 文本去饱和 ----------
def _desaturated_text(clauses):
    """逐分句去饱和文本分：特征权重 × 片内基线率缩放。

    窗口评分：分句 i 的特征取 i-1..i+1 窗口并集（payoff 语义跨
    分句），但窗口外分句特征打五折，避免 setup 借 payoff 特征。
    """
    idf = _v2._idf(clauses)
    raw_feats = []
    for c in clauses:
        _, feats = _v2.text_features(c, idf)
        # novelty 在长片奖励 ASR 错字（诊断机制 3）：砍半且短句不给
        if "novelty_idf" in feats:
            feats["novelty_idf"] = round(feats["novelty_idf"] * 0.5, 3) \
                if len(c["text"]) >= 5 else 0.0
        raw_feats.append(feats)
    n = max(len(clauses), 1)
    df = Counter()
    for feats in raw_feats:
        df.update(k for k, v in feats.items() if isinstance(v, (int, float)))
    scale = {}
    for k, c in df.items():
        rarity = math.log((n + 1) / (c + 1)) / math.log(n + 1) if n > 1 else 1.0
        scale[k] = 0.25 + 0.75 * rarity
    scores, notes = [], []
    for i, c in enumerate(clauses):
        merged = {}
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(clauses):
                factor = 1.0 if j == i else 0.35
                for k, v in raw_feats[j].items():
                    if isinstance(v, (int, float)):
                        merged[k] = max(merged.get(k, 0.0), v * factor)
        score = sum(v * scale.get(k, 1.0) for k, v in merged.items())
        if _v2._LAUGH_WORD.search(c["text"]):
            score *= 0.4
            merged["laugh_reaction_penalty"] = True
        scores.append(min(score, 0.85))
        notes.append({k: round(v, 3) if isinstance(v, float) else v
                      for k, v in merged.items()})
    return scores, notes, {k: round(v, 3) for k, v in scale.items()}


# ---------- 篇章进展 ----------
def _progress_scores(clauses, duration_s):
    """主题复现 + 最后出现 + 其后收束。首现立题句复现=0。"""
    out = []
    for i, c in enumerate(clauses):
        sims_before = [_v2._dice(c["text"], clauses[j]["text"])
                       for j in range(i)]
        recurrence = max(sims_before) if sims_before else 0.0
        sims_after = [_v2._dice(c["text"], clauses[j]["text"])
                      for j in range(i + 1, len(clauses))]
        is_last = not sims_after or max(sims_after) < 0.45
        closing = 0.0
        if i + 1 < len(clauses):
            gap = clauses[i + 1]["start"] - c["end"]
            if gap >= 0.8:
                closing = 1.0
            elif _CLOSING_WORD.search(clauses[i + 1]["text"]):
                closing = 0.7
        if duration_s and c["end"] >= 0.92 * duration_s:
            closing = max(closing, 0.8)
        rec = recurrence if 0.3 <= recurrence < 0.85 else 0.0
        score = 0.5 * min(rec / 0.6, 1.0) \
            + (0.3 if is_last and rec >= 0.3 else 0.0) \
            + 0.2 * closing
        out.append((round(min(score, 1.0), 3),
                    {"recurrence": round(recurrence, 3),
                     "last_occurrence": bool(is_last),
                     "closing_after": closing}))
    return out


# ---------- 完整性门控 ----------
def _completeness(clauses, i, laugh_onset_ts, duration_s):
    """payoff 完整性 0..1 与悬空标记。证据窗：候选后 6s。"""
    c = clauses[i]
    evidence = []
    if any(c["start"] - 0.5 <= t <= c["end"] + 6.0
           for t in laugh_onset_ts):
        evidence.append("laugh_after")
    for j in range(i + 1, len(clauses)):
        nxt = clauses[j]
        if nxt["start"] - c["end"] > 6.0:
            break
        if _REACTION_WORD.search(nxt["text"]) and len(nxt["text"]) <= 14:
            evidence.append("reaction_after")
            break
        if _CLOSING_WORD.search(nxt["text"]):
            evidence.append("closing_after")
            break
    if i + 1 < len(clauses) and clauses[i + 1]["start"] - c["end"] >= 0.8:
        evidence.append("pause_after")
    if duration_s and c["end"] >= 0.92 * duration_s:
        evidence.append("clip_end")
    if c.get("punct") in ("！", "!"):
        evidence.append("exclamation_close")
    dangling = bool(_DANGLING_END.search(c["text"])) or (
        c.get("punct") in ("？", "?") and not evidence
        and not _v2._CONTRAST.search(c["text"]))
    score = min(0.20 + 0.30 * len(evidence), 1.0)  # 无证据不给常数分，完整性须有区分度
    if dangling:
        score = min(score, 0.3)
    return round(score, 3), evidence, dangling


# ---------- 漏斗窗口提名 ----------
def _nominate_windows(duration_s, clauses, text_scores, loud_n, visual_n,
                      laugh_onset_ts):
    """第一级：滑动窗廉价提名 + 窗口 NMS。短片全片即一窗。"""
    if duration_s <= 35 or not clauses:
        return [{"start": 0.0, "end": float(duration_s or 0), "score": 1.0}]
    win = 20.0
    step = 10.0
    windows = []
    t = 0.0
    while t < duration_s:
        end = min(t + win, duration_s)
        inside = [text_scores[i] for i, c in enumerate(clauses)
                  if t <= c["start"] < end]
        cheap = (max(inside) if inside else 0.0) \
            + 0.3 * _v2._window_mean(loud_n, t, end) \
            + 0.2 * _v2._window_mean(visual_n, t, end) \
            + (0.3 if any(t <= x < end for x in laugh_onset_ts) else 0.0)
        windows.append({"start": round(t, 2), "end": round(end, 2),
                        "score": round(cheap, 3)})
        t += step
    keep = min(6, max(2, math.ceil(duration_s / 30) + 1))
    picked = []
    for w in sorted(windows, key=lambda x: -x["score"]):
        if all(w["start"] >= p["end"] or w["end"] <= p["start"]
               for p in picked):
            picked.append(w)
        if len(picked) >= keep:
            break
    return sorted(picked, key=lambda x: x["start"])


def _window_id(windows, t):
    for idx, w in enumerate(windows):
        if w["start"] <= t < w["end"] or (idx == len(windows) - 1
                                          and t == w["end"]):
            return idx
    return -1


# ---------- 说话人轮次 ----------
def _speaker_features(clauses, i):
    """异人反应紧随 + tangle。无 speaker 标签返回 None（如实缺失）。"""
    if not any(c.get("speaker") is not None for c in clauses):
        return None
    c = clauses[i]
    spk = c.get("speaker")
    other_reaction = 0.0
    for j in range(i + 1, len(clauses)):
        nxt = clauses[j]
        if nxt["start"] - c["end"] > 3.0:
            break
        if nxt.get("speaker") is not None and nxt["speaker"] != spk \
                and (len(nxt["text"]) <= 14
                     or _REACTION_WORD.search(nxt["text"])):
            other_reaction = 1.0
            break
    win = [x for x in clauses
           if c["start"] - 15 <= x["start"] <= c["end"] + 15
           and x.get("speaker") is not None]
    switches = sum(1 for a, b in zip(win, win[1:])
                   if a["speaker"] != b["speaker"])
    span_min = max((win[-1]["end"] - win[0]["start"]) / 60.0, 0.1) \
        if len(win) >= 2 else 0.5
    tangle = switches / span_min
    return {"speaker": spk, "other_reaction": other_reaction,
            "tangle_per_min": round(tangle, 2),
            "tangle_penalty": round(min(max(tangle - TANGLE_PER_MIN, 0)
                                        / TANGLE_PER_MIN, 0.5), 3)}


def diarize_local(audio_path, num_speakers=-1):
    """本地 diarization（sherpa-onnx，零付费）：返回 [{start,end,speaker}]。

    模型：~/.cache/rea-video/models 下 pyannote segmentation +
    3D-Speaker campplus 声纹。缺模型/缺库时抛错，不静默降级。
    audio 须 16k 单声道 wav（调用方 ffmpeg 转换）。
    """
    import wave

    import numpy as np
    import sherpa_onnx

    base = Path.home() / ".cache/rea-video/models"
    seg_model = base / "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
    emb_model = base / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    for p in (seg_model, emb_model):
        if not p.exists():
            raise FileNotFoundError(f"diarization 模型缺失: {p}")
    with wave.open(str(audio_path)) as w:
        sr = w.getframerate()
        frames = w.readframes(w.getnframes())
        ch = w.getnchannels()
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(seg_model))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model)),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers, threshold=0.5),
        min_duration_on=0.3, min_duration_off=0.5)
    diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
    result = diarizer.process(samples).sort_by_start_time()
    return [{"start": round(s.start, 2), "end": round(s.end, 2),
             "speaker": s.speaker} for s in result]


def assign_speakers(clauses, turns):
    """按最大重叠把 diarization 轮次贴到分句，返回新列表。"""
    out = []
    for c in clauses:
        best, best_overlap = None, 0.0
        for t in turns or []:
            overlap = min(c["end"], t["end"]) - max(c["start"], t["start"])
            if overlap > best_overlap:
                best, best_overlap = t["speaker"], overlap
        out.append({**c, "speaker": best})
    return out


# ---------- listwise/pairwise 重排（v3 第二步） ----------
# 诊断：候选生成没失败、绝对分排序失败。top12 内显式两两对比
# payoff 完整性证据（而非只比总分），Borda 汇总。维度权重为结构
# 先验（完整性是 payoff 定义性证据权重最高），未在盲测集回调。
RERANK_DIMS = {
    "completeness": 0.30,   # payoff 后反应/收束/停顿证据
    "setup_support": 0.15,  # 前文有铺垫（setup→payoff 弧完整）
    "closure": 0.15,        # 本句收束（句号/感叹/收束词/片尾）
    "reaction": 0.15,       # 笑声/异人反应紧随
    "progress": 0.10,       # 主题复现收束
    "text": 0.10,           # 去饱和文本分
    "specificity": 0.05,    # 具体内容非寒暄填充
}
_FILLER = re.compile(r"^(嗯+|啊+|那个|这个|就是说|然后呢|对对对|是是是|"
                     r"哈哈+|呵呵+)[，。！？\s]*$")


def _rerank_dims(cand, clauses):
    """单候选的显式对比维度 0..1（全部可解释证据，无黑盒）。"""
    i = cand["clause_idx"]
    c = clauses[i]
    # setup 铺垫：前 12s 内有同主题/疑问/指代 setup 句
    setup = 0.0
    for j in range(i - 1, -1, -1):
        prev = clauses[j]
        if c["start"] - prev["end"] > 12.0:
            break
        sim = _v2._dice(c["text"], prev["text"])
        if sim >= 0.25:
            setup = max(setup, min(sim / 0.5, 1.0))
        if prev.get("punct") in ("？", "?"):
            setup = max(setup, 0.6)   # 疑问 setup 被本句回答
    closure = 0.0
    if c.get("punct") in ("。", ".", "！", "!"):
        closure = max(closure, 0.7)
    if _CLOSING_WORD.search(c["text"]):
        closure = max(closure, 0.8)
    if "clip_end" in cand["evidence"] or "pause_after" in cand["evidence"]:
        closure = max(closure, 0.6)
    if cand["dangling"]:
        closure = min(closure, 0.2)
    text = c["text"]
    specificity = 0.0 if _FILLER.search(text) else min(len(text) / 12.0, 1.0)
    return {
        "completeness": cand["signals"]["completeness"],
        "setup_support": round(setup, 3),
        "closure": round(closure, 3),
        "reaction": cand["signals"]["reaction"],
        "progress": cand["signals"]["progress"],
        "text": cand["signals"]["text"],
        "specificity": round(specificity, 3),
    }


def listwise_rerank(pool, clauses):
    """top≤12 pairwise 重排：逐对逐维度比较，胜场加权 Borda。

    每对胜负由维度差加权决定（差 <0.05 视为平局不计），
    返回重排后列表（原 dict 副本，附 rerank_dims/rerank_wins/
    rerank_score 与逐对对比记录 pairwise_vs 供审计）。
    悬空候选完整性维度天然低，显式对比中难以胜出。
    """
    pool = [dict(c) for c in pool[:12]]
    for c in pool:
        c["rerank_dims"] = _rerank_dims(c, clauses)
        c["rerank_wins"] = 0.0
        c["pairwise_vs"] = []
    for a in range(len(pool)):
        for b in range(a + 1, len(pool)):
            ca, cb = pool[a], pool[b]
            margin = sum(RERANK_DIMS[k] * (ca["rerank_dims"][k]
                                            - cb["rerank_dims"][k])
                         for k in RERANK_DIMS)
            if abs(margin) < 0.02:
                verdict = "tie"
            elif margin > 0:
                verdict = "win"
                ca["rerank_wins"] += 1.0 + margin
            else:
                verdict = "lose"
                cb["rerank_wins"] += 1.0 - margin
            ca["pairwise_vs"].append(
                {"vs_onset_s": cb["onset_s"], "margin": round(margin, 3),
                 "verdict": verdict})
            cb["pairwise_vs"].append(
                {"vs_onset_s": ca["onset_s"], "margin": round(-margin, 3),
                 "verdict": {"win": "lose", "lose": "win"}.get(verdict,
                                                               "tie")})
    for c in pool:
        # rerank_score = 胜场 + 原始分微调 tie-break（不让绝对分主导）
        c["rerank_score"] = round(c["rerank_wins"] + 0.1 * c["score"], 4)
    pool.sort(key=lambda c: -c["rerank_score"])
    for rank, c in enumerate(pool):
        c["rerank_rank"] = rank
    return pool


# ---------- LLM listwise 重排接口（v3 第四步） ----------
# 第三步实测（已揭盲集回归观察）：agent 对 top12 匿名包做语义
# listwise 排序，top1 15/44 vs 规则重排 6/44。本接口把该判断接进
# 引擎：候选池匿名化打包 → agent 判读（零付费，吃 Muse 额度，
# 引擎本身不调任何付费 API）→ 排名解析校验 → 回填定秒。
# 映射（letter→候选内部字段）只留在引擎侧，绝不进 packet/prompt，
# 规则分/规则排名/样本 id 同样不进包，防锚定与泄漏。
LLM_MIN_CONFIDENCE = 0.45   # 低于此弃权（先验，未在盲测集拟合）

_LLM_CRITERIA = (
    "按 payoff 完整性 listwise 排序，判据依次："
    "1) setup 是否成立（前文铺垫/疑问/指代）；"
    "2) 本句 payoff 是否收束或反转落地（非立题、铺垫、悬空碎片）；"
    "3) after 是否有反应/收束/转场佐证；"
    "4) 命题本身是否具体、可独立成段。"
    "立题句命题词再强，若无收束落地不得排第一。"
    "若池内无完整 payoff，abstain 置 true，不要硬选。")


def _letter(idx):
    s = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        s = chr(65 + rem) + s
    return s


def build_llm_packet(result, category=None, duration_s=None, desc=None,
                     seed=None):
    """score_candidates_v3(rerank=True) 结果 → (packet, mapping)。

    packet 只含品类/时长/desc 与匿名打乱的候选上下文
    （setup/proposition/after/onset/anchor），可直接发 agent；
    mapping 为引擎侧 letter→候选内部字段，不得外发。
    seed 给定则打乱可复现（生产建议传 clip 内部 id 的哈希，
    避免固定置换被判读者学到规则序）。
    """
    pool = result.get("rerank_pool") or result.get("candidates") or []
    pool_source = "rerank_pool" if result.get("rerank_pool") \
        else "candidates_topn"
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    cands, mapping = [], {}
    for j, oi in enumerate(order):
        p = pool[oi]
        letter = _letter(j)
        cands.append({"letter": letter,
                      "onset_s": p.get("onset_s"),
                      "anchor_s": p.get("anchor_s"),
                      "setup_text": p.get("setup_text", ""),
                      "proposition": p.get("proposition", ""),
                      "after_text": p.get("after_text", "")})
        mapping[letter] = dict(p)
    packet = {"category": category or result.get("category"),
              "duration_s": duration_s, "desc": desc,
              "candidates": cands}
    return packet, {"pool_source": pool_source, "letters": mapping}


def render_llm_prompt(packet):
    """packet → agent 判读 prompt（判据 + 严格 JSON 输出格式）。"""
    return (
        "你是短视频高光时刻判读者。下面是同一条视频的候选句池"
        "（字母匿名、顺序已打乱），每条含 setup_text（前文）、"
        "proposition（候选句）、after_text（后文）与起止秒。\n"
        f"品类：{packet.get('category')}；时长：{packet.get('duration_s')}s；"
        f"标题/描述：{packet.get('desc') or '（无）'}\n"
        f"{_LLM_CRITERIA}\n"
        "只输出一个 JSON 对象，不要解释性文字："
        '{"ranking": ["<字母>", ...], "confidence": 0到1的小数, '
        '"abstain": true或false, "top1_reason": "一句话理由"}。'
        "ranking 必须恰好包含全部候选字母各一次，按高光强度降序。\n"
        + json.dumps(packet["candidates"], ensure_ascii=False, indent=1))


def parse_llm_ranking(raw, packet):
    """解析 agent 排名输出，严格校验为候选字母的完整排列。

    接受 dict / list（纯 ranking）/ str（可含代码围栏或前后杂文，
    取首个 JSON 对象）。重复/缺失/未知字母、confidence 越界、
    abstain 非布尔一律抛 ValueError，调用方走失败回退，
    不做静默修补。
    """
    data = raw
    if isinstance(raw, str):
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
        if fence:
            text = fence.group(1).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("LLM 输出无可解析 JSON")
            data = json.loads(text[start:end + 1])
    if isinstance(data, list):
        data = {"ranking": data}
    if not isinstance(data, dict) or "ranking" not in data:
        raise ValueError("LLM 输出缺 ranking 字段")
    ranking = data["ranking"]
    letters = [c["letter"] for c in packet["candidates"]]
    if not isinstance(ranking, list) \
            or not all(isinstance(x, str) for x in ranking):
        raise ValueError("ranking 须为字母字符串列表")
    ranking = [x.strip().upper() for x in ranking]
    if sorted(ranking) != sorted(letters):
        raise ValueError(
            f"ranking 不是候选字母的完整排列: {ranking} vs {letters}")
    confidence = data.get("confidence")
    if confidence is not None:
        if not isinstance(confidence, (int, float)) \
                or isinstance(confidence, bool) \
                or not 0.0 <= float(confidence) <= 1.0:
            raise ValueError(f"confidence 越界: {confidence!r}")
        confidence = float(confidence)
    abstain = data.get("abstain", False)
    if not isinstance(abstain, bool):
        raise ValueError(f"abstain 须为布尔: {abstain!r}")
    return {"ranking": ranking, "confidence": confidence,
            "abstain": abstain,
            "top1_reason": str(data.get("top1_reason") or "")}


def apply_llm_ranking(result, packet, mapping, parsed, top_n=3,
                      min_confidence=LLM_MIN_CONFIDENCE):
    """排名回填：按 LLM 序 + temporal NMS 跨峰定 top_n，弃权对齐。

    弃权对齐规则：
    - LLM abstain 或 confidence < min_confidence → 弃权，
      route=recall_pool（语义判读说池内无完整 payoff，听它的）；
    - LLM 有效且自信 → 清除规则侧 margin_too_small /
      best_score_low（弱证据 margin 正是语义判读要替代的）；
      no_candidate / speaker_tangle 保留（结构性问题，判读救不了）；
    - confidence 缺失 → 排名照用，弃权维持规则侧判定并标注。
    返回新 dict，不改原 result。
    """
    out = copy.deepcopy(result)
    letters = mapping["letters"]
    ranked = [dict(letters[letter], llm_rank=i, llm_letter=letter)
              for i, letter in enumerate(parsed["ranking"])]
    duration_s = packet.get("duration_s") or 0
    min_gap = max(4.0, min(duration_s * 0.08, 12.0)) if duration_s else 4.0
    picked, used_windows = [], set()
    for c in ranked:                      # 第一遍：跨峰优先
        if len(picked) >= top_n:
            break
        wid = c.get("window_id")
        if wid in used_windows and len(ranked) > top_n:
            continue
        if all(abs(c["anchor_s"] - p["anchor_s"]) >= min_gap
               for p in picked):
            picked.append(c)
            used_windows.add(wid)
    if len(picked) < top_n:               # 峰不够同峰补位，间隔仍守
        for c in ranked:
            if len(picked) >= top_n:
                break
            if c not in picked and all(
                    abs(c["anchor_s"] - p["anchor_s"]) >= min_gap
                    for p in picked):
                picked.append(c)
    reasons = list(out.get("abstain_reasons") or [])
    confidence = parsed["confidence"]
    if parsed["abstain"]:
        reasons.append("llm_abstain")
    elif confidence is not None and confidence < min_confidence:
        reasons.append("llm_low_confidence")
    elif confidence is not None:
        reasons = [r for r in reasons
                   if r not in ("margin_too_small", "best_score_low",
                                "no_complete_candidate")]
    else:
        reasons.append("llm_confidence_missing")
    abstain = bool([r for r in reasons
                    if r != "llm_confidence_missing"]) or not picked
    if not picked and "no_candidate" not in reasons:
        reasons.append("no_candidate")
    for c in picked:
        c["confidence"] = "low" if abstain else (
            "high" if confidence is not None and confidence >= 0.75
            else "medium")
    out["candidates"] = picked
    out["llm_ranked_pool"] = ranked
    out["abstain"] = abstain
    out["abstain_reasons"] = reasons
    out["route_decision"] = "recall_pool" if abstain else "定秒"
    out["llm"] = {"status": "applied", "confidence": confidence,
                  "abstain": parsed["abstain"],
                  "top1_reason": parsed["top1_reason"],
                  "pool_source": mapping["pool_source"]}
    return out


def rerank_llm(result, judge_fn, category=None, duration_s=None,
               desc=None, seed=None, top_n=3,
               min_confidence=LLM_MIN_CONFIDENCE):
    """编排：打包 → judge_fn(packet, prompt) 判读 → 解析 → 回填。

    judge_fn 由生产方注入（agent 子任务判读，零付费）；引擎不直连
    任何模型 API。judge 抛错/输出非法/池为空 → 回退规则重排原序，
    llm.status=fallback 并记录 llm.error，弃权维持规则侧判定，
    不静默降级、不伪造排名。
    """
    packet, mapping = build_llm_packet(result, category=category,
                                       duration_s=duration_s, desc=desc,
                                       seed=seed)
    if len(packet["candidates"]) < 2:
        out = copy.deepcopy(result)
        out["llm"] = {"status": "skipped_single_or_empty",
                      "pool_source": mapping["pool_source"]}
        return out
    try:
        raw = judge_fn(packet, render_llm_prompt(packet))
        parsed = parse_llm_ranking(raw, packet)
    except Exception as exc:  # judge 失败/输出非法：回退规则序
        out = copy.deepcopy(result)
        out["llm"] = {"status": "fallback",
                      "error": f"{type(exc).__name__}: {exc}",
                      "pool_source": mapping["pool_source"]}
        return out
    return apply_llm_ranking(result, packet, mapping, parsed,
                             top_n=top_n, min_confidence=min_confidence)


# ---------- 主评分 ----------
def score_candidates_v3(duration_s, segments=None, rms=None,
                        frame_diff=None, laugh_feat=None, category="mixed",
                        top_n=3, event_windows=None, desc=None,
                        rerank=False, rerank_top=12,
                        extra_laugh_onsets=None):
    """v3 融合。segments 为分句（可带 speaker）。anchor=payoff 完成点。
    extra_laugh_onsets: [(t_s, peak)] 模型笑声 onset（laughter.py YAMNet），
    高特异低召回，只作反应证据加入，不替代声学路。"""
    clauses = list(segments or [])
    loud_n = _v2._percentile_prominence(rms)
    visual_n = _v2._percentile_prominence(frame_diff)
    laugh_series = _v2.laugh_score_series(laugh_feat)
    onsets = _v2.laugh_onsets(laugh_series) if category != "romantic" else []
    laugh_ts = [t for t, _ in onsets]
    for w in event_windows or []:
        if w.get("event") in ("<|Laughter|>", "<|Applause|>") \
                and category != "romantic":
            laugh_ts.append(float(w["start"]))
    if category != "romantic":
        for t, peak in extra_laugh_onsets or []:
            laugh_ts.append(float(t))
            onsets.append((float(t), float(peak)))

    speakers = {c.get("speaker") for c in clauses
                if c.get("speaker") is not None}
    if category == "performance":
        route = "performance"
    elif len(speakers) >= 2:
        route = "lianmai_reaction"
    elif duration_s <= 35:
        route = "short_segment"
    else:
        route = "monologue_close"
    weights = ROUTE_WEIGHTS[route]

    text_scores, text_notes, feature_scale = _desaturated_text(clauses)
    progress = _progress_scores(clauses, duration_s)
    windows = _nominate_windows(duration_s, clauses, text_scores,
                                loud_n, visual_n, laugh_ts)
    anchor_quote = _v2.desc_anchor_text(desc)
    desc_sims = [_v2._dice(anchor_quote, c["text"]) if anchor_quote else 0.0
                 for c in clauses]

    eligible = [i for i, c in enumerate(clauses) if c["start"] >= 1.0]
    pct = {}
    if eligible:
        order = sorted(eligible, key=lambda i: text_scores[i])
        for rank, i in enumerate(order):
            pct[i] = rank / max(len(order) - 1, 1) if len(order) > 1 else 1.0

    scored = []
    for i in eligible:
        c = clauses[i]
        comp, evidence, dangling = _completeness(
            clauses, i, laugh_ts, duration_s)
        prog, prog_detail = progress[i]
        spk = _speaker_features(clauses, i)
        laugh_near = max([s for t, s in onsets
                          if c["start"] - 1 <= t <= c["end"] + 6.0],
                         default=0.0) * 0.5
        reaction = min(laugh_near
                       + (0.5 if "reaction_after" in evidence else 0.0)
                       + (0.5 * spk["other_reaction"] if spk else 0.0), 1.0)
        signal = 0.5 * _v2._window_mean(loud_n, c["start"], c["end"]) \
            + 0.5 * _v2._window_mean(visual_n, c["start"], c["end"])
        pause = 0.0
        if i > 0:
            gap = c["start"] - clauses[i - 1]["end"]
            pause = min(max(gap - 0.3, 0.0) / 1.2, 1.0)
        detail = {"text": round(text_scores[i], 3),
                  "completeness": comp, "progress": prog,
                  "reaction": round(reaction, 3),
                  "signal": round(signal, 3), "pause": round(pause, 3)}
        total = sum(weights[k] * detail[k] for k in weights)
        total += 0.01 * pct.get(i, 0.0)          # 百分位只作 tie-break
        if desc_sims[i] >= _v2.DESC_ANCHOR_DICE:
            total += DESC_EVIDENCE_BONUS          # desc 降级为证据
        if spk:
            total *= 1.0 - spk["tangle_penalty"]
        wid = _window_id(windows, c["start"])
        scored.append({
            "clause_idx": i,
            "setup_text": " ".join(x["text"] for x in clauses[max(0, i - 2):i]),
            "after_text": " ".join(x["text"]
                                   for x in clauses[i + 1:i + 3]),
            "at_s": round(c["end"], 2),           # anchor = payoff 完成点
            "anchor_s": round(c["end"], 2),
            "onset_s": round(c["start"], 2),
            "emphasis_s": round(c["end"], 2),
            "score": round(total, 4),
            "proposition": c["text"], "via": "clause_v3",
            "signals": detail, "window_id": wid,
            "in_nominated_window": wid >= 0,
            "complete": not dangling and comp >= 0.45,
            "dangling": dangling, "evidence": evidence,
            "progress_detail": prog_detail,
            "speaker_detail": spk,
            "text_features": text_notes[i],
            "desc_anchor": desc_sims[i] >= _v2.DESC_ANCHOR_DICE,
            "confidence": "low",
        })

    # 漏斗：提名窗内完整候选优先定秒；窗外只进召回池
    def tier(c):
        if c["in_nominated_window"] and c["complete"]:
            return 0
        if c["in_nominated_window"]:
            return 1
        return 2
    scored.sort(key=lambda c: (tier(c), -c["score"]))

    # listwise/pairwise 重排：top12 显式对比 payoff 完整性后重排，
    # 池外候选保持原序接在后面（只进召回补位）
    rerank_pool = []
    if rerank and scored:
        rerank_pool = listwise_rerank(scored[:rerank_top], clauses)
        pool_ids = {id(c) for c in scored[:rerank_top]}
        rest = [c for c in scored if id(c) not in pool_ids]
        scored = rerank_pool + rest

    # temporal NMS 跨峰：top 优先异窗、最小间隔随峰宽
    min_gap = max(4.0, min(duration_s * 0.08, 12.0)) if duration_s else 4.0
    picked, used_windows = [], set()
    for c in scored:
        if len(picked) >= top_n:
            break
        if c["window_id"] in used_windows and len(windows) > 1:
            continue
        if all(abs(c["anchor_s"] - p["anchor_s"]) >= min_gap
               for p in picked):
            picked.append(c)
            used_windows.add(c["window_id"])
    if len(picked) < top_n:  # 峰不够时同峰补位（间隔仍守）
        for c in scored:
            if len(picked) >= top_n:
                break
            if c not in picked and all(
                    abs(c["anchor_s"] - p["anchor_s"]) >= min_gap
                    for p in picked):
                picked.append(c)

    # 弃权路由
    abstain, reasons = False, []
    if not picked:
        abstain, reasons = True, ["no_candidate"]
    else:
        best = picked[0]
        if best["score"] < ABSTAIN_SCORE_MIN:
            abstain, reasons = True, ["best_score_low"]
        if not best["complete"]:
            abstain, reasons = True, reasons + ["no_complete_candidate"]
        rivals = [c for c in scored if c["window_id"] != best["window_id"]
                  and tier(c) == tier(best)]
        if rivals and best["score"] - rivals[0]["score"] < ABSTAIN_MARGIN_MIN:
            abstain, reasons = True, reasons + ["margin_too_small"]
        if best["speaker_detail"] and \
                best["speaker_detail"]["tangle_penalty"] >= 0.3:
            abstain, reasons = True, reasons + ["speaker_tangle"]
    for c in picked:
        c["confidence"] = "low" if abstain else (
            "high" if c["score"] >= 0.55 and c["complete"] else "medium")

    recall_pool = [{"at_s": t, "via": "b0_rms_peak"}
                   for t in _v2.baseline_rms_peak(rms, duration_s)]
    recall_pool += [{"at_s": c["anchor_s"], "onset_s": c["onset_s"],
                     "via": "v3_cross_peak", "score": c["score"]}
                    for c in picked]
    return {"candidates": picked, "category": category, "route": route,
            "rerank_pool": [{k: c.get(k) for k in
                             ("clause_idx", "onset_s", "anchor_s",
                              "proposition", "score", "window_id",
                              "complete", "dangling", "evidence", "signals",
                              "rerank_rank", "rerank_score", "rerank_dims",
                              "setup_text", "after_text")}
                            for c in rerank_pool],
            # v4 增量：全量已评分候选（分段配额提名用），键与
            # rerank_pool 一致另加 desc_anchor；不进 packet。
            "scored_pool": [{k: c.get(k) for k in
                             ("clause_idx", "onset_s", "anchor_s",
                              "proposition", "score", "window_id",
                              "complete", "dangling", "evidence", "signals",
                              "setup_text", "after_text", "desc_anchor",
                              "in_nominated_window")}
                            for c in scored],
            "weights": weights, "windows": windows,
            "feature_scale": feature_scale,
            "speaker_status": "present" if speakers else "missing",
            "speakers": sorted(s for s in speakers if s is not None),
            "abstain": abstain, "abstain_reasons": reasons,
            "route_decision": "recall_pool" if abstain else "定秒",
            "recall_pool": recall_pool,
            "signals_missing": ["danmaku_audience"]
            + ([] if speakers else ["speaker_diarization"]),
            "note": "anchor=payoff完成点，onset=分句首token；"
                    "新盲测真值须按完成点标注"}
