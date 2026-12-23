"""高光时刻判断原型 v2.1（2026-12-21 二轮迭代，机制改进+拟合演示）。

一轮结论（REPORT.md / 轨道 F/G）：P 输 B1 的主因不是权重数值（±50% 扰动
top1 纹丝不动），而是 loud/visual 信号形态饱和——sqrt 突出度 + ±1.5s 窗口
取 max，使两路在几乎每个候选上同时封顶 0.85，再叠 0.12 共振加成，文本
特征分（常不满格）被系统性压过；且候选单位是 ASR 长段，选错句/锚在
问候分句。二轮按机制改，不扫参数取最优（单路封顶扫到 1.0 是过拟合陷阱，
明确禁用）：

- 候选单位降到分句（clause）：标点/停顿切分，独立打分；anchor_s 取
  payoff 分句首个实词 token，emphasis_s（推镜/贴纸卡点）与 anchor 分离，
  验证只比 anchor。
- loud/visual 去饱和：突出度改片内百分位归一，取分句窗内均值（不再
  ±1.5s 取 max）；单路封顶 0.6、合计贡献封顶，只作召回与投票，
  不参与定秒主排序。纯信号峰候选在有转写时不生成（口播无文本不得 top1）。
- 文本升主信号：品类权重按轨道 G（浪漫 text .78、幽默 .55），文本分做
  片内百分位与绝对分各半融合，保留绝对分作弃权门。
- 共振加成改条件：须 text 绝对分 ≥0.45 或真实 Laughter 事件，纯
  loud+visual 共振 = 0。
- setup/payoff 结构：普通疑问句降权、答句转移加成、反问链分让给收束句、
  重复句后续衰减、片尾收束小加成（封顶防过拟合）、desc D1 原话锚点
  （Dice≥0.55）文本分下限 0.85。
- 笑声分口播/表演：口播回溯笑前最后一个 payoff 分句且同一笑声只给一个
  候选；表演类笑声 onset 本身即锚点；浪漫类笑声不生成候选。
  声学笑声代理可信度系数 0.5，真实 Laughter 标签 1.0。
- 修正一轮 contrast 正则 bug：「不+是」被误判反转（因为不是自家兄弟）。

降级如实标注不变：画面路是码流 packet 运动代理、非表情峰值；无弹幕，
观众路缺失不伪造；同集复测只能称拟合演示，进引擎须新真值盲测。
"""
import math
import re
from collections import Counter

# 品类权重（轨道 G §3；pause=停顿结构）。performance 行是先验，
# 本轮真值集无覆盖（仅 rank6 一条短憋笑，按 humor 口径复测保同口径）。
CATEGORY_WEIGHTS = {
    "romantic": {"text": 0.78, "laugh": 0.00, "loud": 0.04,
                 "visual": 0.13, "pause": 0.05},
    "humor": {"text": 0.55, "laugh": 0.25, "loud": 0.07,
              "visual": 0.08, "pause": 0.05},
    "mixed": {"text": 0.60, "laugh": 0.18, "loud": 0.07,
              "visual": 0.10, "pause": 0.05},
    "performance": {"text": 0.15, "laugh": 0.45, "loud": 0.15,
                    "visual": 0.25, "pause": 0.00},
}
SINGLE_CAP = 0.85            # text/laugh/pause 单路封顶（禁止扫到 1.0）
LOUD_VISUAL_CAP = 0.60       # loud/visual 单路封顶（轨道 G 硬规则 1）
LOUD_VISUAL_SUM_CAP = {"romantic": 0.12, "humor": 0.18,
                       "mixed": 0.15, "performance": 0.40}
RESONANCE_BONUS = 0.06       # 须 text≥0.45 或真实 Laughter 才给
RESONANCE_TEXT_MIN = 0.45
DESC_ANCHOR_FLOOR = 0.85     # desc D1 原话命中分句文本分下限
DESC_ANCHOR_DICE = 0.55


# ---------- 分句切分（逐字时间戳 -> 分句，时间不编造） ----------
_FILLER_BIGRAMS = ("那个", "就是说", "然后呢")
_CONNECTIVES = ("但是", "结果", "然后", "所以", "就是", "因为", "其实")


def _trim_filler(clause_tokens):
    """跳过分句首填充词，anchor 落到首个实词 token。"""
    toks = list(clause_tokens)
    while toks:
        text = "".join(t for t, _ in toks)
        if toks[0][0] in "呃嗯":
            toks.pop(0)
        elif any(text.startswith(f) for f in _FILLER_BIGRAMS):
            n = max(len(f) for f in _FILLER_BIGRAMS if text.startswith(f))
            toks = toks[n:]
        else:
            break
    return toks


def clauses_from_tokens(tokens, timestamps, category="mixed"):
    """token 流 -> 分句列表 [{start,end,text,punct}]。

    切分界：标点；token 间隔 ≥0.45s（幽默）/0.35s（浪漫）；分句超 4s
    时在连词处切。anchor 语义 = 分句首个实词 token 时间。
    """
    gap_thresh = 0.35 if category == "romantic" else 0.45
    pairs = [(str(t).strip(), float(ts))
             for t, ts in zip(tokens, timestamps) if str(t).strip()]
    clauses, cur = [], []

    def flush(punct=""):
        nonlocal cur
        trimmed = _trim_filler(cur)
        if trimmed and len("".join(t for t, _ in trimmed)) >= 2:
            clauses.append({
                "start": round(trimmed[0][1], 2),
                "end": round(trimmed[-1][1] + 0.3, 2),
                "text": "".join(t for t, _ in trimmed),
                "punct": punct})
        cur = []

    for i, (tok, ts) in enumerate(pairs):
        if tok in "，。！？、；：,.!?;:":
            flush(tok)
            continue
        if cur:
            gap = ts - cur[-1][1]
            dur = cur[-1][1] - cur[0][1]
            nxt = "".join(t for t, _ in pairs[i:i + 2])
            if gap >= gap_thresh:
                flush()
            elif dur >= 4.0 and (nxt[:2] in _CONNECTIVES or gap >= 0.25):
                flush()
        cur.append((tok, ts))
    flush()
    # ASR 碎片合并：≤4 字无标点分句并入紧随分句（间隔 ≤1s），anchor 取碎片首
    merged = []
    for c in clauses:
        if merged and len(merged[-1]["text"]) <= 4 \
                and not merged[-1]["punct"] \
                and c["start"] - merged[-1]["end"] <= 1.0:
            prev = merged.pop()
            c = {**c, "start": prev["start"],
                 "text": prev["text"] + c["text"]}
        merged.append(c)
    return merged


def segments_from_tokens(tokens, timestamps):
    """兼容一轮接口：仅按标点切句。B1/旧 P 复测仍用此口径。"""
    segs, cur = [], []
    for tok, ts in zip(tokens, timestamps):
        tok = str(tok).strip()
        if not tok:
            continue
        if tok in "，。！？、；：,.!?;:":
            if cur:
                segs.append({"start": cur[0][1],
                             "end": round(cur[-1][1] + 0.3, 2),
                             "text": "".join(t for t, _ in cur),
                             "punct": tok})
                cur = []
            continue
        cur.append((tok, float(ts)))
    if cur:
        segs.append({"start": cur[0][1], "end": round(cur[-1][1] + 0.3, 2),
                     "text": "".join(t for t, _ in cur), "punct": ""})
    return [s for s in segs if len(s["text"]) >= 2]


# ---------- 文本语义特征（规则可复现，逐项可解释） ----------
_ABSTRACT = ("真诚|虚伪|信任|情义|默契|爱情|感觉|兄弟|朋友|情人|形容词|"
             "必杀技|温柔|深情|清醒|自由|青春|遗憾|心动|喜欢|爱|结婚|分手")
# 修正一轮 bug：旧正则 (不).{0,12}(是) 把「不是」本身误判反转；
# 真反转须有翻转落点（而是/才是/就是）或反问式否定（不是…吗）。
_CONTRAST = re.compile(
    r"(不是|没有|不会).{1,12}(而是|才是|就是)"
    r"|(依然|仍然|还是).{0,10}(才是|就是)|才是|不是.{1,10}吗")
_TURN = re.compile(r"但是|结果|没想到|居然|原来|其实|反而|谁知道")
_UNIVERSAL = re.compile(r"所有|真正的|永远|从来|一辈子|任何|谁都|没人")
_RELATION = re.compile(r"结婚|分手|喜欢你|爱你|告白|在一起|嫁给|娶|"
                       r"做兄弟|自家兄弟|女朋友|男朋友|老婆|宝宝|第一[次]?见到|初见")
_SPECIFIC = re.compile(r"\d+|一千|两千|三千|一万|块钱|转账|密码")
_ADDRESS = re.compile(r"你|兄弟们|宝宝|姑娘|姐妹|姐姐|老师|哥哥|美女")
_EXTREME = re.compile(r"疯了|离谱|绝了|绷不住|大脑缺氧|纯折磨|笑死")
_LAUGH_WORD = re.compile(r"哈哈+|呵呵|笑死|绷不住|破防")


def text_features(seg, idf=None):
    """一分句 -> (0..1 绝对分, 特征明细)。只看转写原文，不看 desc。"""
    text = seg["text"]
    f = {}
    if _CONTRAST.search(text):
        f["contrast_flip"] = 0.30
    if re.search(_ABSTRACT, text):
        f["abstract_proposition"] = 0.22
    if _TURN.search(text):
        f["turn_marker"] = 0.10
    if _UNIVERSAL.search(text):
        f["universal_claim"] = 0.15
    if _RELATION.search(text):
        f["relationship_change"] = 0.22
    if _EXTREME.search(text):
        f["extreme_word"] = 0.10
    # specific_detail 降权（G 硬规则 5）：+0.06 且须与反转/关系/命题共现，
    # 纯数字过程句（转个2699）不再单独得分。
    if _SPECIFIC.search(text) and any(
            k in f for k in ("contrast_flip", "relationship_change",
                             "abstract_proposition", "universal_claim")):
        f["specific_detail"] = 0.06
    if seg.get("punct") in ("？", "?"):
        f["question"] = 0.12
    if seg.get("punct") in ("！", "!"):
        f["exclamation"] = 0.10
    if _ADDRESS.search(text):
        f["direct_address"] = 0.08
    if re.search(r"(.)\1{2,}", text):
        f["chant_repeat"] = 0.15
    if 5 <= len(text) <= 22:
        f["punchline_brevity"] = 0.05
    if idf:
        grams = [text[i:i + 2] for i in range(len(text) - 1)]
        if grams:
            nov = sum(idf.get(g, 0.0) for g in grams) / len(grams)
            f["novelty_idf"] = round(min(nov / 3.0, 1.0) * 0.08, 3)
    return min(sum(f.values()), 1.0), f


def _idf(segments):
    df = Counter()
    for s in segments:
        df.update({s["text"][i:i + 2] for i in range(len(s["text"]) - 1)})
    n = max(len(segments), 1)
    return {g: math.log((n + 1) / (c + 1)) for g, c in df.items()}


def _bigrams(text):
    text = re.sub(r"[\s，。！？、；：,.!?;:\"“”'‘’#@]", "", text)
    return {text[i:i + 2] for i in range(len(text) - 1)}, text


def _dice(a, b):
    ga, _ = _bigrams(a)
    gb, _ = _bigrams(b)
    if not ga or not gb:
        return 0.0
    return 2 * len(ga & gb) / (len(ga) + len(gb))


def desc_anchor_text(desc):
    """抽 desc 引号内原话（轨道 D 的 D1）；无引号返回空串，不硬凑。"""
    if not desc:
        return ""
    m = re.findall(r"[\"“]([^\"”]{3,40})[\"”]", desc)
    return m[0] if m else ""


# ---------- 信号形态：百分位去饱和 ----------
def _percentile_prominence(points):
    """[(t,v)] -> {t: 0..1}：突出度（减中位数）的片内百分位，
    中位数处记 0、最高记 1。分布均匀，不再 sqrt 堆积封顶。"""
    pts = [(float(t), float(v)) for t, v in (points or [])]
    if len(pts) < 4:
        return {}
    vals = sorted(v for _, v in pts)
    med = vals[len(vals) // 2]
    devs = sorted(max(v - med, 0.0) for _, v in pts)
    out = {}
    for t, v in pts:
        dev = max(v - med, 0.0)
        if dev <= 0:
            out[round(t, 2)] = 0.0
            continue
        lo, hi = 0, len(devs)
        while lo < hi:
            mid = (lo + hi) // 2
            if devs[mid] <= dev:
                lo = mid + 1
            else:
                hi = mid
        pct = lo / len(devs)
        out[round(t, 2)] = round(max(0.0, (pct - 0.5) * 2), 3)
    return out


def _window_mean(normed, start, end):
    """分句窗内均值（投票而非取峰）；窗外最近点兜底 ±0.5s。"""
    vals = [v for t, v in normed.items() if start - 0.25 <= t <= end]
    if vals:
        return sum(vals) / len(vals)
    near = [(abs(t - start), v) for t, v in normed.items()
            if abs(t - start) <= 0.5]
    return min(near)[1] if near else 0.0


# ---------- 声学笑声分数（代理，如实标注） ----------
def laugh_score_series(laugh_feat):
    """laugh_feat: [[t, rms, 谱平坦度, 周期性, 包络3-7Hz调制占比], ...]"""
    out = []
    for row in laugh_feat or []:
        t, rms, flat, per, mod = row
        if rms < 0.01:
            out.append((t, 0.0)); continue
        score = (0.45 * min(mod / 0.45, 1.0)
                 + 0.35 * min(per / 0.6, 1.0)
                 + 0.20 * (1.0 - min(flat / 0.5, 1.0)))
        out.append((t, round(score, 3)))
    return out


def laugh_onsets(laugh_series, thresh=0.80, min_gap_s=6.0):
    """笑声爆发起点（持续 >=0.5s 的高分段首时刻），按强度排序去重。"""
    runs, cur = [], []
    for t, v in laugh_series:
        if v >= thresh:
            cur.append((t, v))
        else:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
    if len(cur) >= 2:
        runs.append(cur)
    cands = sorted(((r[0][0], max(v for _, v in r)) for r in runs),
                   key=lambda x: -x[1])
    picked = []
    for t, v in cands:
        if all(abs(t - p[0]) >= min_gap_s for p in picked):
            picked.append((t, v))
    return picked


def backtrack_to_sentence(onset_t, segments, max_back_s=6.0):
    """口播笑声回溯：笑前最后一个完整分句的 anchor（首实词 token）。
    无句可回溯时固定回溯 2.5s 并标注低置信。"""
    prev = [s for s in segments if s["start"] <= onset_t + 0.5]
    if prev and onset_t - prev[-1]["start"] <= max_back_s:
        s = prev[-1]
        return s["start"], s["text"], "clause_before_laugh"
    return max(onset_t - 2.5, 0.0), "", "fixed_backtrack_no_sentence"


# ---------- 融合 ----------
def _context_adjust(clauses, raw, feats_list, duration_s, category):
    """setup/payoff 结构修正（轨道 G §2.2），逐分句返回调整后绝对分。"""
    adj = list(raw)
    notes = [dict(f) for f in feats_list]
    is_q = [c.get("punct") in ("？", "?") for c in clauses]
    payoffish = [any(k in f for k in ("contrast_flip", "relationship_change",
                                      "abstract_proposition",
                                      "universal_claim"))
                 for f in feats_list]
    for i, c in enumerate(clauses):
        if is_q[i] and not payoffish[i]:
            adj[i] *= 0.6
            notes[i]["ordinary_question_discount"] = True
        if i > 0 and is_q[i - 1] and c["start"] - clauses[i - 1]["end"] <= 4.0:
            adj[i] += 0.12
            notes[i]["answer_after_question"] = 0.12
        if is_q[i] and i + 1 < len(clauses) and not is_q[i + 1] \
                and payoffish[i + 1] \
                and clauses[i + 1]["start"] - c["end"] <= 4.0:
            adj[i] *= 0.75
            notes[i]["setup_yield_to_payoff"] = True
            adj[i + 1] += 0.08
            notes[i + 1]["payoff_after_question_chain"] = 0.08
        if category != "performance" and 0 < duration_s <= 60 \
                and c["start"] >= 0.85 * duration_s and payoffish[i]:
            adj[i] += 0.08
            notes[i]["closing_payoff"] = 0.08
    for i in range(len(clauses)):
        repeats = sum(1 for j in range(i)
                      if _dice(clauses[i]["text"], clauses[j]["text"]) >= 0.8)
        if repeats:
            adj[i] *= 0.5 ** repeats
            notes[i]["repeat_decay"] = repeats
    return [min(a, 1.0) for a in adj], notes


def score_candidates(duration_s, segments=None, rms=None, frame_diff=None,
                     laugh_feat=None, category="mixed", top_n=3,
                     min_gap_s=4.0, event_windows=None, desc=None,
                     weights_override=None, resonance_bonus=None,
                     loud_visual_cap=None):
    """文本主排序融合。segments 应为分句（clauses_from_tokens 产出）。

    候选 = 分句 anchor + 笑声回溯/表演 onset；纯信号峰仅在无转写或
    表演类作召回。输出 anchor_s（=at_s，验证口径）与 emphasis_s 分离。
    weights_override/resonance_bonus/loud_visual_cap 仅供敏感性分析。
    """
    clauses = list(segments or [])
    weights = dict(CATEGORY_WEIGHTS.get(category, CATEGORY_WEIGHTS["mixed"]))
    if weights_override:
        weights.update(weights_override)
    bonus = RESONANCE_BONUS if resonance_bonus is None else resonance_bonus
    lv_cap = LOUD_VISUAL_CAP if loud_visual_cap is None else loud_visual_cap
    lv_sum_cap = LOUD_VISUAL_SUM_CAP.get(category, 0.15)

    idf = _idf(clauses)
    raw, feats_list = [], []
    for c in clauses:
        sc, feats = text_features(c, idf)
        if _LAUGH_WORD.search(c["text"]) and category != "performance":
            sc *= 0.4
            feats["laugh_reaction_penalty"] = True
        raw.append(sc)
        feats_list.append(feats)
    adj, notes = _context_adjust(clauses, raw, feats_list,
                                 duration_s, category)
    anchor_quote = desc_anchor_text(desc)
    desc_hit = None
    if anchor_quote and clauses:
        sims = [_dice(anchor_quote, c["text"]) for c in clauses]
        best_sim = max(sims)
        # 重复句取首次出现（轨道 G §2.2）：过阈值分句中取最早者
        hits = [i for i, v in enumerate(sims) if v >= DESC_ANCHOR_DICE]
        best = hits[0] if hits else max(range(len(clauses)),
                                        key=lambda i: sims[i])
        if hits:
            desc_hit = best
            adj[best] = max(adj[best], DESC_ANCHOR_FLOOR)
            notes[best]["desc_anchor_dice"] = round(sims[best], 3)
    eligible = [i for i, c in enumerate(clauses) if c["start"] >= 1.0]
    pct = {}
    if eligible:
        order = sorted(eligible, key=lambda i: adj[i])
        for rank, i in enumerate(order):
            pct[i] = rank / max(len(order) - 1, 1) if len(order) > 1 else 1.0
    text_detail = {i: round(min(0.5 * adj[i] + 0.5 * pct.get(i, 0.0),
                                SINGLE_CAP), 3) for i in eligible}

    loud_n = _percentile_prominence(rms)
    visual_n = _percentile_prominence(frame_diff)
    laugh_series = laugh_score_series(laugh_feat)
    onsets = laugh_onsets(laugh_series) if category != "romantic" else []
    present = [k for k, v in (("loud", loud_n), ("visual", visual_n),
                              ("laugh", laugh_series)) if v]
    if clauses:
        present += ["text", "pause"]

    cand = {}
    for i in eligible:
        c = clauses[i]
        cand[round(c["start"], 2)] = {
            "idx": i, "text": c["text"], "via": "clause",
            "end": c["end"], "laugh": 0.0, "laugh_event": False}
    for onset_t, strength in onsets:
        if category == "performance":
            t = round(onset_t, 2)
            if t >= 1.0:
                meta = cand.setdefault(t, {"idx": None, "text": "",
                                           "via": "laugh_onset",
                                           "end": onset_t + 1.0,
                                           "laugh": 0.0,
                                           "laugh_event": False})
                meta["laugh"] = max(meta["laugh"], strength * 0.5)
            continue
        bt, btext, how = backtrack_to_sentence(onset_t, clauses)
        bt = round(bt, 2)
        if bt < 1.0:
            continue
        if bt in cand:
            cand[bt]["laugh"] = max(cand[bt]["laugh"], strength * 0.5)
            cand[bt]["laugh_onset_s"] = onset_t
        elif how == "fixed_backtrack_no_sentence":
            cand[bt] = {"idx": None, "text": "", "via": how,
                        "end": bt + 1.0, "laugh": strength * 0.5,
                        "laugh_event": False, "laugh_onset_s": onset_t}
    for w in event_windows or []:
        if w.get("event") in ("<|Laughter|>", "<|Applause|>") \
                and category != "romantic":
            bt, _, how = backtrack_to_sentence(w["start"], clauses)
            bt = round(bt, 2)
            if bt in cand:
                cand[bt]["laugh"] = max(cand[bt]["laugh"], 0.9)
                cand[bt]["laugh_event"] = True
    if not clauses or category == "performance":
        for series in (loud_n, visual_n):
            for t, v in sorted(series.items(), key=lambda kv: -kv[1])[:8]:
                if t >= 1.0 and all(abs(t - c) > 2.0 for c in cand):
                    cand[t] = {"idx": None, "text": "", "via": "signal_peak",
                               "end": t + 0.5, "laugh": 0.0,
                               "laugh_event": False}

    scored = []
    for t, meta in cand.items():
        i = meta["idx"]
        detail = {
            "text": text_detail.get(i, 0.0) if i is not None else 0.0,
            "laugh": round(min(meta["laugh"], SINGLE_CAP), 3),
            "loud": round(min(_window_mean(loud_n, t, meta["end"]),
                              lv_cap), 3),
            "visual": round(min(_window_mean(visual_n, t, meta["end"]),
                                lv_cap), 3),
            "pause": 0.0,
        }
        if i is not None and i > 0:
            gap = clauses[i]["start"] - clauses[i - 1]["end"]
            detail["pause"] = round(min(max(gap - 0.3, 0.0) / 1.2, 1.0)
                                    * SINGLE_CAP, 3)
        total = sum(weights[k] * detail[k] for k in weights)
        lv_contrib = weights["loud"] * detail["loud"] \
            + weights["visual"] * detail["visual"]
        if lv_contrib > lv_sum_cap:
            total -= lv_contrib - lv_sum_cap
        text_abs = adj[i] if i is not None else 0.0
        resonance = 0.0
        if (text_abs >= RESONANCE_TEXT_MIN or meta["laugh_event"]) and \
                (detail["laugh"] >= 0.5 or detail["loud"] >= 0.5
                 or detail["visual"] >= 0.5):
            resonance = bonus
            total += resonance
        if i is None and category != "performance":
            total *= 0.55
        bright = [k for k, v in detail.items()
                  if v >= 0.55 and weights.get(k, 0) > 0]
        dur_c = max(meta["end"] - t, 0.0)
        scored.append({
            "at_s": t, "anchor_s": t,
            "emphasis_s": round(t + min(0.8, dur_c * 0.35), 2),
            "score": round(total, 4),
            "proposition": meta["text"], "via": meta["via"],
            "signals": detail, "bright_signals": bright,
            "text_abs": round(text_abs, 3),
            "text_features": notes[i] if i is not None else {},
            "laugh_onset_s": meta.get("laugh_onset_s"),
            "desc_anchor": i is not None and i == desc_hit,
            "resonance": resonance,
            "confidence": ("high" if text_abs >= 0.6 and resonance
                           else "medium" if text_abs >= 0.35 or resonance
                           else "low"),
        })
    def sort_key(c):
        # desc D1 命中硬门（G §2.2）：作者原话锚点不被信号候选压过
        if c.get("desc_anchor"):
            return (-1, -c["score"])
        tier = 0
        if category != "performance" and not c["proposition"]:
            tier = 1
        return (tier, -c["score"])
    scored.sort(key=sort_key)
    picked = []
    for c in scored:
        if all(abs(c["at_s"] - p["at_s"]) >= min_gap_s for p in picked):
            picked.append(c)
        if len(picked) >= top_n:
            break
    max_text_abs = max(adj) if adj else 0.0
    return {"candidates": picked, "category": category,
            "weights": weights, "signals_present": present,
            "signals_missing": ["danmaku_audience"],
            "desc_anchor_quote": anchor_quote,
            "desc_anchor_hit": desc_hit is not None,
            "abstain": bool(clauses and max_text_abs < 0.35
                            and not any(c["laugh_event"]
                                        for c in cand.values())),
            "note": "无弹幕，观众路缺失不伪造；anchor 与 emphasis 分离，"
                    "验证只比 anchor"}


def baseline_rms_peak(rms, duration_s, top_n=3, min_gap_s=4.0):
    """基线：纯音频 RMS 峰值（0.5s 窗、跳过前 10%），同口径 top3。"""
    pts = [(float(t), float(v)) for t, v in (rms or [])
           if t >= duration_s * 0.10]
    pts.sort(key=lambda x: -x[1])
    picked = []
    for t, v in pts:
        if all(abs(t - p) >= min_gap_s for p in picked):
            picked.append(t)
        if len(picked) >= top_n:
            break
    return picked
