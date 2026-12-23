"""钩子质量评分 hook_score v4（2026-12-22 机制改版）。

只用 desc、genre、duration、前 3.0 秒 ASR/OCR 与前 3.0 秒音画信号。
v1+v2+v3 共 126 条已揭盲样本只作训练拟合与留一来源检查，不宣称盲测；
本版不按任一单集样本回调数值、不写 sample_id 特例，改动均为可泛化机制：

1. desc 去鸡汤（v3）：通用抽象情感命题若缺具体人物、地点、事件或动作
   锚点，语义维度与 specificity 封顶降权；具体人设/场景/关系命题保留。
2. humor 执行信号（v3）：挑战规则明确度与开场声音动态、画面运动、
   笑声/动作突变共同计分，执行加成受规则明确度门控，感官不能单独成钩。
3. OCR 命题/界面噪声分类（v4）：OCR 按段分类——命题文本（烧录字幕/
   标题句）才进入语义特征；HUD、弹幕/聊天行、玩家 ID、装备/菜单名、
   数字串、水印/房间号等界面噪声不推高 specificity/clarity。界面噪声
   占比高时整路 OCR 可靠性门控降权（噪声帧里残存的命题样碎片多为
   弹幕/歌词/聊天，不是作者字幕）。中央标题区（region=center/title 或
   kind=title）是作者刻意叠加的标题，默认命题且不受界面占比门控。
4. ASR 碎片门控（v4）：短反应碎片（「什么意思啊」「真想笑啊」类）、
   重复误识不触发疑问钩子，clarity 封顶；完整疑问句不受影响。
5. 来源内校准（v4）：score_hook 不接收 source、无来源硬编码加分，
   desc 仅凭存在/长度不加分（clarity 只取承载命题的那一路）；
   predict_manifest 另给 within_source_percentile 供同来源批次内排序，
   不用于跨来源比较。
6. load_opening_ocr（v4 修）：{sample_id,text,pairs} 格式按 pairs 的
   时间戳/区域解析，整段聚合 text 不再记为 t=0。
7. 存在阈值 HOOK_PRESENT_THRESHOLD 沿用 v3 写死值，本版未重拟合。

确定性、可解释：语义四维为核，clarity 作乘子。缺失信号如实标注。
"""
import argparse
import json
import math
import re
import struct
import subprocess
from pathlib import Path

OPENING_S = 3.0

SEMANTIC_WEIGHTS = {
    "curiosity_gap": 0.30,
    "conflict_contrast": 0.27,
    "stakes": 0.24,
    "specificity": 0.19,
}
SENSORY_MAX_BONUS = 0.08
DELAY_MAX_PENALTY = 10.0
CONFUSION_MAX_PENALTY = 10.0
NO_HOOK_SEMANTIC = 0.15
# 76 条训练集分组交叉验证后写死（见 hook-blindtest-v3/training-report.md）；
# 存在判定 = hook_score >= 阈值且 onset 非空，新盲测不得事后调。
HOOK_PRESENT_THRESHOLD = 35.0

_QUESTION = ["？", "?", "为什么", "怎么", "什么", "谁", "哪", "能不能",
             "会不会", "是不是", "有没有", "吗", "呢", "到底", "难道",
             "凭什么", "何必", "怎么会", "敢不敢"]
_CURIOSITY = ["没想到", "居然", "竟然", "最后", "结果", "原来", "秘密",
              "真相", "下一秒", "后来", "别划走", "看到最后", "猜猜",
              "你敢信", "万万没想到", "谁能想到", "千万别", "如果", "假如",
              "看谁", "谁先", "要是", "只要"]
_CONTRAST = ["唯独", "只有", "偏偏", "反而", "反倒", "明明", "本以为",
             "却", "但是", "可是", "不是", "而是", "不只是", "宁愿",
             "平时不", "从来不", "从没", "第一次", "不这么", "不这样",
             "再也", "回不去", "来不及", "等不到", "见不到"]
_CONFLICT = ["挑战", "憋笑", "不能笑", "不许", "规则", "输", "赢", "对决",
             "卧底", "惩罚", "嘴硬", "拒绝", "背叛", "吵", "失败",
             "淘汰", "比赛", "敢不敢", "别笑", "忍住", "破防", "绷不住",
             "越界", "拉黑", "冷战", "误会", "吃醋", "分手", "前任",
             "不回消息", "不回我", "已读不回", "只是朋友", "朋友而已",
             "别走", "不要走", "不许走", "放手", "挽留"]
_STAKES_ROMANCE = ["爱", "喜欢", "错过", "遗憾", "承诺", "一生", "永远",
                   "离开", "拥有", "心动", "告白", "结婚", "分手", "想念",
                   "记得", "等待", "唯一", "认准", "陪你", "嫁", "娶",
                   "心疼", "委屈", "眼泪", "哭了", "舍不得", "放不下",
                   "忘不了", "忍不住", "不敢", "想你", "等你", "怕你",
                   "暧昧", "心尖", "偏爱", "例外", "形容词"]
_STAKES_GENERAL = ["钱", "命", "死", "活", "机会", "最后一次", "代价",
                   "后悔", "失去", "赢得", "证明", "万", "元"]
_CHALLENGE = ["挑战", "规则", "憋笑", "不能笑", "不许笑", "敢不敢", "卧底"]
_REVEAL = ["最后", "结果", "原来", "下一秒", "后来", "真相", "揭晓"]
_FILLER = ["嗯", "啊", "那个", "就是", "然后", "呃", "哦"]
_RELATION_NOUNS = ["朋友", "兄弟", "姐妹", "前任", "女朋友", "男朋友",
                   "老婆", "老公", "对象", "喜欢的人", "那个人", "她", "他"]
_PERSON = ["我", "你", "他", "她", "我们", "你们", "他们"]
_EMOTION_PRED = ["爱", "喜欢", "想", "怕", "哭", "笑", "疼", "舍不得",
                 "放不下", "忘不了", "忍不住", "不敢", "后悔", "错过",
                 "等", "陪", "离开", "记得", "心动", "委屈"]
# 通用鸡汤标记：抽象价值判断/普适命题，本身不构成具体情节。
_GENERIC_SOUP = ["真正适合", "适合你的人", "爱而不得", "人生低谷", "陪着你一起走",
                 "懂得所有虚伪", "保持真诚", "必杀技", "成为了形容词",
                 "感觉至上", "江南第一深情", "人间清醒", "承诺只有听的人记得",
                 "最伤人的不是", "爱你的人是看不到", "所有虚伪", "永远",
                 "一生", "每个人", "谁都", "真正的兄弟", "情义", "默契",
                 "低谷的时候", "愿意陪", "心尖", "偏爱", "例外"]
_ABSTRACT = ["爱情", "人生", "真诚", "虚伪", "承诺", "遗憾", "陪伴",
             "深情", "清醒", "感觉", "形容词", "情义", "默契", "低谷"]
# 具体锚点：可指认的人物称谓、地点、时间、事件动作或实物场景。
_CONCRETE_PATTERNS = [
    r"[一-鿿]{2,4}(老师|哥哥|姐姐|弟弟|妹妹|朋友|老婆|老公|对象)",
    # 注：直播间/房间号是平台界面语境，不是叙事场景，不作具体锚点。
    r"(杭州|上海|北京|广州|深圳|成都|重庆|南京|武汉|西安|长沙|天津|苏州|西塘|学校|医院|公司|家里|门口|路上|店里|饭桌|婚礼|机场|车站)",
    r"(今天|昨天|昨晚|今晚|刚才|那天|第一次|第一面|三年|两年|一年|三个月|半夜|凌晨)",
    r"(做了顿饭|做饭|见面|见她|见他|打电话|发消息|不回消息|删了|拉黑|结婚|分手|告白|哭了|笑了|冷静|下次要小心|照镜子|吃辣|嘴硬|憋住|笑出声|输了|认输|离开了|回来了|等了|去了|来了)",
    r"(红烧肉|烟花|礼物|手机|消息|电话|辣椒|镜子|饭|门|车|墙面|小说人物)",
]

_HASHTAG_RE = re.compile(r"#[^\s#]+")
_MENTION_RE = re.compile(r"@[^\s@#]+")
_CODE_RE = re.compile(r"[A-Za-z]{1,4}\d{3,}|\d{3,}[A-Za-z]+")
# 有意义数字：数字+单位（时间/次数/金额/年龄），裸数字串不算
_MEANINGFUL_NUMBER_RE = re.compile(
    r"(\d+(?:\.\d+)?|[一二三四五六七八九十百千万两]+)\s*"
    r"(秒|分钟|小时|天|年|月|次|岁|万|元|块|%|个人|遍|回)")
_QUOTE_RE = re.compile(r"[“\"「](.{2,30})[”\"」]")


def _hits(text, words):
    return [w for w in words if w in text]


def _sat(n, k=2.0):
    return 1.0 - math.exp(-max(n, 0) / k)


def strip_noise(text):
    """去掉 @账号、字母数字编码（如话题编号/货号），保留中文词面。"""
    if not text:
        return ""
    t = _MENTION_RE.sub(" ", str(text))
    t = _CODE_RE.sub(" ", t)
    return t.strip()


def clean_desc(desc):
    if not desc:
        return ""
    return strip_noise(desc).replace("#", " ").strip()


def split_desc(desc):
    """desc 拆主句与 hashtag 词面；hashtag 观众可见但降权。"""
    if not desc:
        return "", ""
    raw = strip_noise(desc)
    tags = _HASHTAG_RE.findall(raw)
    main = _HASHTAG_RE.sub(" ", raw).strip()
    tag_text = " ".join(t.lstrip("#") for t in tags)
    return main, tag_text


def hashtag_ratio(desc):
    if not desc:
        return 0.0
    tags = "".join(_HASHTAG_RE.findall(str(desc)))
    return min(len(tags) / max(len(str(desc)), 1), 1.0)


def truncate_segments(segments, limit_s=OPENING_S):
    """只取 limit_s 之前的 token；跨界无 token 时间的段落整段丢弃。"""
    pairs = []
    for seg in segments or []:
        if float(seg.get("start", 0)) >= limit_s:
            continue
        tokens = seg.get("tokens") or []
        stamps = seg.get("timestamps") or []
        if tokens and stamps and len(tokens) == len(stamps):
            for tok, t in zip(tokens, stamps):
                if float(t) <= limit_s:
                    pairs.append((str(tok), float(t)))
        elif float(seg.get("end", 0)) <= limit_s:
            pairs.append((str(seg.get("text", "")), float(seg.get("start", 0))))
    return "".join(t for t, _ in pairs).strip(), pairs


def _structure_signals(t):
    """结构模式（隐含语义），返回 dict 计数。全部为通用语言模式。"""
    s = {}
    # 对照结构
    s["contrast_structure"] = (
        (1 if re.search(r"不是.{1,12}[，,]?是", t) else 0)
        + (1 if re.search(r"可以.{1,10}但|宁愿.{1,10}也", t) else 0)
        + (1 if re.search(r"说的不是|指的不是", t) else 0))
    # 关系身份命题：你是我…的人 / 我是你的… / 他是我的…
    s["relation_identity"] = 1 if re.search(
        r"(你|他|她)是(我|我们).{0,8}(人|唯一|例外|全部)|我是(你|他|她)的", t) else 0
    # 关系边界被点破
    s["relation_boundary"] = 1 if re.search(
        r"只是朋友|朋友而已|越界|不回(消息|我)|已读不回|拉黑|删了(我|他|她)", t) else 0
    # 条件利害：如果/只要/要是…就…；再…就…
    s["conditional"] = (
        (1 if re.search(r"(如果|假如|要是|只要).{1,16}就", t) else 0)
        + (1 if re.search(r"再.{1,8}就", t) else 0))
    # 偏离常态
    s["deviation"] = 1 if re.search(
        r"平时(也)?不|从来不|从没|第一次|不这么|不这样|居然还|竟然还", t) else 0
    # 未完叙事开场：记得/以前/那天 + 人物，且句子未收束
    s["narrative_setup"] = 1 if (
        re.search(r"(记得|以前|那天|有一次|曾经)", t)
        and re.search(r"(女的|男的|朋友|前任|她|他|你|人)", t)) else 0
    # 未完从句结尾（之后/然后/但是/因为/所以/如果 收尾）
    s["unfinished"] = 1 if re.search(
        r"(之后|但是|可是|因为|如果|的时候|那一刻)[。！？!?…]*$", t.strip()) else 0
    # 第一人称告白
    s["confession"] = 1 if re.search(
        r"我(真的)?(不敢|舍不得|放不下|忘不了|忍不住|后悔|怕|错过了|等了|想你)", t) else 0
    # 直接称呼 + 情感/禁止谓词（对"你"说话）
    s["direct_address"] = 1 if re.search(
        r"你(别|不要|不许|敢|为什么|怎么|到底|真的|听我说|知道吗)", t) else 0
    # 禁止/命令
    s["prohibition"] = 1 if re.search(r"(千万)?别(走|笑|划走|哭|回头)|不要(走|回头)|不许", t) else 0
    # 转变/成为（身份或关系变化）
    s["transformation"] = 1 if re.search(r"成为了|变成了|成为|变成|形容词", t) else 0
    # 人物 + 情感谓词共现（命题性）。先剥掉含情感字但非情感谓词的
    # 复合词（梦想/理想/思想的「想」不是想念），防子串误触发。
    t_emo = re.sub(r"梦想|理想|思想|幻想", "", t)
    s["person_emotion"] = 1 if (
        any(p in t for p in _PERSON) and any(e in t_emo for e in _EMOTION_PRED)) else 0
    # 挑战格式命名（规则命题）：挑战+约束词共现
    s["challenge_format"] = 1 if ("挑战" in t and re.search(
        r"憋笑|不能笑|不许|规则|输|赢|忍住|别笑", t)) else 0
    # 引号内含谓词/情感才算命题引语，纯名词引语不算
    s["quote_proposition"] = 0
    for q in _QUOTE_RE.findall(t):
        if re.search(r"是|不|没|爱|想|怕|别|要|会|能|敢|哭|笑|等|走|来", q):
            s["quote_proposition"] = 1
    # 枚举清单（1.…2.…）：开场只给了前几条，后续条目本身是未完问题。
    s["enumeration"] = 1 if len(re.findall(r"(?:^|\s)\d{1,2}[.、]\s*[一-鿿]", t)) >= 2 else 0
    # 揭示承诺：看完/接下来…就明白/知道（作者明示答案在后面）。
    s["reveal_promise"] = 1 if re.search(
        r"(看完|看到最后|接下来|往下看).{0,8}(明白|知道|懂|揭晓|答案)", t) else 0
    return s


def genericity(text):
    """通用鸡汤程度与具体锚点数。返回 (genericity 0-1, concrete_n)。

    普适抽象命题若没有可指认的人物/地点/事件/动作，只是价值判断，
    观众没有具体问题可等；具体锚点越多，鸡汤折扣越小。
    """
    t = strip_noise(text or "").replace("#", " ")
    soup = len(_hits(t, _GENERIC_SOUP))
    abstract = len(_hits(t, _ABSTRACT))
    universal = 1 if re.search(r"真正|所有|永远|一生|每个人|谁都|不是.{1,12}是", t) else 0
    concrete = sum(1 for p in _CONCRETE_PATTERNS if re.search(p, t))
    raw = 0.45 * soup + 0.25 * abstract + 0.35 * universal
    gen = _sat(raw, 1.2) * (1.0 if concrete == 0 else 0.45 if concrete == 1 else 0.15)
    return round(gen, 4), concrete


# ASR 反应碎片：直播/闲聊里的即时反应口头禅，本身不提出可等待的问题。
_ASR_REACTION = ["什么意思", "真想笑", "笑死我", "笑死", "哈哈哈", "我去",
                 "卧槽", "哎呀", "妈呀", "天哪", "真的假的"]


def asr_fragment_info(text):
    """ASR 碎片判定（泛化机制）：短、重复误识或纯反应口头禅。

    完整疑问句（有主谓/宾语、长度足够）不是碎片；「什么意思啊」
    「真想笑啊」「我我很我」这类碎片/误识不得触发疑问钩子。
    """
    t = strip_noise(text or "").replace("#", " ").strip()
    chars = re.findall(r"[一-鿿A-Za-z]", t)
    meaningful = len(chars)
    repetition = 0.0
    if meaningful:
        repetition = max(chars.count(c) for c in set(chars)) / meaningful
    reaction = any(w in t for w in _ASR_REACTION) and meaningful <= 8
    garbled = meaningful >= 4 and repetition >= 0.5
    fragment = bool(meaningful <= 5 or reaction or garbled)
    return {"meaningful": meaningful, "repetition": round(repetition, 4),
            "reaction": bool(reaction), "garbled": bool(garbled),
            "fragment": fragment}


def text_features(text, genre="", weight=1.0, source="opening"):
    """单路文本语义特征 0-1。weight<1 用于 hashtag 降权路。

    source=desc 时通用鸡汤折扣最强；ASR/OCR 是观众实际听见/看见的
    开场内容，折扣减半，避免误伤现场命题。
    """
    t = strip_noise(text or "").replace("#", " ").strip()
    if not t:
        return None
    q = _hits(t, _QUESTION)
    cur = _hits(t, _CURIOSITY)
    con = _hits(t, _CONTRAST)
    conflict = _hits(t, _CONFLICT)
    stakes = _hits(t, _STAKES_ROMANCE + _STAKES_GENERAL)
    # 数字条件化：仅带单位数字小额计入，同一数字不重复计，封顶 1 个
    numbers = []
    seen_num = set()
    for m in _MEANINGFUL_NUMBER_RE.finditer(t):
        key = m.group(0)
        if key not in seen_num:
            seen_num.add(key)
            numbers.append(key)
    numbers = numbers[:1]
    relation_nouns = _hits(t, _RELATION_NOUNS)
    meaningful = len(re.findall(r"[一-鿿A-Za-z]", t))
    st = _structure_signals(t)
    # ASR 碎片疑问门控：碎片/误识里的疑问词不算疑问钩子；完整命题
    # 结构（关系/告白/条件/叙事/直接称呼）成立时短句仍可触发。
    frag = asr_fragment_info(t) if source == "asr" else None
    strong_structure = any(st[k] for k in (
        "relation_identity", "relation_boundary", "confession",
        "conditional", "narrative_setup", "direct_address", "enumeration"))
    question_gated = bool(frag and q and not strong_structure
                          and (frag["fragment"] or meaningful < 7))
    if question_gated:
        q = []

    curiosity_n = (len(q) + 1.5 * len(cur)
                   + 1.6 * st["narrative_setup"]
                   + (1.2 * st["unfinished"] if meaningful >= 8 else 0)
                   + 1.4 * st["conditional"] + 1.0 * st["transformation"]
                   + 0.8 * st["direct_address"]
                   + 0.9 * st["relation_identity"]
                   + 0.9 * st["relation_boundary"]
                   + 0.9 * st["deviation"] + 0.6 * st["confession"]
                   + 0.9 * st["enumeration"] + 1.0 * st["reveal_promise"])
    conflict_n = (len(con) + 2.0 * st["contrast_structure"]
                  + 0.8 * len(conflict)
                  + 1.8 * st["relation_boundary"] + 1.4 * st["deviation"]
                  + 1.2 * st["prohibition"] + 1.0 * st["conditional"]
                  + 1.2 * st["challenge_format"])
    stakes_n = (len(stakes)
                + 1.8 * st["relation_identity"] + 1.4 * st["confession"]
                + 1.2 * st["relation_boundary"] + 0.6 * st["deviation"]
                + 1.0 * st["person_emotion"] + 1.0 * st["conditional"]
                + (0.5 if genre == "romance" and stakes else 0))
    specificity_n = (0.5 * len(numbers) + 1.0 * st["quote_proposition"]
                     + 0.6 * min(len(relation_nouns), 2)
                     + (0.0 if frag and frag["fragment"] else
                        1.0 if meaningful >= 12 else 0.4 if meaningful >= 6 else 0.0))
    gen, concrete_n = genericity(t)
    # 具体命题：可指认人物/地点/事件本身提出「发生了什么」的问题，
    # 即使没有情感触发词也应计入好奇与利害（短人设/场景 desc 不再归零）。
    # 纯时间词（今天/昨天）不算强锚点，日常闲聊不因此成钩。
    strong_concrete = sum(1 for i, p in enumerate(_CONCRETE_PATTERNS)
                          if i != 2 and re.search(p, t))
    if strong_concrete >= 1 and (st["quote_proposition"] or meaningful >= 6):
        curiosity_n += 0.9 * min(strong_concrete, 2)
        stakes_n += 0.6 * min(strong_concrete, 2)
    if re.search(r"体验|模拟|专访|带你|实测|挑战赛", t) and strong_concrete >= 1:
        curiosity_n += 0.8
    # 具体锚点本身是 specificity；抽象长文案不因字多自动具体。
    specificity_n += 0.55 * min(concrete_n, 3)
    if gen > 0.35 and concrete_n == 0:
        specificity_n = min(specificity_n, 0.7)
    curiosity = _sat(curiosity_n * weight, 2.0)
    contrast = _sat(conflict_n * weight, 2.0)
    stakes_s = _sat(stakes_n * weight, 2.0)
    specificity = _sat(specificity_n * weight, 2.0)
    # 鸡汤折扣：desc 全额，现场 ASR/OCR 半额。折扣作用于语义维，
    # 不作用于 clarity（句子本身可能很清楚，只是没有具体问题可等）。
    discount = 1.0 - (0.55 if source == "desc" else 0.28) * gen
    curiosity *= discount
    contrast *= discount
    stakes_s *= discount
    if source == "desc" and gen > 0.35 and concrete_n == 0:
        specificity = min(specificity, 0.35)
    clarity = _sat(meaningful / 6.0, 1.6)
    if re.search(r"是|有|会|能|想|爱|不|没|要|敢|让|把|被", t):
        clarity = min(1.0, clarity + 0.15)
    if st["person_emotion"] or st["relation_identity"]:
        clarity = min(1.0, clarity + 0.1)
    if frag and frag["fragment"] and not strong_structure:
        # 碎片/误识没有可读命题，clarity 封顶，不得靠字数饱和。
        clarity = min(clarity, 0.45)
    return {
        "clarity": round(clarity, 4),
        "curiosity_gap": round(curiosity, 4),
        "conflict_contrast": round(contrast, 4),
        "stakes": round(stakes_s, 4),
        "specificity": round(specificity, 4),
        "_hits": {"question": q, "curiosity": cur, "contrast": con,
                  "conflict": conflict, "stakes": stakes,
                  "numbers": numbers,
                  "structure": sum(v for v in st.values())},
        "_structures": {k: v for k, v in st.items() if v},
        "_meaningful": meaningful,
        "_genericity": gen,
        "_concrete_n": concrete_n,
        "_asr_fragment": bool(frag and frag["fragment"]),
        "_question_gated": question_gated,
        "_text": t,
    }


def _merge_features(feats):
    """多路合并：max 为主、次路印证加成 dim = max + 0.25*min*(1-max)。"""
    present = [f for f in feats if f]
    if not present:
        return None
    merged = {}
    for k in ("curiosity_gap", "conflict_contrast", "stakes", "specificity"):
        vals = sorted((f[k] for f in present), reverse=True)
        top = vals[0]
        second = vals[1] if len(vals) > 1 else 0.0
        merged[k] = round(top + 0.25 * second * (1.0 - top), 4)
    # clarity 描述承载钩子命题的那一路：只在语义接近最强路的通道里取
    # 最大值。弱 desc/噪声文本仅凭存在与字数不得抬高 clarity（来源内
    # 校准：desc 存在本身不是加分项）。
    semantics = [_semantic(f) for f in present]
    top_sem = max(semantics) if semantics else 0.0
    merged["clarity"] = max(
        (f["clarity"] for f, s in zip(present, semantics)
         if s >= 0.5 * top_sem), default=0.0)
    hits = {}
    structures = {}
    for f in present:
        for k, v in f["_hits"].items():
            if isinstance(v, list):
                hits[k] = sorted(set(hits.get(k, []) + v))
            else:
                hits[k] = hits.get(k, 0) + v
        for k, v in f.get("_structures", {}).items():
            structures[k] = structures.get(k, 0) + v
    merged["_hits"] = hits
    merged["_structures"] = structures
    merged["_meaningful"] = sum(f["_meaningful"] for f in present)
    merged["_genericity"] = min(f.get("_genericity", 0.0) for f in present)
    merged["_concrete_n"] = sum(f.get("_concrete_n", 0) for f in present)
    return merged


def _scale_feature(feat, factor, scale_clarity=False):
    """缩放一路特征的语义维（desc 鸡汤/OCR 可靠性门控）。

    默认 clarity 不变（鸡汤句本身可能很清楚）；OCR 界面占比门控时
    scale_clarity=True，噪声帧残存碎片的 clarity 一并压低。
    """
    if not feat or factor >= 0.999:
        return feat
    out = dict(feat)
    for k in ("curiosity_gap", "conflict_contrast", "stakes", "specificity"):
        out[k] = round(feat[k] * factor, 4)
    if scale_clarity:
        out["clarity"] = round(feat["clarity"] * (0.4 + 0.6 * factor), 4)
    return out


# ---- OCR 命题 vs 界面噪声分类（v4） ----
# 泛化理由：烧录字幕/标题是作者命题，HUD/弹幕/ID/装备名/数字串是界面
# 状态，两者词面都可能「具体」，但只有前者提出观众可等待的问题。分类只
# 用文本形态（句式、界面词表、数字/编码占比、聊天行格式）与区域/类型
# 元数据，不用来源名、不记具体样本。
_CENTER_REGIONS = {"center", "centre", "middle", "central", "title"}
_NOISE_KINDS = {"danmaku", "chat", "hud", "ui", "system", "watermark",
                "gift", "promo"}
_PROP_KINDS = {"title", "subtitle", "caption"}
# 界面/系统/菜单词表：游戏与直播 UI 的通用功能词，不是命题谓词。
_UI_RE = re.compile(
    r"开始游戏|切换模式|交易行|改枪|装备栏|打开.{0,4}栏|总览|下一名玩家|"
    r"本地搜索|搜索结果|生成标点|开启.{0,4}模式|离开了队伍|加入了队伍|"
    r"进入.{0,4}(房间|游戏|特勤)|命中.{0,6}伤害|被击中|剩\s*\d+\s*HP|"
    r"(输掉|赢得)回合|队伍奖励|房间号|直播间号|展开\s*\d+\s*条回复|"
    r"\d+\s*(小时|分钟|天)前.{0,6}回复|订阅|点个关注|关注主播|双击屏幕|"
    r"感谢.{0,4}(老板|礼物|关注)|原声\s*[:：]")
# 装备/道具名词：无谓词时是物品栏标签，不是命题。
_ITEM_RE = re.compile(
    r"战术头盔|头盔|防弹衣|安全箱|止疼片|烟雾弹|闪光弹|弹匣|步枪|手枪|"
    r"狙击枪|背包|绷带|医疗包|瞄准镜|护甲|子弹|手雷")
_PREDICATE_RE = re.compile(
    r"不是|没有|为什么|怎么|什么|谁|如果|但是|宁愿|可以|不行|"
    r"是|没|不|要|会|能|想|爱|别|让|把|被|就|都|也|还|了|的|吗|呢|"
    r"去|来|看|说|问|走|笑|哭|等|陪|离开|回来|有|对|给|跟|和|却|只有")
_WATERMARK_RE = re.compile(
    r"^(bilibili|bilbili|bilibii|bilbi|huya|douyin|kuaishou|"
    r"虎牙直播|斗鱼直播|抖音|快手|直播|房间号)[\s\W]*$", re.I)


def _char_counts(t):
    zh = len(re.findall(r"[一-鿿]", t))
    latin = len(re.findall(r"[A-Za-z]", t))
    digits = len(re.findall(r"\d", t))
    return zh, latin, digits


def classify_ocr_segment(text, region=None, kind=None, confidence=None):
    """单段 OCR 分类：proposition / uncertain / noise + 理由 + 是否中央区。

    region=center/title 或 kind=title/subtitle 是作者叠加文本，默认命题
    （硬噪声如 ID/数字串除外）；kind=danmaku/hud/ui/system/watermark
    直接判噪声。其余按文本形态判：句式/语义命中为命题，界面形态为
    噪声，短名词短语为 uncertain（降权，不单独成钩）。
    """
    t = str(text or "").strip()
    region = str(region or "").lower() or None
    kind = str(kind or "").lower() or None
    center = region in _CENTER_REGIONS or kind == "title"
    if not t:
        return {"label": "noise", "reason": "empty", "center": center}
    zh, latin, digits = _char_counts(t)
    # 硬噪声：ID/编码/长数字串/时间戳/水印，任何区域都不成命题。
    if re.search(r"(CNUID|PLAYER\s?ID|HID|UID)\s*[:：]?\s*\d", t, re.I) \
            or re.search(r"\d{8,}", t) or re.fullmatch(r"\d{5,}", t):
        return {"label": "noise", "reason": "id_or_digit_string", "center": center}
    if _WATERMARK_RE.match(t) or "房间号" in t:
        return {"label": "noise", "reason": "watermark", "center": center}
    if re.fullmatch(r"[\d:./\s]+", t) or (
            re.search(r"\d{1,2}:\d{2}", t) and zh <= 2):
        return {"label": "noise", "reason": "timestamp", "center": center}
    if digits >= 4 and digits > zh:
        return {"label": "noise", "reason": "digit_dominant", "center": center}
    if kind in _NOISE_KINDS:
        return {"label": "noise", "reason": f"kind_{kind}", "center": center}
    if center or kind in _PROP_KINDS:
        return {"label": "proposition",
                "reason": "center_title" if center else f"kind_{kind}",
                "center": center}
    # 软噪声：界面形态（中央标题已在上面豁免）。
    if re.match(r"^[\[【][^\]】]{1,14}[\]】]", t):
        return {"label": "noise", "reason": "bracket_channel_or_tag", "center": center}
    if re.search(r"\[[A-Z]{1,6}\]", t) or re.search(r"\b(HP|AMMO|CTRL)\b", t):
        return {"label": "noise", "reason": "hud_key_or_stat", "center": center}
    if _UI_RE.search(t):
        return {"label": "noise", "reason": "ui_or_system", "center": center}
    predicate = bool(_PREDICATE_RE.search(t))
    if _ITEM_RE.search(t) and not predicate:
        return {"label": "noise", "reason": "item_label", "center": center}
    if re.search(r"[¥$]\s*\d", t) and zh <= 4:
        return {"label": "noise", "reason": "price_or_payment_ui", "center": center}
    if re.search(r"\d+(\.\d+)?\s*/\s*\d+", t) and zh <= 3:
        return {"label": "noise", "reason": "ratio_stat", "center": center}
    if zh <= 6 and re.search(r"守护$", t) and not predicate:
        return {"label": "noise", "reason": "live_badge", "center": center}
    # 聊天/弹幕行「名字：内容」：冒号前是无谓词的名字短语。
    m = re.match(r"^([^：:]{2,12})[：:](.*)$", t)
    if m and not _PREDICATE_RE.search(m.group(1)) \
            and not re.search(r"我|你|他|她", m.group(1)):
        return {"label": "noise", "reason": "chat_line", "center": center}
    if zh == 0:
        words = re.findall(r"[A-Za-z]+", t)
        if len(words) >= 4:
            label, reason = "proposition", "latin_sentence"
        elif re.search(r"bili|huya|douyin|live", t, re.I):
            label, reason = "noise", "watermark"
        else:
            label, reason = "uncertain", "latin_name_or_code"
        return {"label": label, "reason": reason, "center": center}
    if latin >= 2 and zh <= 6 and not predicate:
        return {"label": "uncertain", "reason": "name_like", "center": center}
    # 命题：句式完整，或语义触发词 + 足够长度，或枚举条目。
    semantic_hit = bool(_hits(t, _QUESTION + _CURIOSITY + _CONTRAST
                              + _CONFLICT + _STAKES_ROMANCE))
    enumeration = bool(re.match(r"^\d{1,2}[.、]\s*[一-鿿]", t))
    if (zh >= 6 and predicate) or zh >= 12 or enumeration \
            or (semantic_hit and zh >= 5 and predicate):
        label, reason = "proposition", "sentence_like"
    else:
        label, reason = "uncertain", "short_phrase"
    if label == "proposition" and confidence is not None \
            and float(confidence) < 0.5:
        label, reason = "uncertain", "low_ocr_confidence"
    return {"label": label, "reason": reason, "center": center}


def normalize_ocr_segments(ocr_text="", ocr_pairs=None, ocr_segments=None):
    """统一 OCR 输入为段列表 [{text,ts,region,kind,confidence}]。

    优先级：ocr_segments（带区域/类型）> ocr_pairs（元组或 dict）>
    ocr_text（无结构时按空白切段再分类）。给了结构化段就不再叠加
    聚合文本，避免同一字幕重复计分。
    """
    segments = []
    raw = ocr_segments or ocr_pairs
    if raw:
        for item in raw:
            if isinstance(item, dict):
                text = item.get("text", "")
                ts = item.get("ts", item.get("t0", item.get("start", 0.0)))
                segments.append({
                    "text": str(text), "ts": float(ts or 0.0),
                    "region": item.get("region"), "kind": item.get("kind"),
                    "confidence": item.get("confidence")})
            elif isinstance(item, (list, tuple)) and item:
                segments.append({
                    "text": str(item[0]),
                    "ts": float(item[1]) if len(item) > 1 else 0.0,
                    "region": item[2] if len(item) > 2 else None,
                    "kind": item[3] if len(item) > 3 else None,
                    "confidence": None})
    elif ocr_text:
        for part in re.split(r"\s+", str(ocr_text).strip()):
            if part:
                segments.append({"text": part, "ts": 0.0, "region": None,
                                 "kind": None, "confidence": None})
    return [s for s in segments if s["text"].strip() and s["ts"] <= OPENING_S]


def _segment_similarity(a, b):
    na = re.sub(r"[\s\W_]+", "", a)
    nb = re.sub(r"[\s\W_]+", "", b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ba = {na[i:i + 2] for i in range(len(na) - 1)} or {na}
    bb = {nb[i:i + 2] for i in range(len(nb) - 1)} or {nb}
    return len(ba & bb) / max(len(ba | bb), 1)


def filter_ocr_segments(segments):
    """分类 + 近重复去重 + 界面占比门控因子。

    同一烧录字幕多帧重复/OCR 变体只留一份（中央区优先、其次最早）；
    门控因子按非中央段的命题占比连续计算：字幕主导帧≈1，界面主导
    帧里残存的命题样碎片被压低。中央标题不受门控。
    """
    classified = []
    for s in segments or []:
        c = classify_ocr_segment(s["text"], s.get("region"), s.get("kind"),
                                 s.get("confidence"))
        classified.append({**s, **c})
    priority = {"proposition": 2, "uncertain": 1, "noise": 0}
    kept = []
    for seg in sorted(classified, key=lambda x: x["ts"]):
        dup = None
        for i, old in enumerate(kept):
            if _segment_similarity(seg["text"], old["text"]) >= 0.8:
                dup = i
                break
        if dup is None:
            kept.append(seg)
        else:
            old = kept[dup]
            better = (seg["center"] and not old["center"]) or (
                seg["center"] == old["center"]
                and priority[seg["label"]] > priority[old["label"]])
            if better:
                kept[dup] = {**seg, "ts": min(seg["ts"], old["ts"])}
    groups = {"center": [], "proposition": [], "uncertain": [], "noise": []}
    for seg in kept:
        if seg["center"] and seg["label"] == "proposition":
            groups["center"].append(seg)
        else:
            groups[seg["label"]].append(seg)
    def chars(segs):
        return sum(sum(_char_counts(s["text"])) for s in segs)
    prop_c = chars(groups["proposition"])
    unc_c = chars(groups["uncertain"])
    noise_c = chars(groups["noise"])
    total = prop_c + unc_c + noise_c
    effective_share = (prop_c + 0.35 * unc_c) / total if total else 1.0
    gate = 0.25 + 0.75 * effective_share if total else 1.0
    stats = {
        "segments": len(kept),
        "center": len(groups["center"]),
        "proposition": len(groups["proposition"]),
        "uncertain": len(groups["uncertain"]),
        "noise": len(groups["noise"]),
        "noise_reasons": sorted({s["reason"] for s in groups["noise"]}),
        "gate_factor": round(gate, 4),
    }
    return groups, stats


def ocr_feature(segments, genre=""):
    """OCR 路特征：中央标题全额 + 命题段门控 + uncertain 段降权。

    返回 (feat, stats, center_text, proposition_text, onset_pairs)。
    噪声段不进入任何语义/clarity/specificity 计算。
    """
    groups, stats = filter_ocr_segments(segments)
    center_text = " ".join(s["text"] for s in groups["center"])
    prop_text = " ".join(s["text"] for s in groups["proposition"])
    unc_text = " ".join(s["text"] for s in groups["uncertain"])
    center_feat = text_features(center_text, genre, source="ocr") if center_text else None
    other_feat = _merge_features([
        text_features(prop_text, genre, source="ocr") if prop_text else None,
        _scale_feature(text_features(unc_text, genre, source="ocr"), 0.35)
        if unc_text else None])
    other_feat = _scale_feature(other_feat, stats["gate_factor"],
                                 scale_clarity=True)
    feat = _merge_features([center_feat, other_feat])
    onset_pairs = sorted(
        [(s["text"], round(s["ts"], 2))
         for s in groups["center"] + groups["proposition"]],
        key=lambda x: x[1])
    return feat, stats, center_text, prop_text, onset_pairs


def challenge_clarity(*texts):
    """挑战规则明确度 0-1：格式命名 + 约束 + 后果/关卡，缺一降级。"""
    t = " ".join(texts or ())
    if not t:
        return 0.0
    score = 0.0
    if re.search(r"挑战|对决|比赛|规则", t):
        score += 0.4
    if re.search(r"憋笑|不能笑|不许笑|别笑|忍住|不能|不许|禁止", t):
        score += 0.35
    if re.search(r"输|赢|惩罚|淘汰|认输|第二关|第[一二三四五六七八九十\d]+关|敢不敢|能憋住", t):
        score += 0.25
    return min(1.0, score)


def execution_signal(execution, clarity):
    """humor 执行信号 0-1，受挑战规则明确度门控。

    execution 可含 audio_dynamics/visual_motion/laugh/cut_rate（均 0-1）。
    无规则命题时执行再强也只保留 25%（防感官单独成钩）。
    """
    if not execution:
        return 0.0
    vals = [float(execution[k]) for k in
            ("audio_dynamics", "visual_motion", "laugh", "cut_rate")
            if execution.get(k) is not None]
    if not vals:
        return 0.0
    raw = 0.65 * max(vals) + 0.35 * (sum(vals) / len(vals))
    gate = 0.25 + 0.75 * max(0.0, min(1.0, clarity))
    return round(min(1.0, raw * gate), 4)


def _bigrams(text):
    chars = re.findall(r"[一-鿿]", text or "")
    return {chars[i] + chars[i + 1] for i in range(len(chars) - 1)}


def _corroboration(desc_text, opening_text):
    """desc 主题在开场转写中被印证的程度 0-1（共享内容二元组）。"""
    a, b = _bigrams(desc_text), _bigrams(opening_text)
    if not a or not b:
        return 0.0
    shared = len(a & b)
    return min(1.0, shared / 3.0)


def _semantic(feat):
    if not feat:
        return 0.0
    base = sum(SEMANTIC_WEIGHTS[k] * feat[k] for k in SEMANTIC_WEIGHTS)
    # 维度协同：问题+利害、冲突+好奇同时成立比词面堆叠更像真钩子
    synergy = (0.08 * math.sqrt(feat["curiosity_gap"] * feat["stakes"])
               + 0.06 * math.sqrt(feat["conflict_contrast"] * feat["curiosity_gap"])
               + 0.04 * math.sqrt(feat["conflict_contrast"] * feat["stakes"]))
    return base + synergy


def _classify(feat, sensory, semantic):
    if feat is None or semantic < NO_HOOK_SEMANTIC:
        if sensory is not None and sensory >= 0.85 and semantic < 0.08:
            return "视觉异常"
        return "无明确钩子"
    hits = feat["_hits"]
    st = feat.get("_structures", {})
    if any(w in hits.get("conflict", []) for w in _CHALLENGE):
        return "挑战规则"
    if st.get("relation_boundary") or st.get("deviation") \
            or st.get("contrast_structure") or len(hits.get("contrast", [])) >= 2:
        return "冲突反差"
    if hits.get("question") and feat["curiosity_gap"] >= 0.35:
        return "疑问悬念"
    if any(w in hits.get("curiosity", []) for w in _REVEAL) or st.get("narrative_setup"):
        return "延迟揭示"
    if feat["stakes"] >= 0.3 or feat["clarity"] >= 0.5:
        return "命题金句"
    return "其他"


def _pair_text_ts(item):
    if isinstance(item, dict):
        return str(item.get("text", "")), float(
            item.get("ts", item.get("t0", item.get("start", 0.0))) or 0.0)
    return str(item[0]), float(item[1]) if len(item) > 1 else 0.0


def _trigger_onset(pairs, full_text=None, gate_fragment_question=False):
    """开场转写中触发词/结构完成出现的时刻；无触发返回 None。

    gate_fragment_question=True（ASR 路）时，整段为碎片/误识则疑问词
    不触发 onset，与 text_features 的疑问门控一致。
    """
    if not pairs:
        return None
    question_triggers = list(_QUESTION)
    if gate_fragment_question and full_text \
            and asr_fragment_info(full_text)["fragment"]:
        question_triggers = []
    triggers = (question_triggers + _CURIOSITY + _CONTRAST + _CONFLICT
                + _STAKES_ROMANCE + ["朋友而已", "只是朋友", "越界", "不回"])
    joined = ""
    for item in pairs:
        tok, t = _pair_text_ts(item)
        joined += tok
        if any(w in joined for w in triggers):
            return round(t, 2)
        st = _structure_signals(joined)
        if st["relation_identity"] or st["confession"] or st["conditional"]:
            return round(t, 2)
    return None


def score_hook(desc=None, genre="", duration_s=None, opening_text="",
               opening_pairs=None, ocr_text="", ocr_pairs=None,
               ocr_segments=None,
               sensory=None, sensory_evidence=None, execution=None,
               signals_present=None, signals_missing=None):
    """单条评分。注意：不接收 source，来源不参与加分（来源内校准）。

    OCR 输入三选一：ocr_segments=[{text,ts,region,kind,confidence}]
    （region=center/title 为中央标题区）、ocr_pairs=[(text,ts[,region])]
    或 dict 列表、ocr_text 纯文本（按空白切段分类）。
    """
    present = list(signals_present or [])
    missing = list(signals_missing or [])
    desc_main, desc_tags = split_desc(desc)
    desc_feat = text_features(desc_main, genre, source="desc") if desc_main else None
    tag_feat = text_features(desc_tags, genre, weight=0.65, source="desc") if desc_tags else None
    asr_feat = text_features(opening_text, genre, source="asr") if opening_text else None
    segments = normalize_ocr_segments(ocr_text, ocr_pairs, ocr_segments)
    ocr_feat, ocr_stats, center_text, prop_text, ocr_onset_pairs = \
        ocr_feature(segments, genre)
    # 只有命题/中央标题文本参与印证、挑战规则与笑声判定，噪声不参与。
    ocr_prop_text = " ".join(x for x in (center_text, prop_text) if x)
    desc_all_feat = _merge_features([desc_feat, tag_feat])
    # desc 来源权重：鸡汤越重、具体锚点越少，desc 对主分的支配越弱；
    # 现场 ASR/OCR 不受此权重影响。加权融合而非 max，避免 desc 负贡献。
    desc_gen = desc_feat.get("_genericity", 0.0) if desc_feat else 0.0
    desc_weight = 1.0 - 0.45 * desc_gen
    if hashtag_ratio(desc) > 0.7:
        desc_weight *= 0.8
    desc_weighted = _scale_feature(desc_all_feat, desc_weight)
    opening_feat = _merge_features([asr_feat, ocr_feat])
    corroboration = _corroboration(desc_main, (opening_text or "") + ocr_prop_text)
    clarity_challenge = challenge_clarity(desc_main, desc_tags, opening_text,
                                          ocr_prop_text)
    # 笑声可由 ASR/OCR 命题文本补入执行信号（不编造：仅显式哈哈/笑声标记）。
    exec_in = dict(execution or {})
    if re.search(r"哈哈|笑声|笑出声", (opening_text or "") + ocr_prop_text):
        exec_in.setdefault("laugh", 0.8)
    exec_sig = execution_signal(exec_in, clarity_challenge)
    # 执行加成只在 humor 或规则明确时进入语义，且封顶，避免感官单独成钩。
    exec_semantic = 0.14 * exec_sig if (genre == "humor" or clarity_challenge >= 0.6) else 0.0

    def compute(feat, onset_hint, corr=0.0):
        semantic = _semantic(feat) + exec_semantic
        # 跨模态印证：desc 命题在开场被说出来，清晰度与可信度上升
        if corr > 0 and semantic > 0:
            semantic = semantic * (1.0 + 0.12 * corr)
        clarity = feat["clarity"] if feat else 0.0
        clarity_factor = 0.35 + 0.65 * clarity
        sensory_val = sensory if sensory is not None else 0.0
        bonus = SENSORY_MAX_BONUS * sensory_val * min(1.0, semantic * 2.0)
        base = 1.0 - math.exp(-2.65 * semantic * clarity_factor)
        raw = 100.0 * ((1.0 - SENSORY_MAX_BONUS) * base + bonus)
        hook_type = _classify(feat, sensory, semantic)
        onset = onset_hint if hook_type != "无明确钩子" else None
        if hook_type != "无明确钩子" and onset is None:
            # 类型与 onset 一致性：已判定有钩子但无触发时刻时，
            # 命题在首帧（desc/OCR/画面）成立，记 0.0 而非 null。
            onset = 0.0
        delay = 1.0 if onset is None else max(0.0, (onset - 0.5) / 2.5) * 0.7
        return raw, semantic, hook_type, onset, delay

    main_feat = _merge_features([desc_weighted, opening_feat])
    if desc_weighted and _semantic(desc_weighted) >= NO_HOOK_SEMANTIC:
        main_onset_hint = 0.0
    else:
        main_onset_hint = _trigger_onset(
            opening_pairs, opening_text, gate_fragment_question=True) \
            or _trigger_onset(ocr_onset_pairs)
        if main_onset_hint is None and opening_feat \
                and _semantic(opening_feat) >= NO_HOOK_SEMANTIC:
            main_onset_hint = 0.5 if not opening_pairs and not ocr_onset_pairs else 0.0
    raw, semantic, hook_type, onset, delay = compute(
        main_feat, main_onset_hint, corr=corroboration)

    confusion = 0.0
    if main_feat is None or main_feat["_meaningful"] < 4:
        confusion = 0.8
    elif hashtag_ratio(desc) > 0.7 and not opening_text:
        confusion = 0.6
    elif opening_text:
        filler = sum(opening_text.count(w) for w in _FILLER)
        if filler >= 3 and main_feat["_meaningful"] < 12:
            confusion = 0.4
    score = max(0.0, min(100.0,
                         raw - DELAY_MAX_PENALTY * delay
                         - CONFUSION_MAX_PENALTY * confusion))

    abl_onset_hint = _trigger_onset(
        opening_pairs, opening_text, gate_fragment_question=True) \
        or _trigger_onset(ocr_onset_pairs)
    if abl_onset_hint is None and opening_feat \
            and _semantic(opening_feat) >= NO_HOOK_SEMANTIC:
        abl_onset_hint = 0.5 if not opening_pairs and not ocr_onset_pairs else 0.0
    abl_raw, _, abl_type, abl_onset, abl_delay = compute(opening_feat, abl_onset_hint)
    abl_confusion = 0.8 if (opening_feat is None or opening_feat["_meaningful"] < 4) else (
        0.4 if opening_text and sum(opening_text.count(w) for w in _FILLER) >= 3
        and opening_feat["_meaningful"] < 12 else 0.0)
    abl_score = max(0.0, min(100.0,
                             abl_raw - DELAY_MAX_PENALTY * abl_delay
                             - CONFUSION_MAX_PENALTY * abl_confusion))

    evidence = []
    if desc_main:
        evidence.append(f"desc主句: {desc_main[:60]}")
    if desc_tags:
        evidence.append(f"desc话题(降权): {desc_tags[:60]}")
    if opening_text:
        frag_note = "（碎片/误识，疑问门控）" if asr_feat \
            and asr_feat.get("_question_gated") else ""
        evidence.append(f"开场转写(≤3s): {opening_text[:60]}{frag_note}")
    if center_text:
        evidence.append(f"中央标题OCR(≤3s): {center_text[:60]}")
    if prop_text:
        evidence.append(f"开场OCR命题段(≤3s): {prop_text[:60]}")
    if ocr_stats["segments"]:
        evidence.append(
            f"OCR分类: 中央{ocr_stats['center']} 命题{ocr_stats['proposition']} "
            f"不确定{ocr_stats['uncertain']} 界面噪声{ocr_stats['noise']}"
            f"({','.join(ocr_stats['noise_reasons'])}) "
            f"门控={ocr_stats['gate_factor']:.2f}")
    if desc_feat:
        evidence.append(f"desc鸡汤度={desc_gen:.2f} 具体锚点={desc_feat.get('_concrete_n', 0)} "
                        f"desc权重={desc_weight:.2f}")
    if clarity_challenge or exec_sig:
        evidence.append(f"挑战规则明确度={clarity_challenge:.2f} 执行信号={exec_sig:.2f}")
    if main_feat:
        named = {k: v for k, v in main_feat["_hits"].items() if v}
        if named:
            evidence.append(f"触发词: {json.dumps(named, ensure_ascii=False)}")
        if main_feat.get("_structures"):
            evidence.append("结构: " + json.dumps(main_feat["_structures"],
                                                  ensure_ascii=False))
    if corroboration > 0:
        evidence.append(f"desc-开场印证: {corroboration:.2f}")
    if sensory_evidence:
        evidence.append(sensory_evidence)
    if not evidence:
        evidence.append("前3秒无可用文本/信号证据")

    n_present = len(present)
    confidence = "high" if n_present >= 4 else "medium" if n_present >= 2 else "low"
    return {
        "hook_score": round(score, 2),
        "hook_score_no_desc": round(abl_score, 2),
        "hook_present": bool(score >= HOOK_PRESENT_THRESHOLD and onset is not None),
        "hook_present_threshold": HOOK_PRESENT_THRESHOLD,
        "onset_s": onset,
        "hook_type": hook_type,
        "challenge_clarity": round(clarity_challenge, 4),
        "execution_signal": round(exec_sig, 4),
        "desc_genericity": round(desc_gen, 4),
        "ocr_classification": ocr_stats,
        "asr_fragment": bool(asr_feat and asr_feat.get("_asr_fragment")),
        "asr_question_gated": bool(asr_feat and asr_feat.get("_question_gated")),
        "subscores": {
            "clarity": round(main_feat["clarity"], 4) if main_feat else 0.0,
            "curiosity_gap": round(main_feat["curiosity_gap"], 4) if main_feat else 0.0,
            "conflict_contrast": round(main_feat["conflict_contrast"], 4) if main_feat else 0.0,
            "stakes": round(main_feat["stakes"], 4) if main_feat else 0.0,
            "specificity": round(main_feat["specificity"], 4) if main_feat else 0.0,
            "sensory_salience": round(sensory, 4) if sensory is not None else 0.0,
        },
        "penalties": {"delay": round(delay, 4), "confusion": round(confusion, 4)},
        "evidence": evidence,
        "confidence": confidence,
        "signals_present": present,
        "signals_missing": missing,
    }


# ---- 前 3 秒音画信号（本地 ffmpeg，只解码开头） ----

def audio_features(path):
    """前 3 秒音频执行特征：电平、动态、突变（相邻窗 RMS 跳变）。"""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-t", str(OPENING_S), "-i", str(path),
             "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
            capture_output=True, timeout=60)
        data = proc.stdout
        if len(data) < 3200:
            return None, None
        samples = struct.unpack(f"<{len(data)//2}h", data[:len(data)//2*2])
        bucket = 4000
        rms = []
        for i in range(0, len(samples), bucket):
            chunk = samples[i:i+bucket]
            if chunk:
                rms.append(math.sqrt(sum(s*s for s in chunk) / len(chunk)) / 32768.0)
        if not rms:
            return None, None
        level = max(rms)
        dynamics = (max(rms) - min(rms)) / (max(rms) + 1e-9)
        jumps = [abs(rms[i] - rms[i-1]) / (max(rms) + 1e-9)
                 for i in range(1, len(rms))]
        onset_jump = max(jumps) if jumps else 0.0
        salience = min(1.0, 0.6 * level / (level + 0.15) + 0.4 * dynamics)
        feat = {"salience": round(salience, 4),
                "audio_dynamics": round(min(1.0, 0.6 * dynamics + 0.4 * onset_jump), 4),
                "level": round(level, 4)}
        return feat, f"音频前3s: 峰值RMS={level:.3f} 动态={dynamics:.2f} 突变={onset_jump:.2f}"
    except Exception:
        return None, None


def audio_salience(path):
    feat, ev = audio_features(path)
    return (feat["salience"], ev) if feat else (None, None)


def visual_features(path):
    """前 3 秒画面执行特征：运动强度、切镜代理（帧差峰值数）。"""
    try:
        w, h, fps = 64, 36, 4
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-t", str(OPENING_S), "-i", str(path),
             "-an", "-vf", f"fps={fps},scale={w}:{h},format=gray",
             "-f", "rawvideo", "-"],
            capture_output=True, timeout=60)
        frame = w * h
        data = proc.stdout
        n = len(data) // frame
        if n < 2:
            return None, None
        diffs = []
        for i in range(1, n):
            a = data[(i-1)*frame:i*frame]
            b = data[i*frame:(i+1)*frame]
            diffs.append(sum(abs(x-y) for x, y in zip(a, b)) / frame / 255.0)
        motion = max(diffs)
        salience = motion / (motion + 0.08)
        cuts = sum(1 for d in diffs if d >= 0.18)
        feat = {"salience": round(salience, 4),
                "visual_motion": round(salience, 4),
                "cut_rate": round(min(1.0, cuts / 3.0), 4)}
        return feat, f"画面前3s: 最大帧差={motion:.3f} 帧数={n} 切镜代理={cuts}"
    except Exception:
        return None, None


def visual_salience(path):
    feat, ev = visual_features(path)
    return (feat["salience"], ev) if feat else (None, None)


def load_opening_asr(root, asr_paths, sample_id=None):
    """只取前 3 秒 token。支持两种本地格式：
    - opening-asr.jsonl：逐行 {sample_id, tokens:[{token,ts}]}（已过滤 ≤3s，
      仍在本地再截断一次）
    - asr-* JSON：{segments:[{tokens,timestamps}]}，按 timestamps 截断。
    不回退读 signal-cache。"""
    for rel in asr_paths or []:
        if "signal-cache" in rel:
            continue
        p = Path(root) / rel
        if not p.exists():
            continue
        try:
            if p.suffix == ".jsonl":
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if sample_id is not None and str(row.get("sample_id")) != str(sample_id):
                        continue
                    pairs = [(str(t["token"]), float(t["ts"]))
                             for t in row.get("tokens") or []
                             if float(t["ts"]) <= OPENING_S]
                    return "".join(t for t, _ in pairs).strip(), pairs
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        segments = data.get("segments") or data.get("asr_segments") or []
        return truncate_segments(segments)
    return "", []


def _ocr_segment_dict(item):
    """把一条 OCR 记录统一成段 dict；无 text 返回 None。"""
    if isinstance(item, dict):
        if not item.get("text"):
            return None
        ts = item.get("ts", item.get("t0", item.get("start", 0.0)))
        return {"text": str(item["text"]), "ts": float(ts or 0.0),
                "region": item.get("region"), "kind": item.get("kind"),
                "confidence": item.get("confidence")}
    if isinstance(item, (list, tuple)) and item:
        return {"text": str(item[0]),
                "ts": float(item[1]) if len(item) > 1 else 0.0,
                "region": item[2] if len(item) > 2 else None,
                "kind": item[3] if len(item) > 3 else None,
                "confidence": None}
    return None


def load_opening_ocr_segments(root, row):
    """前 3 秒 OCR 段列表（带 ts/region/kind/confidence），未分类。

    支持 manifest 内嵌与本地文件：
    - row["ocr_segments"] / row["ocr_pairs"]：dict 或 [text,ts[,region]] 列表
    - row["ocr_text"]：无结构文本，按空白切段（仅在无结构化段时用，
      避免与聚合文本重复计分）
    - row["ocr_paths"]: .txt（逐行成段，无时间戳信息记 t=0）、
      .json/.jsonl。jsonl 行可为 {sample_id,text,pairs:[{text,ts,region}]}
      ——此时按 pairs 逐段解析，整段聚合 text 不记 t=0（v4 修）；
      也可为单段 {sample_id?,text,t0/start/ts,region} 或 {cues:[...]}。
    只取 ts<=3.0。OCR 引擎本身不在此运行；无数据返回 []。
    """
    segments = []
    for item in row.get("ocr_segments") or row.get("ocr_pairs") or []:
        seg = _ocr_segment_dict(item)
        if seg:
            segments.append(seg)
    for rel in row.get("ocr_paths") or []:
        p = Path(root) / rel
        if not p.exists():
            continue
        try:
            if p.suffix == ".txt":
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        segments.append({"text": line.strip(), "ts": 0.0,
                                         "region": None, "kind": None,
                                         "confidence": None})
            elif p.suffix == ".jsonl":
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if item.get("sample_id") is not None and \
                            str(item["sample_id"]) != str(row.get("sample_id")):
                        continue
                    nested = item.get("pairs") or item.get("segments") \
                        or item.get("cues")
                    if nested:
                        # 聚合行：只用逐段 pairs（含各自 ts/region），
                        # 不把整段 text 记为 t=0。
                        for sub in nested:
                            seg = _ocr_segment_dict(sub)
                            if seg:
                                segments.append(seg)
                    else:
                        seg = _ocr_segment_dict(item)
                        if seg:
                            segments.append(seg)
            elif p.suffix == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                cues = data.get("cues") or data.get("text_cues") \
                    or data.get("pairs") or data.get("segments") or [data]
                for item in cues:
                    seg = _ocr_segment_dict(item)
                    if seg:
                        segments.append(seg)
        except Exception:
            continue
    if not segments and row.get("ocr_text"):
        segments = normalize_ocr_segments(ocr_text=row["ocr_text"])
    return [s for s in segments if s["text"].strip() and s["ts"] <= OPENING_S]


def load_opening_ocr(root, row):
    """前 3 秒 OCR 命题文本与 (text,ts) 对（中央标题+命题段）。

    界面噪声段不出现在返回值里；需要全段与分类统计用
    load_opening_ocr_segments + filter_ocr_segments。
    """
    segments = load_opening_ocr_segments(root, row)
    groups, _stats = filter_ocr_segments(segments)
    pairs = sorted(
        [(s["text"], round(s["ts"], 2))
         for s in groups["center"] + groups["proposition"]],
        key=lambda x: x[1])
    return " ".join(t for t, _ in pairs).strip(), pairs


def _source_group(row):
    """来源分组键（仅供来源内校准分组，不参与评分加分）。

    优先 row["source"]；缺失时取 source_path 文件名前缀 token
    （如 douyin_123.mp4 -> douyin），再缺失记 unknown。
    """
    if row.get("source"):
        return str(row["source"])
    name = Path(str(row.get("source_path", ""))).name
    m = re.match(r"([A-Za-z]+)[_-]", name)
    return m.group(1).lower() if m else "unknown"


def _add_within_source_percentile(out):
    """来源内校准：同来源批次内的平均秩百分位 (rank-0.5)/n。

    无标签、不用来源名定参数：各来源模态可得性不同（有无 desc/OCR），
    绝对分跨来源不可直接比；百分位只供同来源候选排序/阈值参考，
    不替代 hook_score 做跨来源比较。单条批次记 0.5（无信息）。
    """
    groups = {}
    for i, r in enumerate(out):
        groups.setdefault(r["source_group"], []).append(i)
    for idxs in groups.values():
        n = len(idxs)
        order = sorted(idxs, key=lambda i: out[i]["hook_score"])
        ranks = {}
        i = 0
        while i < n:
            j = i
            while j + 1 < n and out[order[j + 1]]["hook_score"] == \
                    out[order[i]]["hook_score"]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        for idx in idxs:
            out[idx]["within_source_percentile"] = \
                round((ranks[idx] - 0.5) / n, 4) if n > 1 else 0.5
    return out


def predict_manifest(root, manifest_path, out_path):
    root = Path(root)
    rows = [json.loads(l) for l in Path(manifest_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for row in rows:
        present, missing = [], []
        desc = row.get("desc")
        main, tags = split_desc(desc)
        if main:
            present.append("desc")
        elif tags:
            present.append("desc_hashtag_only")
        else:
            missing.append("desc")
        opening_text, pairs = load_opening_asr(
            root, row.get("asr_paths"), sample_id=row.get("sample_id"))
        (present if opening_text else missing).append("opening_asr")
        ocr_segments = load_opening_ocr_segments(root, row)
        (present if ocr_segments else missing).append("opening_ocr")
        src = root / row["source_path"]
        a_feat, a_ev = audio_features(src) if src.exists() else (None, None)
        v_feat, v_ev = visual_features(src) if src.exists() else (None, None)
        (present if a_feat is not None else missing).append("audio")
        (present if v_feat is not None else missing).append("visual")
        sensory_vals = [f["salience"] for f in (a_feat, v_feat) if f]
        sensory = max(sensory_vals) if sensory_vals else None
        sensory_ev = "; ".join(e for e in (a_ev, v_ev) if e) or None
        execution = {}
        if a_feat:
            execution["audio_dynamics"] = a_feat["audio_dynamics"]
        if v_feat:
            execution["visual_motion"] = v_feat["visual_motion"]
            execution["cut_rate"] = v_feat["cut_rate"]
        # source 只作分组键记录，不传给 score_hook（禁来源硬编码加分）。
        result = score_hook(
            desc=desc, genre=row.get("genre", ""), duration_s=row.get("duration_s"),
            opening_text=opening_text, opening_pairs=pairs,
            ocr_segments=ocr_segments,
            sensory=sensory, sensory_evidence=sensory_ev, execution=execution,
            signals_present=present, signals_missing=missing)
        out.append({"sample_id": row["sample_id"],
                    "source_group": _source_group(row), **result})
    _add_within_source_percentile(out)
    Path(out_path).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
        encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    preds = predict_manifest(args.root, args.manifest, args.out)
    print(f"predictions: {len(preds)} -> {args.out}")
