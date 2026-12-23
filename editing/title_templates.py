"""标题模板引擎接口（confirmation-prep-titles.md 落地，2026-12-22）。

浪漫10版式+幽默10版式数据化；每条成片固定三版（主推+2备选，
跨钩子型/数据目标）；字数硬上限、合规词表、样式轮换禁连用同式。
原话须来自转写校对文本，本模块只填空不编造：缺槽位版式自动跳过。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

try:  # engine 内相对导入 / 测试直跑双兼容
    from quality.compliance import check_text
except ImportError:  # pragma: no cover
    from ..quality.compliance import check_text

# 版式: id, genre, name, patterns(任一填满可用), hook, pulls, priority(小=优先), demoted
TEMPLATES = [
    # 浪漫
    ("R-A", "romance", "命题常驻·顶配式", ["{事件}，应该是{场景}的顶配了吧"], "命题常驻", "共鸣评论", 3, False),
    ("R-B", "romance", "命题常驻·安全感式", ["对的{人}，会给你所有的{情绪词}"], "命题常驻", "收藏转发", 6, False),
    ("R-C", "romance", "引号原话·夸人式", ["「{原话}」{人物}一句话把{她}夸{反应}了"], "引号原话", "评论转发", 2, False),
    ("R-D", "romance", "引号原话·摊牌式", ["「{原话}」{人物}摊牌了", "「{原话}」"], "引号原话", "评论站队", 1, False),
    ("R-E", "romance", "故事线·双段式", ["{人物}和{人物2}的故事，前{秒}甜，后{秒2}{情绪词}"], "命题常驻", "完播追更", 3, False),
    ("R-F", "romance", "长情细节式", ["{时间}了，{他}还在{细节}"], "命题常驻", "共鸣收藏", 4, False),
    ("R-G", "romance", "氛围命题式", ["把{情绪词}藏进{场景}里，和{她}一起{动作}"], "延迟揭示", "转发收藏", 5, False),
    ("R-H", "romance", "栏目命题式", ["听闻{主题}十有九{情绪词}", "关于{主题}，我终于想明白了{数}件事"], "命题常驻", "倾诉评论", 5, False),
    ("R-I", "romance", "谁懂瞬间式", ["谁懂啊，{场景}里{她}{动作}这个瞬间"], "疑问悬念", "评论共鸣", 9, True),
    ("R-J", "romance", "收束文案式", ["请你在{时间}到来的时候", "{动作}之后，{他}把{她}藏起来了"], "延迟揭示", "收藏重播", 8, False),
    # 幽默
    ("H-A", "humor", "疑问包袱式", ["{反常细节}吗？", "{反常细节}？"], "疑问悬念", "评论", 1, False),
    ("H-B", "humor", "引号爆梗式", ["「{原话}！」", "「{原话}」"], "引号原话", "评论接梗", 2, False),
    ("H-C", "humor", "说反做正式", ["说{否认}，结果{真相}", "嘴上说{否认}，手却{真相}"], "疑问悬念", "评论转发", 3, False),
    ("H-D", "humor", "离谱惊叹式", ["太离谱了，{反常细节}"], "疑问悬念", "评论完播", 4, False),
    ("H-E", "humor", "悬念凑头式", ["{数}个人凑头看{物}，看出{悬念}"], "悬念画面", "驻足完播", 5, False),
    ("H-F", "humor", "功力名场面式", ["{人物}的{技能}功力，{动词}到{反应}"], "疑问悬念", "转发评论", 5, False),
    ("H-G", "humor", "系列编号式", ["{系列名}{编号}，{状态词}", "第{数}关你能{挑战}，我算你厉害"], "命题常驻", "转发追更", 4, False),
    ("H-H", "humor", "一开口式", ["{人物}一开口，全场{反应}", "这{物}，{人物}看完直接{反应}"], "悬念画面", "驻足评论", 6, False),
    ("H-I", "humor", "暗号接头式", ["{暗号}对上了，懂的都懂"], "疑问悬念", "圈层评论", 9, True),
    ("H-J", "humor", "网友站队式", ["{人物}：{原话}。网友：{吐槽}", "换作你们，怎么选？"], "疑问悬念", "评论站队", 8, True),
]

# 样式轮换池：硬规矩（用户2026-12-22）标题严禁颜色背景——无色块/贴纸底/渐变底，
# 一律无色底透明叠字，只留文字本身描边+阴影，关键词可换字色。轮换只变字形/描边/字色。
STYLE_POOL = {
    "romance": ["无色底·衬线白字黑描边", "无色底·白字黑描边+关键词黄字",
                "无色底·细描边白字+阴影", "无色底·黄字命题黑描边",
                "无色底·粗黑描边白字"],
    "humor": ["无色底·白字黑描边+关键词黄字", "无色底·粗黑描边白字",
              "无色底·黄字命题黑描边", "无色底·衬线白字黑描边",
              "无色底·细描边白字+阴影"],
}
# 封面字数硬上限（§4.1）
LENGTH_LIMITS = {"romance": (8, 16), "humor": (5, 13)}
_SLOT = re.compile(r"\{([^}]+)\}")


@dataclass
class TitleVariant:
    template_id: str
    template_name: str
    hook: str
    pulls: str
    style: str
    cover: str          # 封面烧录标题（R-G/R-J 为 desc 型，cover 可空标记）
    desc: str = ""
    tags: list = field(default_factory=list)
    role: str = "备选"   # 主推/备选
    warnings: list = field(default_factory=list)


def _fill(pattern, slots):
    names = _SLOT.findall(pattern)
    if any(not str(slots.get(n, "")).strip() for n in names):
        return None
    return _SLOT.sub(lambda m: str(slots[m.group(1)]).strip(), pattern)


def _cover_len(text):
    return len(re.sub(r"[「」！？，。：、\s]", "", text))


def validate_title(genre, cover):
    """字数+合规校验，返回 (ok, problems)。FAIL/REPLACE 未替换均拦截。"""
    problems = []
    lo, hi = LENGTH_LIMITS[genre]
    n = _cover_len(cover)
    if n > hi:
        problems.append(f"封面{n}字超{genre}上限{hi}，先砍字不缩字号")
    elif n < lo:
        problems.append(f"封面{n}字低于{genre}下限{lo}")
    for hit in check_text(cover, field="title"):
        level = str(hit.get("level", "")).upper()
        if level in ("FAIL", "REPLACE"):
            problems.append(f"合规{level}: {hit.get('word')}")
    return (not problems), problems


def _desc_for(genre, hook, slots):
    if genre == "romance":
        if hook == "引号原话":
            return slots.get("desc", "你们说这算表白吗？")
        if hook == "延迟揭示":
            return slots.get("desc", "")
        return slots.get("desc", "你家也有这样的吗？")
    return slots.get("desc", "你们觉得呢？")


def render_title_variants(genre, slots, prev_style="", count=3):
    """按品类+槽位生成三版标题。缺槽/超字数/合规命中版式跳过；
    跨钩子型优先、降权版式（R-I/H-I/H-J）只作备选不作主推；
    样式轮换且与上一条不同式。凑不齐 count 版抛 ValueError，不凑数。"""
    if genre not in LENGTH_LIMITS:
        raise ValueError(f"未知品类 {genre}")
    cands = []
    for tid, g, name, patterns, hook, pulls, prio, demoted in TEMPLATES:
        if g != genre:
            continue
        for pat in patterns:
            text = _fill(pat, slots)
            if not text:
                continue
            ok, problems = validate_title(genre, text)
            if ok:
                cands.append((prio, tid, name, hook, pulls, demoted, text))
                break
    cands.sort()
    picked, used_hooks = [], set()
    for c in cands:  # 第一轮跨钩子型
        if len(picked) >= count:
            break
        if c[3] in used_hooks and len(picked) < count - 0:
            continue
        if not picked and c[5]:
            continue  # 降权不作主推
        picked.append(c); used_hooks.add(c[3])
    for c in cands:  # 第二轮补齐（允许同钩子）
        if len(picked) >= count:
            break
        if c not in picked:
            picked.append(c)
    if len(picked) < count:
        raise ValueError(f"{genre} 可用版式仅{len(picked)}< {count}，补槽位/原话后重试，不凑数")
    styles = [s for s in STYLE_POOL[genre] if s != prev_style]
    tags = list(slots.get("tags", []))[:4]
    out = []
    for i, (prio, tid, name, hook, pulls, demoted, text) in enumerate(picked):
        zero_cover = tid in ("R-G", "R-J")  # desc型/收束型不烧开场标题
        out.append(TitleVariant(
            template_id=tid, template_name=name, hook=hook, pulls=pulls,
            style=styles[i % len(styles)],
            cover="" if zero_cover else text,
            desc=text if zero_cover else _desc_for(genre, hook, slots),
            tags=tags, role="主推" if i == 0 else "备选"))
    return out


def format_variants_md(genre, variants, prev_style=""):
    """确认包 §6 交付格式。"""
    label = "浪漫" if genre == "romance" else "幽默"
    lines = [f"### 标题三版（品类：{label}）"]
    for v, letter in zip(variants, "ABC"):
        cover = v.cover or "（零标题，命题在desc）"
        tags = " ".join("#" + t.lstrip("#") for t in v.tags)
        lines.append(f"- {letter} {v.role}（版式 {v.template_id} {v.template_name} / 样式 {v.style}）："
                     f"封面「{cover}」｜desc「{v.desc}」｜标签 {tags}｜拉{v.pulls}")
    lines.append(f"- 与上一条版式差异：上条用 {prev_style or '无'}，本条主推用 {variants[0].style}，不连用同式 ✔")
    return "\n".join(lines)


def apply_to_spec(spec, genre, slots, prev_style=""):
    """填 EditSpec.title_variants/title_variant_styles，主推版同步 spec.title。"""
    variants = render_title_variants(genre, slots, prev_style=prev_style)
    spec.title_variants = [v.cover or v.desc for v in variants]
    spec.title_variant_styles = [v.style for v in variants]
    if variants[0].cover:
        spec.title = variants[0].cover
    return variants
