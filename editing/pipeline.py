"""Self-built editing pipeline (decision 11/12/20).

Templates:
- romantic: 15-30s, music/original audio + restrained caption text
- humor:    15-60s, original audio + sentence subtitles (caption lines)

Output: ALWAYS true 9:16 1080x1920 subject-full-frame (user 2026-12-21
rejection feedback overrides decision 12's 4:5 downgrade). Landscape
sources get a subject-focused 9:16 crop (focus_x, tracking-ready) -
never blur-fill, never letterbox, never 4:5. Title is a designed
element (hook copy, accent bar, box+border, slide-in), subtitles are
styled ASS with keyword emphasis, BGM is mixed under the original
audio with ducking volume, highlight moments get an emphasis stamp.
First frame is the cover
frame (title burned sharp, no black fade-in). Colour is restrained
(clear/detailed, MV texture; the v6 cut is the minimum line - avoid
over-pink / over-dark grades the user rejected).
"""
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
# 模板参数来自 2026-12-21 对标拆解（8 条爆火原片实测，见
# hidden_files/teardown-2026-12-21.md），不是拍脑袋默认值：
# 爆款 6-20s 单镜头、钩子三型、BGM 三分法、字幕画面高 5-6%、
# 黄字黑描边命题标题、高光落 40-80% 且必须有修饰元素。
TEMPLATES = {
    "romantic": {
        "min_s": 15, "max_s": 30, "label": "浪漫故事",
        "hook_types": ["命题标题常驻", "满幅视觉钩子", "延迟揭示"],
        "title_style": "proposition",  # 黄字黑描边命题句，顶部15-20%常驻
        "title_top_ratio": 0.16, "title_font_px": 72,
        "bgm_mode": "抒情钢琴/氛围剪辑版主导，原声压至-18dB以下或无人声",
        "bgm_volume": 0.55, "subtitle_font_px": 72,
        "highlight_ratio": (0.60, 0.80),
        "desc_mode": "长文叙事补故事，话题2-4个含一个热点话题",
    },
    "humor": {
        "min_s": 15, "max_s": 60, "label": "幽默反差口播",  # 同源对比+拆解:爆款6-20s,下限30->15
        "hook_types": ["悬念画面+疑问句", "引号原话点题"],
        "title_style": "sticker",  # 漫画贴纸风强调字点题
        "title_top_ratio": 0.10, "title_font_px": 76,
        "bgm_mode": "梗曲语义对位低音量垫底，原声为主，包袱点停顿/音效",
        "bgm_volume": 0.16, "subtitle_font_px": 96,  # 画面高5%
        "highlight_ratio": (0.40, 0.80),
        "desc_mode": "疑问句拉评论或金句拉转发，二选一",
    },
}
# 通用硬参数（拆解跨片规律）
HARD_PARAMS = {
    "aspect": "9:16", "blur_fill": False,
    "title_outline_min_ratio": 0.08,  # 描边不低于字号8%
    "proposition_yellow": "0xFFD400",
    "bgm_beat_tolerance_s": 0.3,     # 卡点误差±0.3s
    "hook_deadline_s": 3.0,          # 前3秒给出看下去的理由
    "highlight_decoration_required": True,
}
OUT_W, OUT_H = 1080, 1920


@dataclass
class EditSpec:
    source: str
    template: str = "romantic"
    start_s: float = 0.0
    duration_s: float = 20.0
    title: str = ""
    caption: str = ""
    output: str = ""
    # 逐句字幕（决策 20 口播模板）：[{start,end,text}]，时间为成片相对秒
    subtitles: list = field(default_factory=list)
    crf: int = 22  # 19时42s成片31MB过大,22保质感且体积可预览
    allow_lowres_source: bool = False  # 低清横屏源显式放行(默认拦,见source_framing_ok)
    focus_x: float = 0.5  # 横屏9:16主体裁切的水平焦点（源宽比例）
    # 人脸跟踪构图（2026-12-24 用户授权第2块）：横屏源默认启用，
    # YuNet 检测主主体轨迹驱动 crop x 逐帧跟随，双人持续共存上下
    # 分屏；检出率<0.5/竖屏源/模型缺失/跟踪异常一律回退静态
    # focus_x 并在 meta.face_track 记录实际模式与原因，不静默。
    # face_track_manual=True（CLI --focus-x 显式给出）时人工焦点
    # 优先，不跑跟踪。face_track_result 由 resolve_face_track 在
    # render 前填充，build_filter 只消费（保持纯函数可测）。
    face_track_enabled: bool = True
    face_track_manual: bool = False
    face_track_min_detect_rate: float = 0.5
    face_track_result: dict = field(default_factory=dict, repr=False)
    kicker: str = ""      # 标题上方小字（系列/钩子层级）
    bgm_path: str = ""    # 背景音乐文件（确认包预览必须能听到）
    bgm_title: str = ""   # 曲目名（发布时优先抖音曲库同曲）
    bgm_volume: float = 0.16
    bgm_start_s: float = 0.0
    # 源背景音清除（2026-12-23 用户硬规矩）：叠 BGM 前默认自动清源
    # （GTCRN+谱门控，只留人声），否则源舞台音乐与 BGM 两层杂乱。
    # audio_clean_enabled=False 显式关闭；无 BGM 时不清理（原声即内容）。
    # 清理后人声居中升混立体声，BGM 保持自身立体声，最终统一
    # 48kHz 立体声输出（v3 单声道 96kHz 教训，不许再犯）。
    audio_clean_enabled: bool = True
    audio_clean_model: str = ""       # 空=editing/models/gtcrn_simple.onnx
    audio_clean_cache_dir: str = ""   # 空=engine/data/audio_clean_cache
    audio_clean_alpha: float = 2.0    # 谱门控强度（798 实测口径）
    audio_clean_floor: float = 0.05   # 谱门控增益下限
    audio_clean_gate_floor: float = 0.22  # 句间扩展门下限
    # 干湿混合（2026-12-24 第5块）：None=走 config（默认 1.0 纯清理，
    # 硬规矩「清干净只留人声」）；显式 <1.0 才开全程混合，meta 留痕。
    # 笑声保护默认开：笑声段局部降清理占比保能量（保人声反应，
    # 非背景音，不违反硬规矩）；--no-laugh-protect 可关。
    audio_mix_ratio: object = None
    audio_laugh_protect: bool = True
    # 逐片自适应调色（2026-12-24 第3块）：render 前 resolve_color_grade
    # 测实际裁切窗→专属参数→离线模拟复测，加强一轮仍超标 verdict=
    # fail 进 QC 拦截。开关关闭回旧固定配方逐字一致；color_grade_manual
    # 为人工滤镜串（优先于自适应）。正常片参数与旧配方逐字一致。
    color_grade_enabled: bool = True
    color_grade_manual: str = ""
    color_grade_result: dict = field(default_factory=dict, repr=False)
    # 金标质检（2026-12-24 第4块）：gate 标题像素/字幕起音检查开关，
    # meta.quality_golden 记录；voice_onsets 为转写分句起音（成片
    # 相对秒），字幕起音对齐的真值（不只喂笑声 onset）。
    quality_golden_enabled: bool = True
    voice_onsets: list = field(default_factory=list)
    bgm_beat_s: float = -1.0   # 卡点秒（成片时间轴），-1=未标
    highlight_at_s: float = -1.0  # 高光点秒（成片时间轴）
    highlight_text: str = ""      # 高光强调字（如「就是这句！」）
    crop_bottom_ratio: float = 0.0  # 裁掉源底部烧录字幕带(0-0.2),防双层字幕
    hook_type: str = ""           # 钩子型（拆解三型之一，前3秒成立）
    title_style: str = ""         # proposition/sticker/visual，空=模板默认
    # 用户2026-12-21主包反馈三项质检证据（渲染后抽帧/抽查判定，不许默认过）：
    source_identifier_checked: bool = False  # 抽帧确认无源标识字残留（如顶部「志龙798 × 闪闪」）
    subtitle_sync_checked: bool = False      # 逐句字幕与嘴型/原声时间轴抽查对齐
    bgm_mood_match: str = ""                 # BGM情绪匹配判定（如「浪漫抒情垫底，卡点对齐高光句」）
    decorative_border_checked: bool = False  # 抽帧确认无装饰边框（如备选黄边，用户2026-12-21不要）
    bgm_single_track_checked: bool = False   # 单轨干净配乐、原声与配乐层次分明（试听判定）
    internal_iterations: int = 0             # 交付前内部迭代轮次（用户规矩：先迭代3次、第三版才送验收）
    ai_watermark_checked: bool = False       # 抽帧确认无AI水印（防平台识别AI剪辑限流）
    title_variants: list = field(default_factory=list)       # 多版标题供用户挑选（须>=3）
    title_variant_styles: list = field(default_factory=list) # 对应风格（须>=2种,禁千篇一律）
    tags: list = field(default_factory=list) # 发布标签（合规审查）
    subtitle_text: str = ""                  # 字幕全文（合规审查，空=由subtitles派生）
    pinned_comment: str = ""                 # 置顶评（合规审查）
    preflight: dict = field(default_factory=dict)  # 前置三门结果（quality.preflight，确认包自证）
    notes: list = field(default_factory=list)
    # HyperFrames 包装层（2026-12-22 用户拍板默认启用）：ffmpeg 出干净底片
    # （裁切/调色/BGM），标题/逐句字幕/高光强调由 HyperFrames 包装；
    # use_hyperframes=False 时回旧 drawtext/ASS 烧录路径。包装失败明确
    # 报错并保留未包装底片，不静默降级冒充包装成片。
    use_hyperframes: bool = True
    packaging_style: str = "highlight"  # highlight/editorial/kinetic
    title_accent: str = ""              # 标题强调词（空=不强调，不硬凑）
    # 高光 v4 转生产（2026-12-24 用户授权，judge-sync-design 两段式）：
    # highlight-prepare 出判读包 ctx，agent 判读写 ranking，edit 渲染前
    # 校验指纹+解析判读+decide_from_shadow_record 定秒，驱动
    # highlight_at_s 与 BGM 卡点。双判分歧/低置信/无判读/解析失败/
    # 指纹不一致一律回退 B1 并在 meta 标 method/reason/low_confidence，
    # 渲染不阻断。manual（highlight_manual 或显式 highlight_at_s 且
    # 无判读注入）最高优先。开关关闭回到纯 B1（manual/B1 基线）旧行为，
    # 不判读不落日志。highlight_shadow_enabled 为旧字段名兼容保留，
    # highlight_v4_enabled 非 None 时以它为准。
    highlight_shadow_enabled: bool = True
    highlight_v4_enabled: object = None  # None=跟随 highlight_shadow_enabled
    highlight_shadow_log: str = ""     # 空=data/highlight_shadow.jsonl
    shadow_judge_a: object = field(default=None, repr=False)
    shadow_judge_b: object = field(default=None, repr=False)
    shadow_desc: str = ""              # desc/标题证据（空=用 title）
    shadow_category: str = ""          # 空=按 template 映射
    shadow_segments: list = field(default_factory=list)  # 成片相对秒分句，空=用 subtitles
    highlight_context: dict = field(default_factory=dict)  # prepare 产物 ctx
    highlight_ranking_a: str = ""      # agent A 判读 ranking JSON 路径
    highlight_ranking_b: str = ""      # agent B 判读 ranking JSON 路径
    highlight_manual: bool = False     # --highlight-at 显式人工定秒
    highlight_min_confidence: float = 0.45

    def validate(self):
        if self.template not in TEMPLATES:
            raise ValueError(f"unknown template {self.template!r}")
        t = TEMPLATES[self.template]
        if not (t["min_s"] <= self.duration_s <= t["max_s"]):
            raise ValueError(
                f"{self.template} duration {self.duration_s}s outside "
                f"{t['min_s']}-{t['max_s']}s (decision 6)")
        if not Path(self.source).expanduser().exists():
            raise FileNotFoundError(self.source)
        return self


def source_framing_ok(src_w, src_h):
    """源画幅门槛(2026-12-21实测教训):720p横屏裁9:16只剩405px宽,
    放大2.67倍主体出框/糊,机器质检全过观感仍不过。横屏须>=1080p
    (裁切宽>=607px);竖屏须宽>=720。返回(ok,原因)。"""
    if src_h >= src_w:
        return (src_w >= 720, f"竖屏源宽{src_w}px")
    crop_w = int(src_h * 9 / 16)
    return (src_h >= 1080, f"横屏源{src_w}x{src_h}裁9:16宽{crop_w}px")


def probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    return int(s["width"]), int(s["height"]), float(d["format"]["duration"])


def _esc(text):
    return (text.replace("\\", "\\\\").replace(":", "\\:")
            .replace("'", "\\'").replace("%", "\\%"))


def _ass_time(s):
    s = max(float(s), 0.0)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{sec:05.2f}"


def build_ass(subtitles, height=1920, font_px=96):
    """逐句字幕 ASS（纯函数可测）。字幕坐落在抖音底部 UI 区上方，
    白字黑描边，1080x1920 画布。"""
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080",
        f"PlayResY: {height}", "WrapStyle: 0", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, "
        "BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        # 用户2026-12-21:不要黑景白字(BorderStyle=3黑盒)。对标HQ爆火切片:
        # 白字粗体+细描边+柔和投影,无底盒,关键词柔黄强调。
        f"Style: Default,Noto Sans CJK SC,{font_px},&H00FFFFFF,&H00141414,"
        f"&H66000000,-1,1,3,2,2,48,48,{int(height * 0.20)},1", "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text",
    ]
    import re as _re
    for seg in subtitles:
        text = str(seg["text"]).strip().replace("\n", " ")
        # **关键词** → 黄色强调（爆火切片字幕标准）
        text = _re.sub(r"\*\*(.+?)\*\*",
                       r"{\\c&H0000F7FF&\\b1}\1{\\c&H00FFFFFF&}", text)
        if not text or float(seg["end"]) <= float(seg["start"]):
            continue
        lines.append(
            f"Dialogue: 0,{_ass_time(seg['start'])},{_ass_time(seg['end'])},"
            f"Default,,0,0,0,,{text}")
    return "\n".join(lines) + "\n"


def clip_subtitles(segments, start_s, duration_s):
    """源时间轴转写段 → 成片相对字幕，裁剪到片段窗内（纯函数可测）。"""
    out = []
    for seg in segments:
        s = float(seg["start"]) - start_s
        e = float(seg["end"]) - start_s
        if e <= 0 or s >= duration_s:
            continue
        out.append({"start": round(max(s, 0.0), 2),
                    "end": round(min(e, duration_s), 2),
                    "text": str(seg["text"]).strip()})
    return [x for x in out if x["text"] and x["end"] > x["start"]]


def packaging_subtitles(spec):
    """EditSpec 字幕 → HyperFrames 包装字幕轨（纯函数可测）。

    文本以双路校准为准原样透传；**关键词** 标记转 keywords 强调，
    文本去掉标记符。无逐句字幕时 caption 作克制文案单段呈现。
    """
    import re as _re
    out = []
    for seg in spec.subtitles or []:
        raw = str(seg["text"]).strip()
        keywords = list(seg.get("keywords") or [])
        for kw in _re.findall(r"\*\*(.+?)\*\*", raw):
            if kw not in keywords:
                keywords.append(kw)
        text = raw.replace("**", "")
        if not text or float(seg["end"]) <= float(seg["start"]):
            continue
        out.append({"start": float(seg["start"]), "end": float(seg["end"]),
                    "text": text, "keywords": keywords})
    if not out and spec.caption:
        out.append({"start": 0.3, "end": max(spec.duration_s - 0.3, 0.6),
                    "text": spec.caption, "keywords": []})
    return out


def build_filter(spec, src_w, src_h, ass_path="", burn_text=True):
    """Return (filter_complex, reframe_mode). Pure function, unit-tested.

    burn_text=False 时只出干净底片（裁切/调色），标题/字幕/高光章
    交 HyperFrames 包装层，避免双层字幕。"""
    aspect = src_w / src_h
    # 调色串由 resolve_color_grade 渲染前填充（build_filter 纯函数只
    # 消费）；开关关闭/未 resolve 时旧固定配方逐字一致。正常片
    # grade_params 返回的 BASE_FILTER 与旧配方逐字相同。
    grade = "eq=saturation=1.05:contrast=1.03:brightness=0.01,unsharp=5:5:0.4"
    if spec.color_grade_enabled:
        grade = (spec.color_grade_manual
                 or (spec.color_grade_result or {}).get("filter")
                 or grade)
    title = ""
    if spec.title and burn_text:
        # 用户驳回反馈(2026-12-21):标题是设计元素,不是简单白字;
        # 但顶部黄色强调色条被明确要求去除(主备两包均点名黄边难看),
        # 版式只留kicker小字+主标题(描边/投影),禁止装饰边框/色条。
        title = ""
        if spec.kicker:
            title += (f",drawtext=fontfile={FONT}:text='{_esc(spec.kicker)}'"
                      f":fontsize=36:fontcolor=0xFFD60A:borderw=3"
                      f":bordercolor=black@0.8:x=(w-text_w)/2:y=52")
        style = spec.title_style or TEMPLATES[spec.template]["title_style"]
        tcfg = TEMPLATES[spec.template]
        tsize = tcfg["title_font_px"]
        top_y = int(1920 * tcfg["title_top_ratio"])
        if style == "proposition":
            # 拆解H式:黄字黑描边粗体命题句常驻,描边>=字号8%
            title += (f",drawtext=fontfile={FONT}:text='{_esc(spec.title)}'"
                      f":fontsize={tsize}:fontcolor=0xFFD400"
                      f":borderw={max(int(tsize*0.10),6)}:bordercolor=black@0.95"
                      f":x=(w-text_w)/2:y={top_y}")
        elif style == "sticker":
            # 拆解B式:橙黄漫画贴纸字点题,红底衬+粗描边
            title += (f",drawtext=fontfile={FONT}:text='{_esc(spec.title)}'"
                      f":fontsize={tsize}:fontcolor=0xFFE45C"
                      f":borderw={max(int(tsize*0.10),6)}:bordercolor=black@0.95"
                      f":box=1:boxcolor=0xE63946@0.88:boxborderw=20"
                      f":x=(w-text_w)/2:y='{top_y}+18*exp(-6*t)'")
        else:  # visual:纯视觉浪漫类零标题,desc承担标题(拆解F/G)
            pass
    if burn_text and spec.highlight_text and spec.highlight_at_s >= 0:
        hs, he = spec.highlight_at_s, spec.highlight_at_s + 1.6
        title += (f",drawtext=fontfile={FONT}:text='{_esc(spec.highlight_text)}'"
                  f":fontsize=64:fontcolor=0xFFD60A:borderw=5"  # 同源:高光只留一层小贴纸(84->64)
                  f":bordercolor=black@0.9:box=1:boxcolor=0xE63946@0.85"
                  f":boxborderw=12:x=(w-text_w)/2:y=h*0.62"
                  f":enable='between(t,{hs:.2f},{he:.2f})'")
    caption = ""
    if burn_text and spec.caption:
        caption = (f",drawtext=fontfile={FONT}:text='{_esc(spec.caption)}'"
                   f":fontsize=44:fontcolor=white:borderw=2:bordercolor=black@0.55"
                   f":x=(w-text_w)/2:y=h-260")
    if burn_text and ass_path:
        esc = ass_path.replace("\\", "\\\\").replace(":", "\\:") \
                      .replace("'", "\\'")
        caption += f",subtitles='{esc}'"
    # 源带烧录字幕时先裁掉底部字幕带再构图,绝不双层字幕(责任规矩)
    pre = ""
    r = min(max(spec.crop_bottom_ratio, 0.0), 0.2)
    if r > 0:
        pre = f"crop=iw:'floor(ih*{1-r:.3f}/2)*2':0:0,"
    if aspect <= 0.75:  # vertical-ish: crop to 9:16, keep subject centred
        fc = (f"[0:v]fps=30,{pre}crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',"
              f"scale={OUT_W}:{OUT_H}:flags=lanczos,{grade}{title}{caption}[v]")
        mode = "crop_9_16"
    else:  # landscape: TRUE 9:16 subject crop, no blur-fill/letterbox/4:5
        # reframe 取值保持 crop_9_16_landscape（QC gate 只认此值）；
        # 实际构图模式（follow/split/static_fallback）记 meta.face_track。
        mode = "crop_9_16_landscape"
        ft = spec.face_track_result or {}
        # pre 裁底后有效高：轨迹钳制与 crop 宽都以裁后 ih 为准
        eff_h = int(src_h * (1 - r) // 2 * 2) if r > 0 else src_h
        if ft.get("mode") == "split" and len(ft.get("tracks") or []) == 2:
            # 双人上下分屏：每半 1080x960，crop 宽=eff_h*9/8；
            # grade/title/caption 在 vstack 后只叠一次。
            from editing.face_track import crop_x_expression
            exprs = []
            for track in ft["tracks"]:
                raw = crop_x_expression(track, src_w, eff_h * 9 / 8)
                exprs.append("max(0\\,min(iw-ih*9/8\\,"
                             + raw.replace(",", "\\,") + "))")
            fc = (f"[0:v]fps=30,{pre}split=2[ft0][ft1];"
                  f"[ft0]crop='ih*9/8':ih:'{exprs[0]}':0,"
                  f"scale={OUT_W}:{OUT_H // 2}:flags=lanczos[fttop];"
                  f"[ft1]crop='ih*9/8':ih:'{exprs[1]}':0,"
                  f"scale={OUT_W}:{OUT_H // 2}:flags=lanczos[ftbot];"
                  f"[fttop][ftbot]vstack=inputs=2,"
                  f"{grade}{title}{caption}[v]")
        elif ft.get("mode") == "follow" and ft.get("trajectory"):
            from editing.face_track import crop_x_expression
            raw = crop_x_expression(ft["trajectory"], src_w,
                                    eff_h * 9 / 16)
            expr = ("max(0\\,min(iw-ih*9/16\\,"
                    + raw.replace(",", "\\,") + "))")
            fc = (f"[0:v]fps=30,{pre}crop='ih*9/16':ih:'{expr}':0,"
                  f"scale={OUT_W}:{OUT_H}:flags=lanczos,"
                  f"{grade}{title}{caption}[v]")
        else:  # 静态回退：与跟踪上线前表达式逐字一致
            fx = min(max(spec.focus_x, 0.0), 1.0)
            fc = (f"[0:v]fps=30,{pre}crop='ih*9/16':ih:'max(0,min(iw-ih*9/16,{fx}*iw-ih*9/32))':0,"
                  f"scale={OUT_W}:{OUT_H}:flags=lanczos,{grade}{title}{caption}[v]")
    return fc, mode


def resolve_face_track(spec, src, src_w, src_h):
    """渲染前人脸跟踪解析：填充 spec.face_track_result，返回 meta dict。

    横屏（aspect>0.75）默认启用；关闭/人工 focus_x/竖屏/模型缺失/
    检出率不足/跟踪异常一律回退静态 focus_x，meta 标 mode=
    static_fallback + reason，绝不静默。crop_bottom_ratio>0 时轨迹
    cx 按裁底后有效高重算钳制（裁切窗变窄，脸不贴边）。"""
    import time as _time
    r = min(max(spec.crop_bottom_ratio, 0.0), 0.2)
    eff_h = int(src_h * (1 - r) // 2 * 2) if r > 0 else src_h
    meta = {"enabled": bool(spec.face_track_enabled),
            "mode": "static_fallback", "reason": None,
            "detect_rate": None, "n_frames": None, "mean_score": None,
            "split_rate": None, "cx_min": None, "cx_max": None,
            "elapsed_s": 0.0, "focus_x": spec.focus_x,
            "crop_bottom_ratio": r, "effective_h": eff_h}
    spec.face_track_result = {}
    if not spec.face_track_enabled:
        meta["reason"] = "disabled"
        return meta
    if spec.face_track_manual:
        meta["reason"] = "manual_focus_x"
        return meta
    if src_w / src_h <= 0.75:
        meta["reason"] = "vertical_source"
        return meta
    from editing import face_track as _ft
    if not Path(_ft.MODEL_PATH).exists():
        meta["reason"] = "model_missing"
        return meta
    t0 = _time.monotonic()
    try:
        result = _ft.track_subject(
            src, spec.start_s, spec.duration_s,
            min_detect_rate=spec.face_track_min_detect_rate)
    except FileNotFoundError:
        meta["reason"] = "model_missing"
        meta["elapsed_s"] = round(_time.monotonic() - t0, 2)
        return meta
    except Exception as exc:  # 跟踪失败不阻断渲染，回退留痕
        meta["reason"] = f"track_error:{type(exc).__name__}"
        meta["elapsed_s"] = round(_time.monotonic() - t0, 2)
        return meta
    meta["elapsed_s"] = round(_time.monotonic() - t0, 2)
    if result is None:
        meta["reason"] = "low_detect_rate"
        return meta
    # 裁底坐标系：cx 钳制按裁后有效高重算（全高口径偏宽会贴边）
    def reclamp(traj, crop_w):
        lo = crop_w / 2.0 / src_w
        hi = 1.0 - lo
        return [{**p, "cx": min(max(p["cx"], lo), hi)} for p in traj]
    mode = result.get("mode", "follow")
    trajectory = reclamp(result["trajectory"], eff_h * 9 / 16)
    tracks = None
    if mode == "split" and len(result.get("tracks") or []) == 2:
        if eff_h * 9 / 8 >= src_w:
            # 分屏半窗比源还宽（近方图）：降级单人跟随并留痕
            mode = "follow"
            meta["reason"] = "split_window_too_wide"
        else:
            tracks = [reclamp(t, eff_h * 9 / 8)
                      for t in result["tracks"]]
    spec.face_track_result = {"mode": mode, "trajectory": trajectory,
                              "tracks": tracks}
    cxs = [p["cx"] for p in trajectory]
    meta.update({"mode": mode, "detect_rate": result.get("detect_rate"),
                 "n_frames": result.get("n_frames"),
                 "mean_score": result.get("mean_score"),
                 "split_rate": result.get("split_rate"),
                 "split_motion_std": result.get("split_motion_std"),
                 "cx_min": round(min(cxs), 4) if cxs else None,
                 "cx_max": round(max(cxs), 4) if cxs else None})
    return meta


# ---------- 逐片自适应调色：render 前 resolve（第3块） ----------
# 测量对象是实际裁切窗（监工 R1）：抽源选段帧后按构图模式裁到
# 成片实际窗口（follow 用轨迹中位 cx、split 双窗分别测取偏色更
# 差者、静态用 focus_x、竖屏居中窗），crop_bottom 裁底同步。
# 复测走监工路径 (a)：采样帧离线模拟配方（numpy 通道增益/eq
# 近似）迭代，禁止整片重渲复测（R6）；加强一轮叠加 verify delta
# 重建滤镜串，第二轮仍超标 verdict=fail 进 gate 硬项拦截。

def _grade_crop_windows(spec, src_w, src_h):
    """实际裁切窗列表 [(x0_frac, x1_frac, y1_frac, label)]（源坐标比例）。"""
    r = min(max(spec.crop_bottom_ratio, 0.0), 0.2)
    eff_h = int(src_h * (1 - r) // 2 * 2) if r > 0 else src_h
    y1 = eff_h / src_h
    if src_w / src_h <= 0.75:  # 竖屏居中 9:16 窗
        crop_w = min(src_w, eff_h * 9 / 16)
        x0 = (src_w - crop_w) / 2 / src_w
        return [(x0, x0 + crop_w / src_w, y1, "vertical_center")]
    ft = spec.face_track_result or {}
    if ft.get("mode") == "split" and len(ft.get("tracks") or []) == 2:
        crop_w = eff_h * 9 / 8
        wins = []
        for i, track in enumerate(ft["tracks"]):
            cxs = sorted(pt["cx"] for pt in track)
            cx = cxs[len(cxs) // 2] if cxs else 0.5
            x0 = min(max(cx * src_w - crop_w / 2, 0), src_w - crop_w)
            wins.append((x0 / src_w, (x0 + crop_w) / src_w, y1,
                         f"split_{i}"))
        return wins
    crop_w = eff_h * 9 / 16
    if ft.get("mode") == "follow" and ft.get("trajectory"):
        cxs = sorted(pt["cx"] for pt in ft["trajectory"])
        cx, label = cxs[len(cxs) // 2], "follow_median"
    else:
        cx, label = min(max(spec.focus_x, 0.0), 1.0), "static_focus"
    x0 = min(max(cx * src_w - crop_w / 2, 0), src_w - crop_w)
    return [(x0 / src_w, (x0 + crop_w) / src_w, y1, label)]


def _crop_frames(frames, window):
    x0f, x1f, y1f, _ = window
    out = []
    for f in frames:
        h, w = f.shape[:2]
        x0, x1 = int(x0f * w), max(int(x1f * w), int(x0f * w) + 8)
        y1 = max(int(y1f * h), 8)
        out.append(f[:y1, x0:x1])
    return out


def _simulate_grade(frames, params):
    """采样帧离线模拟调色配方（复测用，不重渲整片）。

    通道增益/brightness 线性精确；contrast 绕 128、saturation
    向 luma 混合为 ffmpeg eq 近似；hqdn3d 降噪不模拟（只影响
    噪声/clarity，不影响偏色/曝光判定口径）。"""
    import numpy as np
    gains = params.get("wb_gains") or [1.0, 1.0, 1.0]
    brightness = params.get("brightness", 0.01)
    contrast = params.get("contrast", 1.03)
    saturation = params.get("saturation", 1.05)
    out = []
    for f in frames:
        a = f * np.array(gains, dtype=np.float64)
        a = (a - 128.0) * contrast + 128.0 + (brightness - 0.01) * 255.0
        luma = (0.299 * a[..., 0] + 0.587 * a[..., 1]
                + 0.114 * a[..., 2])[..., None]
        a = luma + (a - luma) * (saturation / 1.05)
        out.append(np.clip(a, 0, 255))
    return out


def _rebuild_grade_filter(params):
    """参数 dict -> 滤镜串（加强轮叠加 delta 后重建，格式同
    color_grade.grade_params 输出）。"""
    from editing.color_grade import BASE_UNSHARP
    parts = []
    if params.get("hqdn3d"):
        luma, chroma = params["hqdn3d"][0], params["hqdn3d"][1]
        parts.append(f"hqdn3d={luma:.2f}:{chroma:.2f}:3:2")
    gains = params.get("wb_gains")
    if gains and any(abs(g - 1.0) >= 0.01 for g in gains):
        parts.append(f"colorchannelmixer=rr={gains[0]:.4f}"
                     f":gg={gains[1]:.4f}:bb={gains[2]:.4f}")
    parts.append(f"eq=saturation={params.get('saturation', 1.05)}"
                 f":contrast={params.get('contrast', 1.03)}"
                 f":brightness={params.get('brightness', 0.01)}")
    parts.append(BASE_UNSHARP)
    return ",".join(parts)


def resolve_color_grade(spec, src, src_w, src_h):
    """渲染前调色解析：填充 spec.color_grade_result，返回 meta dict。

    开关关闭/人工配方/测量失败一律回退旧配方并标 mode/reason，
    不阻断渲染。meta 四件套：enabled/mode/reason/measured/params/
    rounds/verdict/elapsed_s。"""
    import time as _time
    t0 = _time.monotonic()
    meta = {"enabled": bool(spec.color_grade_enabled), "mode": "legacy",
            "reason": None, "measured": None, "params": {},
            "filter": None, "rounds": 0, "verdict": "pass",
            "verify_detail": None, "window": None, "elapsed_s": 0.0}
    spec.color_grade_result = {}
    if not spec.color_grade_enabled:
        meta["reason"] = "disabled"
        return meta
    if spec.color_grade_manual:
        meta.update({"mode": "manual", "filter": spec.color_grade_manual,
                     "reason": "manual_filter"})
        spec.color_grade_result = {"filter": spec.color_grade_manual}
        return meta
    from editing import color_grade as _cg
    try:
        frames = _cg.sample_segment_frames(src, spec.start_s,
                                           spec.duration_s)
        if not frames:
            raise ValueError("no_frames")
        windows = _grade_crop_windows(spec, src_w, src_h)
        measured = []
        for win in windows:
            cropped = _crop_frames(frames, win)
            m = _cg.measure_frames(cropped)
            if m.get("ok"):
                measured.append((win, cropped, m))
        if not measured:
            raise ValueError("measure_failed")
        # split 双窗取偏色更差者（口径写死，meta.window 留痕）
        win, cropped, m = max(
            measured, key=lambda x: max(abs(x[2]["cast_du"]),
                                        abs(x[2]["cast_dv"])))
        template = {"romantic": "romance"}.get(spec.template,
                                               spec.template)
        graded = _cg.grade_params(m, template=template)
        params = dict(graded["params"])
        filt = graded["filter"]
        rounds = 1
        after = _cg.measure_frames(_simulate_grade(cropped, params)) \
            if params else m
        verdict = _cg.verify_grade(m, after, round_no=1)
        if verdict["status"] == "strengthen":
            # 加强一轮：叠加 delta（增益相乘、brightness 相加）重建
            delta = verdict.get("delta") or {}
            if delta.get("wb_gains_extra"):
                base = params.get("wb_gains") or [1.0, 1.0, 1.0]
                params["wb_gains"] = [
                    round(min(max(b * e, _cg.GAIN_MIN), _cg.GAIN_MAX), 4)
                    for b, e in zip(base, delta["wb_gains_extra"])]
            if delta.get("brightness_delta"):
                params["brightness"] = round(
                    params.get("brightness", _cg.BASE_BRIGHTNESS)
                    + delta["brightness_delta"], 4)
            filt = _rebuild_grade_filter(params)
            rounds = 2
            after = _cg.measure_frames(_simulate_grade(cropped, params))
            verdict = _cg.verify_grade(m, after, round_no=2)
        meta.update({
            "mode": "adaptive" if graded["changed"] or rounds == 2
                    else "legacy",
            "reason": "；".join(graded["reasons"]),
            "measured": {k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in m.items()
                         if k not in ("channel_mean",)},
            "params": params, "filter": filt, "rounds": rounds,
            "verdict": "fail" if verdict["status"] == "fail" else "pass",
            "verify_detail": verdict.get("detail"),
            "window": win[3]})
        spec.color_grade_result = {"filter": filt, "params": params}
    except Exception as exc:  # 测量异常回退旧配方，不阻断渲染
        meta.update({"mode": "legacy_fallback",
                     "reason": f"measure_error:{type(exc).__name__}:{exc}"})
        spec.color_grade_result = {}
    meta["elapsed_s"] = round(_time.monotonic() - t0, 2)
    return meta


# ---------- 高光 v4 转生产：prepare 上下文 + 渲染前决策 ----------
# 设计：hidden_files/task-state/judge-sync-design.md（两段式、agent
# 在环、渲染前决策）。决策必须在 build_filter 之前完成，定秒才
# 真正驱动高光贴纸/HyperFrames highlight_at 与 BGM 卡点。

def _highlight_category(template, category=""):
    return category or ("romantic" if template == "romantic" else "humor")


def _segments_fingerprint(segments):
    import hashlib
    canon = [{"start": round(float(s.get("start", 0)), 3),
              "end": round(float(s.get("end", 0)), 3),
              "text": str(s.get("text", "")).replace("**", "").strip()}
             for s in (segments or [])]
    return hashlib.sha256(json.dumps(
        canon, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def highlight_context_fingerprint(source, start_s, duration_s, segments,
                                  desc, template):
    """ctx 指纹：源身份（路径+size+mtime）+选段+分句哈希+desc+模板。
    prepare 与 edit 任一对不上即 context_mismatch 回退 B1。"""
    import hashlib
    src = Path(source).expanduser()
    try:
        st = src.stat()
        ident = f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        ident = f"{src}|missing"
    raw = "|".join([ident, str(float(start_s)), str(float(duration_s)),
                    _segments_fingerprint(segments), desc or "",
                    template or ""])
    return hashlib.sha256(raw.encode()).hexdigest()


def _b1_baseline(duration_s, segments, signals):
    """B1 五信号基线（回退定秒）：top1 + top3。无候选 at_s=None。"""
    from editing.highlight import score_highlights
    result = score_highlights(
        duration_s, segments=segments,
        audio_rms=(signals or {}).get("rms"),
        frame_diff=(signals or {}).get("frame_diff"))
    cands = result.get("candidates") or []
    return {"at_s": cands[0]["at_s"] if cands else None,
            "candidates_top3": cands[:3],
            "signals_present": result.get("signals_present"),
            "confidence": result.get("confidence")}


def build_highlight_context(source, start_s=0.0, duration_s=20.0,
                            template="humor", segments=None, desc=None,
                            title="", category="", clip_id=""):
    """highlight-prepare 核心：抽信号 + B1 基线 + v4 候选池 +
    双判 prompt/packet + 指纹，组装 ctx dict（agent 判读输入）。

    segments 为成片相对秒分句；desc 空时用 title。信号带磁盘缓存，
    edit 段同区间命中不重抽。"""
    from editing import highlight_v4 as _v4
    from editing.highlight_production import (
        sentence_boundaries_from_segments)
    from editing.highlight_shadow import (
        _clean_segments, _seed_for, extract_signals)
    from editing.highlight_signals import assemble_peak_times
    src = str(Path(source).expanduser())
    segments = list(segments or [])
    desc = desc if desc is not None else (title or None)
    category = _highlight_category(template, category)
    clip_id = clip_id or Path(src).stem
    signals = extract_signals(src, start_s, duration_s)
    b1 = _b1_baseline(duration_s, segments, signals)
    result = _v4.score_candidates_v4(
        duration_s, segments=_clean_segments(segments),
        rms=signals.get("rms"), frame_diff=signals.get("frame_diff"),
        laugh_feat=signals.get("laugh_feat"), category=category,
        desc=desc, extra_laugh_onsets=signals.get("extra_laugh_onsets"))
    pool = result.get("rerank_pool") or []
    seed = _seed_for(clip_id, src)
    packet_a = packet_b = None
    prompt_a = prompt_b = ""
    if pool:
        packet_a, _ = _v4.build_packet_v4(
            result, duration_s=duration_s, desc=desc, seed=seed)
        packet_b, _ = _v4.build_packet_v4(
            result, duration_s=duration_s, desc=desc, seed=seed + 7919)
        prompt_a = _v4.render_prompt_v4(packet_a)
        prompt_b = _v4.render_prompt_v4(packet_b)
    return {
        "version": 1, "clip_id": clip_id, "source": src,
        "start_s": float(start_s), "duration_s": float(duration_s),
        "template": template, "category": category, "desc": desc,
        "fingerprint": highlight_context_fingerprint(
            src, start_s, duration_s, segments, desc, template),
        "b1": b1,
        "v4": {"subtype": result.get("subtype"),
               "pool_size": len(pool), "result_pool": pool,
               "seed": seed,
               "abstain_reasons": result.get("abstain_reasons") or []},
        "signals": signals,
        "peak_times_s": assemble_peak_times(signals),
        "sentence_boundaries": sentence_boundaries_from_segments(segments),
        "prompt_a": prompt_a, "prompt_b": prompt_b,
        "packet_a": packet_a, "packet_b": packet_b,
    }


def _highlight_v4_on(spec):
    if spec.highlight_v4_enabled is not None:
        return bool(spec.highlight_v4_enabled)
    return bool(spec.highlight_shadow_enabled)


def resolve_highlight_decision(spec, clip_id=""):
    """渲染前定秒决策（judge-sync-design §2）：改 spec.highlight_at_s
    / bgm_beat_s / highlight_text，返回 (decision, shadow_record,
    should_log)。全部回退路径不抛、不阻断渲染、留痕 meta。

    优先级：manual > v4 判读 > B1 回退。开关关闭 = 纯 B1 旧行为
    （manual/B1 基线，不判读不落日志）。"""
    from editing.highlight_production import (
        decide_from_shadow_record, sentence_boundaries_from_segments)
    from editing.highlight_shadow import (
        _clean_segments, _seed_for, build_judged_record, extract_signals,
        judge_from_ranking_file)
    from editing.highlight_signals import assemble_peak_times

    src = str(Path(spec.source).expanduser())
    segments = spec.shadow_segments or spec.subtitles
    desc = spec.shadow_desc or spec.title or None
    category = _highlight_category(spec.template, spec.shadow_category)
    clip_id = clip_id or Path(spec.output or src).stem
    ctx = spec.highlight_context or {}
    has_judge_inject = bool(
        spec.shadow_judge_a or spec.shadow_judge_b
        or spec.highlight_ranking_a or spec.highlight_ranking_b)
    manual = bool(spec.highlight_manual) or (
        spec.highlight_at_s >= 0 and not ctx and not has_judge_inject)
    v4_on = _highlight_v4_on(spec)

    # 指纹校验（ctx 存在时）：对不上则 ctx 整体作废走回退
    ctx_ok = False
    ctx_error = None
    if ctx:
        if ctx.get("_load_error"):
            ctx_error = str(ctx["_load_error"])
        else:
            expect = highlight_context_fingerprint(
                src, spec.start_s, spec.duration_s, segments, desc,
                spec.template)
            ctx_ok = bool(ctx.get("fingerprint")) and \
                ctx["fingerprint"] == expect
            if not ctx_ok:
                ctx_error = "fingerprint_mismatch"

    # 信号与 B1 基线：ctx 有效时用 ctx 的（prepare 已算），否则现算
    signals = ctx.get("signals") if ctx_ok else None
    b1_at = None
    if ctx_ok:
        b1_at = (ctx.get("b1") or {}).get("at_s")
    if b1_at is None and spec.highlight_at_s >= 0 and not manual:
        b1_at = float(spec.highlight_at_s)  # 外部传入的 B1 基线
    need_baseline = not manual and b1_at is None
    if signals is None and (need_baseline or (v4_on and not manual)):
        try:
            signals = extract_signals(src, spec.start_s, spec.duration_s)
        except Exception:
            signals = {"rms": None, "frame_diff": None,
                       "laugh_feat": None, "extra_laugh_onsets": None,
                       "errors": {}}
    if need_baseline:
        b1_at = _b1_baseline(spec.duration_s, segments, signals)["at_s"]
    boundaries = (ctx.get("sentence_boundaries") if ctx_ok else None) \
        or sentence_boundaries_from_segments(segments)
    peak_times = assemble_peak_times(signals) if signals else \
        list(ctx.get("peak_times_s") or []) if ctx_ok else []

    def finish(decision, record, should_log):
        at = decision.get("at_s")
        spec.highlight_at_s = float(at) if at is not None else -1.0
        # BGM 卡点对齐：未显式给 beat 且有 BGM 时对齐定秒（容差门 ±0.3s）
        if spec.bgm_path and spec.bgm_beat_s < 0 and at is not None:
            spec.bgm_beat_s = float(at)
        decision.setdefault("b1_at_s", b1_at)
        decision.setdefault("context_fingerprint",
                            ctx.get("fingerprint") if ctx else None)
        if record is not None:
            record["production"] = {
                "method": decision["method"], "at_s": at,
                "text": spec.highlight_text or "",
                "fallback_reason": decision.get("reason")
                if decision["method"] == "b1_fallback" else None}
            record["enabled"] = v4_on
        return decision, record, should_log

    def base_decision(method, at, reason, low=False, confidence=None):
        return {"method": method, "at_s": at, "onset_s": None,
                "peak_snapped": False, "confidence": confidence,
                "reason": reason, "low_confidence": low,
                "v4_at_s": None, "dual_agreement": "unknown",
                "judges_called": 0, "judge_errors": {}}

    if manual:
        at = float(spec.highlight_at_s) if spec.highlight_at_s >= 0 else None
        decision = base_decision("manual", at, "manual_override")
        record = None
        if not v4_on:
            record = {"enabled": False, "clip_id": clip_id,
                      "shadow": {"status": "disabled"},
                      "production": {"method": "manual", "at_s": at},
                      "dual": {"agreement": "unknown",
                               "abstain_signal": None},
                      "diff": {"delta_s": None, "same_peak": None}}
        elif v4_on:
            record = build_judged_record(
                result={"rerank_pool": [], "subtype": None},
                duration_s=spec.duration_s, clip_id=clip_id, source=src,
                template=spec.template, category=category,
                production_at_s=at, production_text=spec.highlight_text,
                production_method="manual")
            record["shadow"]["status"] = "manual_override"
            record["dual"]["decision"] = "manual_override"
        return finish(decision, record, v4_on)

    if not v4_on:
        # 纯 B1 旧行为：不判读、不落日志；无基线则无高光贴纸
        at = float(b1_at) if b1_at is not None else None
        decision = base_decision(
            "b1_fallback", at,
            "v4_disabled" if at is not None else "b1_missing",
            low=at is None)
        record = {"enabled": False, "clip_id": clip_id,
                  "shadow": {"status": "disabled"},
                  "production": {"method": "b1_fallback", "at_s": at},
                  "dual": {"agreement": "unknown", "abstain_signal": None},
                  "diff": {"delta_s": None, "same_peak": None}}
        return finish(decision, record, False)

    # v4 生产路径：组 result（ctx 池优先，保证 ranking 字母对齐）
    pre_reason = None
    if ctx and not ctx_ok:
        pre_reason = "context_mismatch"
        result = {"rerank_pool": [], "subtype": None}
        seed = _seed_for(clip_id, src)
    elif ctx_ok:
        v4ctx = ctx.get("v4") or {}
        result = {"rerank_pool": v4ctx.get("result_pool") or [],
                  "subtype": v4ctx.get("subtype"),
                  "pool_size": v4ctx.get("pool_size"),
                  "abstain_reasons": v4ctx.get("abstain_reasons") or []}
        seed = v4ctx.get("seed") or _seed_for(clip_id, src)
    else:
        from editing import highlight_v4 as _v4
        try:
            result = _v4.score_candidates_v4(
                spec.duration_s, segments=_clean_segments(segments),
                rms=(signals or {}).get("rms"),
                frame_diff=(signals or {}).get("frame_diff"),
                laugh_feat=(signals or {}).get("laugh_feat"),
                category=category, desc=desc,
                extra_laugh_onsets=(signals or {}).get(
                    "extra_laugh_onsets"))
        except Exception as exc:
            result = {"rerank_pool": [], "subtype": None,
                      "abstain_reasons": []}
            pre_reason = "judge_parse_error"
            ctx_error = f"{type(exc).__name__}: {exc}"
        seed = _seed_for(clip_id, src)

    judge_a, judge_b = spec.shadow_judge_a, spec.shadow_judge_b
    ranking_error = None
    if judge_a is None and spec.highlight_ranking_a:
        try:
            judge_a = judge_from_ranking_file(spec.highlight_ranking_a)
        except Exception as exc:
            ranking_error = f"{type(exc).__name__}: {exc}"
    if judge_b is None and spec.highlight_ranking_b:
        try:
            judge_b = judge_from_ranking_file(spec.highlight_ranking_b)
        except Exception as exc:
            ranking_error = ranking_error or f"{type(exc).__name__}: {exc}"

    signals_meta = {
        "source": "prepare_context" if ctx_ok else "extracted_from_media",
        "n_rms": len((signals or {}).get("rms") or []),
        "n_frame_diff": len((signals or {}).get("frame_diff") or []),
        "n_laugh_feat": len((signals or {}).get("laugh_feat") or []),
        "n_laugh_onsets": len(
            (signals or {}).get("extra_laugh_onsets") or []),
        "errors": (signals or {}).get("errors") or {}}
    record = build_judged_record(
        result=result, judge_a=judge_a, judge_b=judge_b,
        duration_s=spec.duration_s, desc=desc, seed=seed,
        clip_id=clip_id, source=src, template=spec.template,
        category=category, production_at_s=b1_at,
        production_text=spec.highlight_text,
        signals_meta=signals_meta)
    if pre_reason == "context_mismatch":
        record["shadow"]["status"] = "context_mismatch"
        record["dual"]["decision"] = "context_mismatch"
        if ctx_error:
            record["context_error"] = ctx_error
    if ranking_error:
        record["dual"].setdefault("judge_errors", {})["ranking_file"] = \
            ranking_error

    decision = decide_from_shadow_record(
        record, sentence_boundaries=boundaries, peak_times_s=peak_times,
        min_confidence=spec.highlight_min_confidence)
    # 决策函数之外的回退原因由集成层补枚举（design §2.3）
    if decision["method"] == "b1_fallback":
        status = (record.get("shadow") or {}).get("status")
        judge_errors = (record.get("dual") or {}).get("judge_errors") or {}
        if pre_reason:
            decision["reason"] = pre_reason
        elif status == "no_candidates":
            decision["reason"] = "no_candidates"
        elif status == "no_judge":
            decision["reason"] = "judge_parse_error" if ranking_error \
                else "no_judge"
        elif status == "error" or judge_errors:
            decision["reason"] = "judge_parse_error"
        elif (record.get("dual") or {}).get("decision") == \
                "structural_abstain":
            decision["reason"] = "structural_abstain"
        elif decision["reason"] == "v4_abstain" and \
                decision.get("confidence") is not None and \
                float(decision["confidence"]) < \
                spec.highlight_min_confidence:
            # _judge_and_fill 把低置信也标 abstain；回退原因须区分
            decision["reason"] = "v4_low_confidence"
        if decision.get("at_s") is None:
            decision["reason"] = "b1_missing"
            decision["low_confidence"] = True
    decision["v4_at_s"] = (record.get("shadow") or {}).get("at_s")
    decision["dual_agreement"] = (record.get("dual") or {}).get(
        "agreement", "unknown")
    decision["judges_called"] = (record.get("dual") or {}).get(
        "judges_called", 0)
    decision["judge_errors"] = (record.get("dual") or {}).get(
        "judge_errors") or {}
    # 高光强调字：v4 采用且未给 text 时用 proposition（合规+长度门）
    if decision["method"] == "v4" and not spec.highlight_text:
        prop = str((record.get("shadow") or {}).get("proposition")
                   or "").strip()
        if prop and len(prop) <= 20:
            try:
                from quality.compliance import check_text
                blocking = [h for h in check_text(prop, "highlight_text")
                            if h["level"] in ("fail", "replace")]
            except Exception:
                blocking = [True]
            if not blocking:
                spec.highlight_text = prop
                decision["highlight_text_source"] = "v4_proposition"
    return finish(decision, record, True)



def _subtitle_alignment_meta(spec):
    """字幕起音对齐证据（meta.subtitle_alignment）：字幕起始 vs
    转写分句起音。无 voice_onsets 标 unmeasured，不冒充对齐。"""
    from quality.golden_check import check_subtitle_onset
    subs = [float(s["start"]) for s in (spec.subtitles or [])
            if s.get("start") is not None]
    onsets = [float(t) for t in (spec.voice_onsets or [])]
    if not subs:
        return {"source": "unmeasured", "reason": "no_subtitles"}
    if not onsets:
        return {"source": "unmeasured", "reason": "no_voice_onsets",
                "n_subtitles": len(subs)}
    r = check_subtitle_onset(subs, onsets)
    return {"source": "transcript_segments", "ok": r["pass"],
            "detail": r["detail"], **r["stats"]}


def render_clip(spec):
    spec.validate()
    src = str(Path(spec.source).expanduser())
    src_w, src_h, src_dur = probe_size(src)
    ok, why = source_framing_ok(src_w, src_h)
    if not ok and not spec.allow_lowres_source:
        raise ValueError(f"源画幅不合格({why}):真9:16主体满幅撑不起,"
                         "换1080p以上横屏/720宽以上竖屏素材,或显式allow_lowres_source")
    if spec.start_s + spec.duration_s > src_dur + 0.5:
        raise ValueError(
            f"segment {spec.start_s}+{spec.duration_s}s exceeds source {src_dur:.1f}s")
    out = Path(spec.output or
               f"data/clips/{Path(src).stem}-{spec.template}-{int(spec.start_s)}s.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    # HyperFrames 默认启用：ffmpeg 只出干净底片，包装后写最终成片；
    # 关闭时旧路径直接烧录到最终成片。
    base_out = out.with_name(out.stem + ".base.mp4") if spec.use_hyperframes else out
    # 高光定秒决策前移到渲染之前（转生产）：定秒驱动贴纸/包装/BGM卡点，
    # 回退矩阵见 resolve_highlight_decision，失败不阻断渲染。
    highlight_decision, shadow_meta, _shadow_should_log = \
        resolve_highlight_decision(spec, clip_id=out.stem)
    # 人脸跟踪构图解析（渲染前）：横屏默认跟随/分屏，失败回退静态
    # focus_x 并在 meta.face_track 留痕；底片与成片共用同一裁切。
    face_track_meta = resolve_face_track(spec, src, src_w, src_h)
    # 逐片调色解析（渲染前，顺序依赖 face_track 轨迹定测量窗）
    color_grade_meta = resolve_color_grade(spec, src, src_w, src_h)
    ass_path = ""
    if spec.subtitles and not spec.use_hyperframes:
        ass_file = out.with_suffix(".ass")
        sub_px = 80 if spec.duration_s < 25 else TEMPLATES[spec.template]["subtitle_font_px"]  # 同源:短片96偏大
        ass_file.write_text(build_ass(spec.subtitles, height=1920, font_px=sub_px), encoding="utf-8")
        ass_path = str(ass_file.resolve())
    fc, mode = build_filter(spec, src_w, src_h, ass_path=ass_path,
                            burn_text=not spec.use_hyperframes)
    fade_out_start = max(spec.duration_s - 0.5, 0)
    inputs = ["-ss", str(spec.start_s), "-t", str(spec.duration_s), "-i", src]
    # 立体声 48kHz 硬口径：人声居中升混、BGM 保持自身立体声，
    # 不许单声道/96kHz（v3 教训）。aformat 负责单声道升混与
    # 多声道下混到 stereo，aresample 锁定 48000。
    stereo48 = "aresample=48000,aformat=channel_layouts=stereo"
    audio_clean_meta = {"enabled": False, "method": None,
                        "mix_clean_ratio": spec.audio_mix_ratio,
                        "laugh_protect": bool(spec.audio_laugh_protect),
                        "output_sample_rate": 48000, "output_channels": 2}
    if spec.bgm_path:
        voice_idx, bgm_idx = 0, 1
        if spec.audio_clean_enabled:
            # 叠 BGM 前自动清源背景音，只留人声（默认开，开关可关）。
            # 清理失败明确报错，不静默用未清理源音叠 BGM。
            from editing.audio_clean import clean_source_audio
            cache_dir = spec.audio_clean_cache_dir or str(
                Path(__file__).resolve().parent.parent
                / "data" / "audio_clean_cache")
            # 笑声 onset 复用 highlight-prepare 已算信号（成片相对秒），
            # 省 YAMNet 重算；无 ctx 时 clean 内部自动检。
            _ctx_signals = (spec.highlight_context or {}).get(
                "signals") or {}
            voice_wav, audio_clean_meta = clean_source_audio(
                src, spec.start_s, spec.duration_s,
                speech_segments=spec.subtitles,
                model_path=spec.audio_clean_model or None,
                alpha=spec.audio_clean_alpha, floor=spec.audio_clean_floor,
                gate_floor=spec.audio_clean_gate_floor,
                cache_dir=cache_dir, mix_ratio=spec.audio_mix_ratio,
                laugh_protect=spec.audio_laugh_protect,
                laugh_onsets=_ctx_signals.get("extra_laugh_onsets"))
            inputs += ["-i", voice_wav]
            voice_idx, bgm_idx = 1, 2
        # BGM垫底:循环补足时长、压低音量、尾部淡出;原声响度归一后混音。
        inputs += ["-stream_loop", "-1", "-ss", str(spec.bgm_start_s),
                   "-t", str(spec.duration_s), "-i",
                   str(Path(spec.bgm_path).expanduser())]
        # 人声侧链闪避 BGM（首包参数单）+ 混音后整体 loudnorm，避免 amix 默认归一把响度压半
        fc += (f";[{voice_idx}:a]highpass=f=80,{stereo48},"
               f"loudnorm=I=-14:TP=-1.5:LRA=11,asplit=2[orig][key];"
               f"[{bgm_idx}:a]{stereo48},volume={spec.bgm_volume},"
               f"afade=t=out:st={fade_out_start}:d=0.5[bgmraw];"
               f"[bgmraw][key]sidechaincompress=threshold=0.02:ratio=8:"
               f"attack=20:release=300[bgm];"
               f"[orig][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
               f"loudnorm=I=-14:TP=-1.5:LRA=11,{stereo48},"
               f"afade=t=out:st={fade_out_start}:d=0.5[a]")
        amap, afilter = "[a]", []
    else:
        amap = "0:a?"
        afilter = ["-af",
                   f"loudnorm=I=-14:TP=-1.5:LRA=11,{stereo48},"
                   f"afade=t=out:st={fade_out_start}:d=0.5"]
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs,
           "-filter_complex", fc, "-map", "[v]", "-map", amap, *afilter,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(spec.crf),
           "-pix_fmt", "yuv420p", "-r", "30",
           "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-ar", "48000",
           "-movflags", "+faststart",
           str(base_out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr[-800:]}")
    packaging_meta = {"packaging": "ffmpeg", "packaging_enabled": False,
                      "base_clip": None, "hyperframes": None,
                      "subtitle_track": [], "packaging_no_black_box": None}
    if spec.use_hyperframes:
        from hyperpack.hyperframes_wrap import build_composition_html, wrap_video
        track = packaging_subtitles(spec)
        # 无黑底盒证据：composition 字幕样式无背景盒、只有描边投影（确定性检查）
        html_doc = build_composition_html(
            title=spec.title, title_accent=spec.title_accent or None,
            subtitles=track, duration=spec.duration_s,
            highlight_at=spec.highlight_at_s if spec.highlight_at_s >= 0 else None,
            style=spec.packaging_style)
        sub_css = html_doc.split(".sub{", 1)[1].split("}", 1)[0]
        no_black_box = "background" not in sub_css and "text-shadow" in sub_css
        try:
            evidence = wrap_video(
                base_out, out, title=spec.title, subtitles=track,
                title_accent=spec.title_accent or None,
                highlight_at=spec.highlight_at_s if spec.highlight_at_s >= 0 else None,
                style=spec.packaging_style, duration=spec.duration_s)
        except Exception as exc:
            # 失败明确报错，未包装底片保留在 base_out，不静默降级冒充
            raise RuntimeError(
                f"HyperFrames 包装失败，未包装底片保留在 {base_out}，"
                f"不静默降级: {exc}") from exc
        packaging_meta = {"packaging": "hyperframes", "packaging_enabled": True,
                          "base_clip": str(base_out), "hyperframes": evidence,
                          "subtitle_track": track,
                          "packaging_no_black_box": no_black_box,
                          "packaging_style": spec.packaging_style,
                          "title_accent": spec.title_accent}
    # 高光决策记录落盘（production.method 为实际定秒方法）；开关
    # 关闭不落日志。落盘失败只记 log_error，不阻断成片交付。
    if _shadow_should_log and shadow_meta is not None:
        from editing.highlight_shadow import append_shadow_log
        try:
            shadow_meta["log_path"] = append_shadow_log(
                shadow_meta, spec.highlight_shadow_log or None)
        except Exception as exc:
            shadow_meta["log_error"] = f"{type(exc).__name__}: {exc}"
    if shadow_meta is None:
        shadow_meta = {"enabled": _highlight_v4_on(spec),
                       "shadow": {"status": "manual_override"},
                       "production": {"method": "manual",
                                      "at_s": spec.highlight_at_s},
                       "dual": {"agreement": "unknown",
                                "abstain_signal": None},
                       "diff": {"delta_s": None, "same_peak": None}}
    return {"clip": str(out), "template": spec.template, "reframe": mode,
            "face_track": face_track_meta, "focus_x": spec.focus_x,
            **packaging_meta, "highlight_shadow": shadow_meta,
            "highlight_decision": highlight_decision,
            "duration_s": spec.duration_s, "source": src,
            "start_s": spec.start_s, "title": spec.title,
            "kicker": spec.kicker, "caption": spec.caption, "bgm_path": spec.bgm_path,
            "bgm_title": spec.bgm_title, "bgm_beat_s": spec.bgm_beat_s,
            "audio_clean": audio_clean_meta,
            "color_grade": color_grade_meta,
            "quality_golden": {"enabled": bool(
                spec.quality_golden_enabled)},
            "voice_onsets": list(spec.voice_onsets or []),
            "subtitle_alignment": _subtitle_alignment_meta(spec),
            "audio_clean_enabled": spec.audio_clean_enabled,
            "audio_sample_rate": 48000, "audio_channels": 2,
            "highlight_at_s": spec.highlight_at_s,
            "highlight_text": spec.highlight_text,
            "crop_bottom_ratio": spec.crop_bottom_ratio,
            "hook_type": spec.hook_type,
            "title_style": spec.title_style or TEMPLATES[spec.template]["title_style"],
            "source_identifier_checked": spec.source_identifier_checked,
            "subtitle_sync_checked": spec.subtitle_sync_checked,
            "bgm_mood_match": spec.bgm_mood_match,
            "decorative_border_checked": spec.decorative_border_checked,
            "bgm_single_track_checked": spec.bgm_single_track_checked,
            "internal_iterations": spec.internal_iterations,
            "ai_watermark_checked": spec.ai_watermark_checked,
            "title_variants": spec.title_variants,
            "title_variant_styles": spec.title_variant_styles,
            "tags": spec.tags,
            "subtitle_text": spec.subtitle_text or " ".join(
                str(s.get("text", "")).replace("**", "")
                for s in spec.subtitles),
            "pinned_comment": spec.pinned_comment,
            "preflight": spec.preflight or None,
            "template_params": TEMPLATES[spec.template],
            "subtitles": len(spec.subtitles)}
