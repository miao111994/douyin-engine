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
    # 高光 v4 影子运行（2026-12-22 用户拍板）：生产定秒仍 B1
    # （highlight_at_s 不变），v4 单判并行记录影子定秒+双判分歧
    # 弃权信号，日志落盘对照；失败不阻断生产。judge 由 agent 注入，
    # 未注入时落 pending 记录待补判。开关关闭则不跑不落日志。
    highlight_shadow_enabled: bool = True
    highlight_shadow_log: str = ""     # 空=data/highlight_shadow.jsonl
    shadow_judge_a: object = field(default=None, repr=False)
    shadow_judge_b: object = field(default=None, repr=False)
    shadow_desc: str = ""              # desc/标题证据（空=用 title）
    shadow_category: str = ""          # 空=按 template 映射
    shadow_segments: list = field(default_factory=list)  # 成片相对秒分句，空=用 subtitles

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
    grade = "eq=saturation=1.05:contrast=1.03:brightness=0.01,unsharp=5:5:0.4"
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
        fx = min(max(spec.focus_x, 0.0), 1.0)
        fc = (f"[0:v]fps=30,{pre}crop='ih*9/16':ih:'max(0,min(iw-ih*9/16,{fx}*iw-ih*9/32))':0,"
              f"scale={OUT_W}:{OUT_H}:flags=lanczos,{grade}{title}{caption}[v]")
        mode = "crop_9_16_landscape"
    return fc, mode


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
            voice_wav, audio_clean_meta = clean_source_audio(
                src, spec.start_s, spec.duration_s,
                speech_segments=spec.subtitles,
                model_path=spec.audio_clean_model or None,
                alpha=spec.audio_clean_alpha, floor=spec.audio_clean_floor,
                gate_floor=spec.audio_clean_gate_floor,
                cache_dir=cache_dir)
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
    # 高光 v4 影子运行：生产定秒（highlight_at_s）原样不动，影子
    # 并行记录对照；run_shadow 永不抛，开关关闭只记 disabled。
    if spec.highlight_shadow_enabled:
        from editing.highlight_shadow import run_shadow
        shadow_meta = run_shadow(
            duration_s=spec.duration_s,
            segments=spec.shadow_segments or spec.subtitles,
            category=spec.shadow_category or (
                "romantic" if spec.template == "romantic" else "humor"),
            desc=spec.shadow_desc or spec.title or None,
            production_at_s=(spec.highlight_at_s
                             if spec.highlight_at_s >= 0 else None),
            production_text=spec.highlight_text,
            clip_id=out.stem, source=src, template=spec.template,
            judge_a=spec.shadow_judge_a, judge_b=spec.shadow_judge_b,
            media_path=src, media_start_s=spec.start_s,
            log_path=spec.highlight_shadow_log or None)
        shadow_meta["enabled"] = True
    else:
        shadow_meta = {"enabled": False,
                       "shadow": {"status": "disabled"},
                       "production": {"method": "B1",
                                      "at_s": spec.highlight_at_s},
                       "dual": {"agreement": "unknown",
                                "abstain_signal": None},
                       "diff": {"delta_s": None, "same_peak": None}}
    return {"clip": str(out), "template": spec.template, "reframe": mode,
            **packaging_meta, "highlight_shadow": shadow_meta,
            "duration_s": spec.duration_s, "source": src,
            "start_s": spec.start_s, "title": spec.title,
            "kicker": spec.kicker, "caption": spec.caption, "bgm_path": spec.bgm_path,
            "bgm_title": spec.bgm_title, "bgm_beat_s": spec.bgm_beat_s,
            "audio_clean": audio_clean_meta,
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
