"""审美监察机器项（2026-12-21 接入质检关）。

来源：hidden_files/aesthetic-skills-research.md 已装三件套
（qc-skill / media-analysis / video-color-grade）的可测信号，
落成本地确定性检查，不依赖外部 skill 运行时：
- 偏色：帧均值 U/V 偏离 128，|Δ|>8 警告（暖黄+品红=土味信号）
- 黄边：四边带黄色像素占比，超阈值 FAIL（装饰色条零容忍）
- 字幕对比度：ASS 样式主色 vs 描边/底色 WCAG <4.5 FAIL
- BorderStyle=3（黑底盒）禁用 FAIL
- 清晰度：灰度拉普拉斯方差中位，过低 FAIL（糊）
- 曝光：亮度均值/p90 过高警告（死白不清亮）
- 迭代防退步：与上一版/对标参考做 VMAF（libvmaf 可用时）或 SSIM，
  明显下降警告。ffmpeg 无 libvmaf 时自动降 SSIM 并注明。
警告（warn）不拦截打包，但必须出现在质检报告里；FAIL 拦截。
"""
import re
import subprocess
from pathlib import Path

import numpy as np

CAST_WARN = 8.0          # |ΔU| 或 |ΔV| 超此警告
YELLOW_BAR_FAIL = 0.25   # 边带黄色像素占比超此 FAIL
CONTRAST_MIN = 4.5       # WCAG AA
CLARITY_FAIL = 60.0      # 拉普拉斯方差中位低于此判糊（360px 宽采样标定）
SSIM_WARN = 0.85
VMAF_WARN = 80.0


def _run(cmd, timeout=300):
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def sample_frames(path, fps=1, width=360, max_frames=30):
    """抽帧为 RGB 数组列表（ffmpeg rawvideo 管道，零临时文件）。"""
    probe = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                  "-show_entries", "stream=width,height", "-of", "csv=p=0",
                  str(path)])
    try:
        w0, h0 = (int(x) for x in probe.stdout.decode().strip().split(","))
    except Exception:
        return []
    h = max(2, round(width * h0 / w0 / 2) * 2)
    out = _run(["ffmpeg", "-v", "error", "-i", str(path),
                "-vf", f"fps={fps},scale={width}:{h}",
                "-frames:v", str(max_frames),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    buf = np.frombuffer(out.stdout, dtype=np.uint8)
    frame_bytes = width * h * 3
    n = len(buf) // frame_bytes
    if n == 0:
        return []
    return [buf[i * frame_bytes:(i + 1) * frame_bytes]
            .reshape(h, width, 3).astype(np.float64) for i in range(n)]


def color_cast(frames):
    """BT.601 近似 U/V 均值偏离 128 的中位 Δ。返回 (dU, dV)。"""
    dus, dvs = [], []
    for f in frames:
        r, g, b = f[..., 0].mean(), f[..., 1].mean(), f[..., 2].mean()
        dus.append(-0.14713 * r - 0.28886 * g + 0.436 * b)
        dvs.append(0.615 * r - 0.51499 * g - 0.10001 * b)
    return float(np.median(dus)), float(np.median(dvs))


def _yellow_mask(f):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (r > 180) & (g > 140) & (b < 110) & ((r - b) > 90)


def yellow_bar_ratio(frames):
    """四边装饰色条占比：边带内「整行/整列近乎全黄」的比例中位。

    按整行判定而非像素占比，避免黄色标题字贴边被误判为色条；
    真色条（drawbox）是整行整列纯色。
    """
    ratios = {"top": [], "bottom": [], "left": [], "right": []}
    for f in frames:
        h, w = f.shape[:2]
        bh, bw = max(2, int(h * 0.02)), max(2, int(w * 0.02))
        m = _yellow_mask(f)
        row_full = m.mean(axis=1) > 0.8
        col_full = m.mean(axis=0) > 0.8
        # 色条是薄带：向内一带即断。整列/整片黄色内容（如测试图
        # 色块、黄衣主体）向内延续，不判色条。
        ratios["top"].append(row_full[:bh].mean()
                             if not row_full[bh:2 * bh].mean() > 0.5 else 0.0)
        ratios["bottom"].append(row_full[-bh:].mean()
                                if not row_full[-2 * bh:-bh].mean() > 0.5 else 0.0)
        ratios["left"].append(col_full[:bw].mean()
                              if not col_full[bw:2 * bw].mean() > 0.5 else 0.0)
        ratios["right"].append(col_full[-bw:].mean()
                               if not col_full[-2 * bw:-bw].mean() > 0.5 else 0.0)
    return {k: float(np.median(v)) for k, v in ratios.items()}


def clarity(frames):
    """灰度拉普拉斯方差中位，越大越清晰。"""
    vals = []
    for f in frames:
        gray = f.mean(axis=2)
        lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
               + gray[1:-1, :-2] + gray[1:-1, 2:])
        vals.append(float(lap.var()))
    return float(np.median(vals)) if vals else 0.0


def exposure(frames):
    ys = [f.mean(axis=2) for f in frames]
    mean = float(np.median([y.mean() for y in ys]))
    p90 = float(np.median([np.percentile(y, 90) for y in ys]))
    return mean, p90


def _rel_luminance(rgb):
    def chan(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (chan(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def wcag_contrast(rgb1, rgb2):
    l1, l2 = sorted((_rel_luminance(rgb1), _rel_luminance(rgb2)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def _ass_colour(value):
    """ASS &HAABBGGRR -> (r,g,b)。"""
    m = re.search(r"&H([0-9A-Fa-f]{8})", value or "")
    if not m:
        return None
    v = m.group(1)
    return int(v[6:8], 16), int(v[4:6], 16), int(v[2:4], 16)


def parse_ass_styles(text):
    styles, fmt = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Format:") and "BorderStyle" in line:
            fmt = [x.strip() for x in line[7:].split(",")]
        elif line.startswith("Style:") and fmt:
            parts = [x.strip() for x in line[6:].split(",")]
            if len(parts) == len(fmt):
                styles.append(dict(zip(fmt, parts)))
    return styles


def ass_checks(ass_path):
    """返回 (borderstyle3_styles, min_contrast, detail)。"""
    text = Path(ass_path).read_text(encoding="utf-8", errors="ignore")
    styles = parse_ass_styles(text)
    banned = [s["Name"] for s in styles if s.get("BorderStyle") == "3"]
    contrasts = []
    for s in styles:
        fg = _ass_colour(s.get("PrimaryColour"))
        bg = _ass_colour(s.get("OutlineColour")) or _ass_colour(s.get("BackColour"))
        if fg and bg:
            contrasts.append((wcag_contrast(fg, bg), s["Name"]))
    if not contrasts:
        return banned, None, "ASS 无可测样式"
    worst, name = min(contrasts)
    return banned, worst, f"最低 {name}={worst:.2f}（{len(contrasts)} 样式）"


def _has_libvmaf():
    out = _run(["ffmpeg", "-hide_banner", "-filters"])
    return b"libvmaf" in out.stdout


def regression_vs_reference(clip, reference):
    """新版 vs 上一版/对标：VMAF 可用用 VMAF，否则 SSIM。返回 (metric, value)。"""
    ref, cur = str(reference), str(clip)
    if _has_libvmaf():
        out = _run(["ffmpeg", "-v", "info", "-i", cur, "-i", ref,
                    "-lavfi", "[0:v][1:v]libvmaf", "-f", "null", "-"])
        m = re.search(rb"VMAF score:\s*([\d.]+)", out.stderr)
        if m:
            return "vmaf", float(m.group(1))
    out = _run(["ffmpeg", "-v", "info", "-i", cur, "-i", ref,
                "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-"])
    m = re.search(rb"All:([\d.]+)", out.stderr)
    if m:
        return "ssim", float(m.group(1))
    return None, None


def aesthetic_checks(path, meta=None):
    """返回 {name: {pass, warn, detail}}，供 gate 并入 checks。"""
    meta = meta or {}
    checks = {}

    def add(name, ok, detail, warn=False):
        checks[name] = {"pass": bool(ok), "warn": bool(warn), "detail": detail}

    frames = sample_frames(path)
    if not frames:
        add("aesthetic_frames", False, "抽帧失败，审美项无法测量")
        return checks

    du, dv = color_cast(frames)
    cast = max(abs(du), abs(dv))
    add("color_cast", True,
        f"ΔU={du:+.1f} ΔV={dv:+.1f}（|Δ|>{CAST_WARN:.0f} 警告，暖黄+品红=土味）",
        warn=cast > CAST_WARN)

    bars = yellow_bar_ratio(frames)
    worst_edge = max(bars, key=bars.get)
    add("no_yellow_bar", bars[worst_edge] <= YELLOW_BAR_FAIL,
        " ".join(f"{k}={v:.2f}" for k, v in bars.items())
        + f"（>{YELLOW_BAR_FAIL} FAIL，装饰色条零容忍）")

    clar = clarity(frames)
    add("clarity", clar >= CLARITY_FAIL,
        f"拉普拉斯方差中位={clar:.0f}（<{CLARITY_FAIL:.0f} 判糊）")

    # 用户2026-12-21:整段画质同一高水准,前段不稳须修,逐段质检。
    segs = segment_clarity(frames)
    seg_min, seg_max = min(segs), max(segs)
    # 逐秒主体区(去标题/字幕带)低清晰帧:中位会掩盖数秒糊段(v11实测),
    # >=2帧警告并报秒数,须抽帧目检主体是否残缺/糊满屏。
    low = [i for i, c in enumerate(frame_mid_clarity(frames))
           if c < CLARITY_FAIL]
    add("segment_clarity_uniform", seg_min >= CLARITY_FAIL,
        "三段清晰度=" + "/".join(f"{s:.0f}" for s in segs)
        + f"（任一段<{CLARITY_FAIL:.0f} FAIL,整段同一高水准）"
        + (f" 主体区低清晰帧@{low}秒须目检" if low else ""),
        warn=(seg_max > 0 and seg_min / seg_max < 0.4) or len(low) >= 2)

    # 用户2026-12-21 v7反馈:下方黑边不可接受,画面满幅填满9:16。
    borders = black_border_ratio(frames)
    worst_b = max(borders, key=borders.get)
    add("no_black_border", borders[worst_b] <= 0.85,
        " ".join(f"{k}={v:.2f}" for k, v in borders.items())
        + "（外缘2%带近黑且纯色占比>0.85 FAIL,禁黑边/延展带）")

    mean, p90 = exposure(frames)
    add("exposure", True, f"亮度均值={mean:.0f} p90={p90:.0f}",
        warn=mean > 200 or p90 > 250)

    block = title_black_block_ratio(frames)
    add("no_title_black_block", block <= 0.25,
        f"标题区连续近黑整行占比={block:.2f}（>0.25 FAIL，黑底块挡内容）")

    wm_hits = ai_watermark_text_hits(meta)
    add("no_ai_watermark",
        meta.get("ai_watermark_checked") is True and not wm_hits,
        f"AI水印抽帧核查={meta.get('ai_watermark_checked')} 文本命中={wm_hits or '无'}"
        "（无核查证据不过，防平台识别AI剪辑限流）")

    ass = meta.get("ass_path") or meta.get("subtitles_ass")
    if not ass:
        sibling = Path(path).with_suffix(".ass")
        ass = str(sibling) if sibling.exists() else None
    if ass and Path(str(ass)).exists():
        banned, worst, detail = ass_checks(ass)
        add("no_borderstyle3", not banned,
            f"BorderStyle=3 黑底盒样式={banned or '无'}")
        add("subtitle_contrast",
            worst is not None and worst >= CONTRAST_MIN,
            f"WCAG 对比度 {detail}（<{CONTRAST_MIN} FAIL）")
    elif meta.get("subtitle_border_style") is not None:
        add("no_borderstyle3", int(meta["subtitle_border_style"]) != 3,
            f"subtitle_border_style={meta['subtitle_border_style']}")
    else:
        add("subtitle_contrast", True, "无 ASS 证据，对比度未测（警告）",
            warn=True)

    ref = meta.get("reference_clip") or meta.get("prev_clip")
    if ref and Path(str(ref)).exists():
        metric, value = regression_vs_reference(path, ref)
        if metric == "vmaf":
            add("iteration_regression", True,
                f"VMAF vs 参考={value:.1f}（<{VMAF_WARN:.0f} 警告防退步）",
                warn=value < VMAF_WARN)
        elif metric == "ssim":
            add("iteration_regression", True,
                f"SSIM vs 参考={value:.3f}（无 libvmaf 降级 SSIM，"
                f"<{SSIM_WARN} 警告防退步）", warn=value < SSIM_WARN)
        else:
            add("iteration_regression", True, "参考对比测量失败（警告）",
                warn=True)
    return checks


def title_black_block_ratio(frames):
    """标题区黑底块：顶部35%内连续近黑整行占比（行黑像素>75%）。
    黑底设计块挡内容零容忍；暗场景整行近黑亦会命中，须换帧/改设计复核。"""
    ratios = []
    for f in frames:
        h = f.shape[0]
        top = f[:max(2, int(h * 0.35))]
        black = (top.max(axis=2) < 28)
        row_full = black.mean(axis=1) > 0.75
        best = cur = 0
        for v in row_full:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        ratios.append(best / max(1, len(row_full)))
    return float(np.median(ratios)) if ratios else 0.0


def segment_clarity(frames):
    """前/中/后三段各自的清晰度中位（逐段质检，防前段糊后段清）。"""
    if not frames:
        return [0.0, 0.0, 0.0]
    n = len(frames)
    bounds = [(0, max(1, n // 3)), (n // 3, max(n // 3 + 1, 2 * n // 3)),
              (2 * n // 3, n)]
    return [clarity(frames[a:b]) if b > a else 0.0 for a, b in bounds]


def frame_mid_clarity(frames):
    """逐帧主体区（纵向20%-80%，避开标题/字幕锐边）拉普拉斯方差。"""
    vals = []
    for f in frames:
        g = f.mean(axis=2)
        mid = g[int(g.shape[0] * 0.2):int(g.shape[0] * 0.8)]
        lap = (-4 * mid[1:-1, 1:-1] + mid[:-2, 1:-1] + mid[2:, 1:-1]
               + mid[1:-1, :-2] + mid[1:-1, 2:])
        vals.append(float(lap.var()))
    return vals


def black_border_ratio(frames):
    """四边外缘2%带「近黑且纯色」像素占比中位。

    黑边/暗渐变延展带是整带纯黑（std极低）；暗场景带内有纹理，
    std高不判。返回 {top,bottom,left,right}。
    """
    ratios = {"top": [], "bottom": [], "left": [], "right": []}
    for f in frames:
        h, w = f.shape[:2]
        bh, bw = max(2, int(h * 0.02)), max(2, int(w * 0.02))
        bands = {"top": f[:bh], "bottom": f[-bh:],
                 "left": f[:, :bw], "right": f[:, -bw:]}
        for k, band in bands.items():
            near_black = float((band.max(axis=2) < 28).mean())
            solid = float(band.std()) < 6.0
            ratios[k].append(near_black if solid else 0.0)
    return {k: float(np.median(v)) for k, v in ratios.items()}


AI_WATERMARK_PATTERNS = ("ai生成", "ai水印", "人工智能生成", "generated by ai",
                         "ai generated", "aigc")


def ai_watermark_text_hits(meta):
    texts = " ".join(str(meta.get(k) or "") for k in
                     ("title", "caption", "subtitle_text", "watermark_text"))
    low = texts.lower().replace(" ", "")
    return [p for p in AI_WATERMARK_PATTERNS if p.replace(" ", "") in low]
