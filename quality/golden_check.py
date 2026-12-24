"""字幕/标题金标质检（2026-12-24 新增，待 gate 集成）。

背景：quality/aesthetic.py 已查偏色/黄边/字幕对比度/BorderStyle
黑底盒/清晰度，但标题撕裂（v5a 假粗合成 + 描边吃字芯）机器 QC
没拦住，靠用户眼抓。本模块补像素级字形检查，阈值用金标集标定
（tests/fixtures/golden/，来源见该目录 SOURCE.md）：

- 正样本：798 v6 成片标题区（t=2s 蓝背景、t=12s 亮白背景）+
  PIL 真粗体渲染（700 粗体/2px 描边/无色底，对齐 hyperpack
  标题 CSS：font-weight:700、-webkit-text-stroke:2px、无色底）。
- 负样本：撕裂字（描边膨胀吃字芯+字芯断裂模拟 v5a）、黄色
  色块底、黑底盒、上下黄边。

核心指标（标题带裁切，1080 宽口径；窄图按宽比缩放侵蚀步数）：
- glyph_ratio 字芯占比：白字+黄强调（#ffd23f）连通域中，
  尺寸像字形的组件面积占比。亮背景/色块/黄边是超宽组件，
  被过滤，不冒充字芯。
- surv2 字芯侵蚀存活率：字芯侵蚀 2px 后剩余比例。真粗体
  笔画宽，存活高；撕裂字字芯被描边吃成细丝，存活近零。
- frag_ratio 碎片占比：小组件（<120px）面积占字芯比例，
  撕裂字断口多，碎片占比高。
- stroke_ratio 描边吃字：字芯外扩 3px 环内近黑像素/字芯面积。
  正常 2px 描边+柔影环内多为背景；描边吃字时黑环厚、字芯细。
- yel_rows55 黄色整行占比：行内黄色（强调色同族）覆盖>55%
  的行比例。强调字只占局部行宽；色块底/黄边整行黄。
- blk_rows 黑整行占比：与 aesthetic.title_black_block_ratio
  同口径（行黑>75%），查黑底盒。
- dom_all 主导量化色占比：整带同一量化色占比。只警告不拦截
  （2026-12-24 监工 FAIL 修复）：均匀背景（纯色/白墙/LED 墙）
  合法标题 dom 实测 0.54~0.90，与色块底无分离度；色块底/
  黑底盒已由 yel_rows55/blk_rows 硬拦，dom 硬拦纯属误拦。

金标实测分离（2026-12-24，7 样本）：
  指标        正样本(3)        撕裂      色块底    黑底盒    黄边
  glyph_ratio 0.109~0.176     0.020     0.012     0.154     0.157
  surv2       0.484~0.616     0.025     0.353     0.592     0.605
  frag_ratio  <=0.011         0.531     0.399     0.012     0.006
  stroke      <=0.464         2.057     1.111     0.556     0.167
  yel_rows55  0               0         0.456     0         0.244
  blk_rows    0               0         0         0.333     0
  dom_all     <=0.289         0.271     0.389     0.552     0.233
阈值取分离带中段并留余量（见下方常数）。注意：glyph_ratio
依赖标题带裁切紧贴标题（default_title_box 按 hyperpack 位置：
top:120px、96px 字号、最多两行）；标题极短（<=4 字）时
glyph_ratio 天然偏低，该项只警告不拦截，surv2/frag 为主判。

小字号标题（2026-12-24 监工 FAIL 修复）：字号减半（46px）
笔画同步变细，固定侵蚀 2px 下合法标题 surv2 实测 0.128、
stroke 0.92~1.00，双双越线误拦。两方案取舍：按实测字高
缩放侵蚀步数不可行——撕裂字字芯碎片 p90 字高仅 28px，
缩放会把侵蚀降到 1 步、surv2 升至 0.246 逃过拦截，缺陷
自己掩盖自己。故选：字芯组件 p90 字高低于规格下限
（92px 字号 p90≈86px 的 65%）时 surv2/stroke 只警告，
frag_ratio 保持硬拦（撕裂 frag=0.531，分离度足够）；
yel/blk 整行指标与字号无关，照常硬拦。

字幕起音对齐：字幕起始 vs 人声起音最近邻偏差。
voice_onsets 来源（现有代码字段）：
- 转写分句 segments[].start / words[].start
  （editing/transcribe.py 统一格式）→ voice_onsets_from_segments
- 信号 RMS 序列 signals["rms"]=[[t,值],...]
  （editing/highlight_shadow.py extract_signals）→ voice_onsets_from_rms
- 笑声 onset signals["extra_laugh_onsets"]=[(t,score),...]
  可直接传入（自动取 t）。

指标退步报警：与金标基线 JSON 比对。基线格式：
{"version":1,"source":"...","metrics":{"clarity":..,"contrast":..,
 "ssim":..,"surv2":..,"glyph_ratio":..}}
build_baseline() 由多样本指标取中位生成，load_baseline() 读取，
compare_to_baseline() 输出报警列表。SSIM/清晰度/对比度阈值复用
quality.aesthetic 常数，不另立口径。

本模块只出检查结果，不改 gate/pipeline；集成方把 golden_checks()
的 {name:{pass,warn,detail}} 并入 gate checks 即可（与
aesthetic_checks 同格式）。
"""
import json
from pathlib import Path

import numpy as np

from quality.aesthetic import CLARITY_FAIL, CONTRAST_MIN, SSIM_WARN

# ---- 标题像素阈值（金标标定，见模块 docstring 分离表）----
GLYPH_RATIO_WARN = 0.04     # 低于此警告（短标题可能天然低）
SURV2_FAIL = 0.20           # 正>=0.484 / 撕裂0.025
FRAG_RATIO_FAIL = 0.20      # 正<=0.011 / 撕裂0.531
STROKE_RATIO_FAIL = 0.90    # 正<=0.464 / 撕裂2.057
YEL_ROWS_FAIL = 0.08        # 正0 / 色块0.456 / 黄边0.244
BLK_ROWS_FAIL = 0.10        # 正0 / 黑底盒0.333
DOM_WARN = 0.45             # 只警告：均匀背景合法标题 dom 0.54~0.90
SPEC_GLYPH_H = 86.0         # 92px 字号字芯组件 p90 字高（1080 宽口径）
SMALL_TITLE_RATIO = 0.65    # p90 字高 < 规格 65% 判小字号，surv2/stroke 只警告

ONSET_TOL_S = 0.25          # 字幕起始与人声起音容差


# ---------- 基础形态学（numpy 移位，不引入 scipy 依赖） ----------
def _erode(mask, iters):
    m = mask
    for _ in range(iters):
        m = (m & np.roll(m, 1, 0) & np.roll(m, -1, 0)
             & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    return m


def _dilate(mask, iters):
    m = mask
    for _ in range(iters):
        m = (m | np.roll(m, 1, 0) | np.roll(m, -1, 0)
             | np.roll(m, 1, 1) | np.roll(m, -1, 1))
    return m


def _components(mask):
    """连通域（4-邻接）行程编码两遍扫描。

    返回 [(area, x0, y0, x1, y1, [(y, xs, xe), ...]), ...]，
    runs 为该组件的水平行程，用于重建掩膜。
    """
    h, w = mask.shape
    parent = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs = []          # (y, xs, xe, label)
    prev = []          # 上一行 runs 的下标
    for y in range(h):
        row = mask[y]
        cur = []
        x = 0
        while x < w:
            if row[x]:
                xs = x
                while x < w and row[x]:
                    x += 1
                label = len(parent)
                parent.append(label)
                runs.append((y, xs, x, label))
                cur.append(len(runs) - 1)
            else:
                x += 1
        for ci in cur:
            _, xs, xe, lab = runs[ci]
            for pi in prev:
                _, pxs, pxe, plab = runs[pi]
                if pxs < xe and xs < pxe:   # 4-邻接：区间重叠
                    union(lab, plab)
        prev = cur
    comps = {}
    for y, xs, xe, lab in runs:
        root = find(lab)
        c = comps.setdefault(root, [0, xs, y, xe, y + 1, []])
        c[0] += xe - xs
        c[1] = min(c[1], xs)
        c[2] = min(c[2], y)
        c[3] = max(c[3], xe)
        c[4] = max(c[4], y + 1)
        c[5].append((y, xs, xe))
    return [tuple(c) for c in comps.values()]


def _core_mask(a):
    """标题字芯：白字 + 黄强调 #ffd23f（hyperpack 标题 CSS）。"""
    r = a[..., 0].astype(int)
    g = a[..., 1].astype(int)
    b = a[..., 2].astype(int)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    white = (r > 195) & (g > 195) & (b > 180) & ((mx - mn) < 45)
    accent = (r > 200) & (g > 155) & (b < 125) & ((r - b) > 110)
    return white | accent


def _yellow_mask(a):
    r = a[..., 0].astype(int)
    g = a[..., 1].astype(int)
    b = a[..., 2].astype(int)
    return (r > 180) & (g > 140) & (b < 110) & ((r - b) > 90)


def default_title_box(shape):
    """hyperpack 标题位置：top:120px、96px 字号、行高1.15、最多两行。

    按帧高比例换算（1920 基准：y 90~360），x 全宽。
    """
    h, w = shape[:2]
    return (0, int(h * 90 / 1920), w, int(h * 360 / 1920))


def _as_array(frame):
    if isinstance(frame, (str, Path)):
        from PIL import Image
        return np.asarray(Image.open(frame).convert("RGB"))
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"frame 须为 HxWx3 数组或图片路径，got {a.shape}")
    return a[..., :3]


def title_metrics(frame, title_box=None):
    """标题带像素指标。frame: HxWx3 数组或图片路径；
    title_box: (x0,y0,x1,y1)，None 用 default_title_box。"""
    a = _as_array(frame)
    if title_box is None:
        title_box = default_title_box(a.shape)
    x0, y0, x1, y1 = (int(v) for v in title_box)
    crop = a[max(0, y0):y1, max(0, x0):x1]
    h, w = crop.shape[:2]
    if h < 8 or w < 8:
        raise ValueError(f"标题带过小: {crop.shape}")
    scale = w / 1080.0
    erode_it = max(1, round(2 * scale))
    ring_it = max(1, round(3 * scale))
    frag_px = max(10, round(120 * scale * scale))

    core = _core_mask(crop)
    glyph = np.zeros_like(core)
    frag_area = 0
    kept = 0
    heights = []
    for area, cx0, cy0, cx1, cy1, runs in _components(core):
        cw, ch = cx1 - cx0, cy1 - cy0
        # 字形组件：宽不过 18% 带宽（色块/黄边/亮背景超宽被滤），
        # 高不过 90% 带高，面积下限滤噪点。
        if cw <= 0.18 * w and ch <= 0.9 * h and area >= max(8, 25 * scale * scale):
            kept += 1
            heights.append(ch)
            if area < frag_px:
                frag_area += area
            for ry, xs, xe in runs:
                glyph[ry, xs:xe] = True
    gn = int(glyph.sum())
    surv = float(_erode(glyph, erode_it).sum() / gn) if gn else 0.0
    ring = _dilate(glyph, ring_it) & ~glyph
    black = crop.max(axis=2) < 45
    stroke = float((ring & black).sum() / gn) if gn else 0.0

    yel = _yellow_mask(crop)
    q = (crop.astype(int) // 32)
    code = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    _, counts = np.unique(code, return_counts=True)
    heights.sort()
    # p90 字高估字号：偏旁部首组件矮，取高分位才接近整字高；
    # 撕裂字碎片 p90 仅 28px（92px 字号），靠它判小字号时
    # surv2/stroke 降警告、frag 仍硬拦，见模块 docstring。
    glyph_h_p90 = heights[min(len(heights) - 1, int(len(heights) * 0.9))] \
        if heights else 0
    return {
        "glyph_ratio": round(gn / crop.shape[0] / crop.shape[1], 4),
        "glyph_components": kept,
        "glyph_h_p90": glyph_h_p90,
        "surv2": round(surv, 4),
        "frag_ratio": round(frag_area / gn, 4) if gn else 1.0,
        "stroke_ratio": round(stroke, 4),
        "yel_rows55": round(float((yel.mean(axis=1) > 0.55).mean()), 4),
        "blk_rows": round(float((black.mean(axis=1) > 0.75).mean()), 4),
        "dom_all": round(float(counts.max() / code.size), 4),
        "title_box": [x0, y0, x1, y1],
    }


def check_title_pixels(frame, title_box=None):
    """标题像素检查。返回 {pass, warn, reasons, metrics, detail}。

    pass=False 为拦截项（撕裂/色块/黑底/黄边）；warn 为警告
    （字芯占比低可能只是短标题、主导色偏高多为均匀背景、
    小字号标题 surv2/stroke 天然越线）。
    """
    m = title_metrics(frame, title_box)
    reasons, warns = [], []
    scale = (m["title_box"][2] - m["title_box"][0]) / 1080.0
    small_title = m["glyph_h_p90"] < SPEC_GLYPH_H * SMALL_TITLE_RATIO * scale
    # 小字号：surv2/stroke 只警告（理由见模块 docstring），
    # frag 与整行指标不降级，撕裂/色块/黑底仍硬拦。
    glyph_sink = warns if small_title else reasons
    small_note = (f"（p90字高{m['glyph_h_p90']}px 低于规格下限，"
                  "小字号只警告）") if small_title else ""
    if m["surv2"] < SURV2_FAIL:
        glyph_sink.append(f"字芯侵蚀存活率 surv2={m['surv2']:.3f}<{SURV2_FAIL}"
                          "（字芯被描边吃成细丝，撕裂字）" + small_note)
    if m["frag_ratio"] > FRAG_RATIO_FAIL:
        reasons.append(f"字芯碎片占比 frag={m['frag_ratio']:.3f}"
                       f">{FRAG_RATIO_FAIL}（笔画断裂）")
    if m["stroke_ratio"] > STROKE_RATIO_FAIL:
        glyph_sink.append(f"描边吃字 stroke_ratio={m['stroke_ratio']:.3f}"
                          f">{STROKE_RATIO_FAIL}（黑环厚字芯细）" + small_note)
    if m["yel_rows55"] > YEL_ROWS_FAIL:
        reasons.append(f"黄色整行占比={m['yel_rows55']:.3f}>{YEL_ROWS_FAIL}"
                       "（色块底/黄边，标题禁色底）")
    if m["blk_rows"] > BLK_ROWS_FAIL:
        reasons.append(f"黑整行占比={m['blk_rows']:.3f}>{BLK_ROWS_FAIL}"
                       "（黑底盒挡内容）")
    if m["dom_all"] > DOM_WARN:
        warns.append(f"主导色占比={m['dom_all']:.3f}>{DOM_WARN}"
                     "（均匀背景或纯色底，只警告，色块/黑底由整行指标拦）")
    if m["glyph_ratio"] < GLYPH_RATIO_WARN:
        warns.append(f"字芯占比={m['glyph_ratio']:.3f}<{GLYPH_RATIO_WARN}"
                     "（短标题可能天然低，结合 surv2 判）")
    detail = (" ".join(f"{k}={m[k]}" for k in
                       ("glyph_ratio", "glyph_h_p90", "surv2", "frag_ratio",
                        "stroke_ratio", "yel_rows55", "blk_rows", "dom_all"))
              + ("；" + "；".join(reasons + warns) if reasons or warns else ""))
    return {"pass": not reasons, "warn": bool(warns) and not reasons,
            "reasons": reasons, "warns": warns, "metrics": m,
            "detail": detail}


# ---------- 字幕起音对齐 ----------
def _onset_times(items):
    """归一化起音列表：float / (t,score) / {start} 三种形态。"""
    out = []
    for it in items or []:
        if isinstance(it, dict):
            t = it.get("start")
        elif isinstance(it, (list, tuple)):
            t = it[0] if it else None
        else:
            t = it
        if t is not None:
            out.append(float(t))
    return sorted(out)


def voice_onsets_from_segments(segments, words=None):
    """转写分句/词级起始即人声起音（transcribe 统一格式）。"""
    src = words if words else segments
    return _onset_times(src)


def voice_onsets_from_rms(rms, *, rise_ratio=2.0, min_gap_s=0.4):
    """RMS 序列 [[t,值],...] 上升沿起音：值较前一桶涨 rise_ratio
    倍且高于全片中位，间隔 min_gap_s 内合并。"""
    pts = [(float(t), float(v)) for t, v in (rms or []) if v is not None]
    if len(pts) < 2:
        return []
    med = float(np.median([v for _, v in pts]))
    out = []
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if v1 > med and v1 >= max(v0 * rise_ratio, 1e-9):
            if not out or t1 - out[-1] >= min_gap_s:
                out.append(t1)
    return out


def check_subtitle_onset(subtitle_times, voice_onsets, tol_s=ONSET_TOL_S):
    """字幕起始 vs 人声起音最近邻偏差。

    subtitle_times: float 列表或 [{start,...}]；voice_onsets 同
    _onset_times 形态。返回 {pass, warn, detail, stats}：
    中位绝对偏差>tol 或容差内占比<0.8 判不通过；无起音数据
    只警告不拦截（测不了不等于对齐）。
    """
    subs = _onset_times(subtitle_times)
    onsets = _onset_times(voice_onsets)
    if not subs:
        return {"pass": True, "warn": True, "stats": {},
                "detail": "无字幕时间，未测起音对齐（警告）"}
    if not onsets:
        return {"pass": True, "warn": True, "stats": {"n_subtitles": len(subs)},
                "detail": "无人声起音数据，未测起音对齐（警告）"}
    arr = np.asarray(onsets)
    deltas = []
    for s in subs:
        i = int(np.searchsorted(arr, s))
        cand = [arr[j] for j in (i - 1, i) if 0 <= j < len(arr)]
        deltas.append(s - min(cand, key=lambda o: abs(s - o)))
    d = np.asarray(deltas)
    stats = {
        "n_subtitles": len(subs),
        "median_delta_s": round(float(np.median(d)), 3),
        "median_abs_s": round(float(np.median(np.abs(d))), 3),
        "p90_abs_s": round(float(np.percentile(np.abs(d), 90)), 3),
        "max_abs_s": round(float(np.abs(d).max()), 3),
        "within_tol_ratio": round(float((np.abs(d) <= tol_s).mean()), 3),
        "tol_s": tol_s,
    }
    ok = stats["median_abs_s"] <= tol_s and stats["within_tol_ratio"] >= 0.8
    return {"pass": ok, "warn": not ok, "stats": stats,
            "detail": (f"字幕{len(subs)}句 起音偏差中位"
                       f"{stats['median_delta_s']:+.2f}s "
                       f"|中位|={stats['median_abs_s']:.2f}s "
                       f"p90={stats['p90_abs_s']:.2f}s "
                       f"容差{tol_s}s内占比={stats['within_tol_ratio']:.2f}"
                       + ("" if ok else "（字幕与人声起音不对齐）"))}


# ---------- 金标基线退步报警 ----------
def build_baseline(metric_dicts, source=""):
    """多样本指标取中位生成基线 dict（可 json 落盘）。"""
    keys = set()
    for m in metric_dicts:
        keys.update(k for k, v in m.items() if isinstance(v, (int, float)))
    metrics = {}
    for k in sorted(keys):
        vals = [m[k] for m in metric_dicts if isinstance(m.get(k), (int, float))]
        if vals:
            metrics[k] = round(float(np.median(vals)), 4)
    return {"version": 1, "source": source, "metrics": metrics}


def load_baseline(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data.get("metrics"), dict):
        raise ValueError(f"基线文件格式错误（缺 metrics）: {path}")
    return data


def compare_to_baseline(current, baseline):
    """当前指标 vs 基线，返回报警列表（空=无退步）。

    规则：clarity 相对降>20% 或低于 CLARITY_FAIL；contrast
    降>0.5 或低于 CONTRAST_MIN；ssim<SSIM_WARN；surv2 降>0.15；
    glyph_ratio 相对降>30%。基线缺的指标不判。
    """
    base = (baseline or {}).get("metrics", {})
    alarms = []

    def rel_drop(key, ratio, label):
        if key in base and key in current and base[key] > 0:
            if current[key] < base[key] * (1 - ratio):
                alarms.append(f"{label}退步 {key}={current[key]}"
                              f" 基线={base[key]}（相对降>{ratio:.0%}）")

    rel_drop("clarity", 0.20, "清晰度")
    rel_drop("glyph_ratio", 0.30, "字芯占比")
    if "clarity" in current and current["clarity"] < CLARITY_FAIL:
        alarms.append(f"清晰度 clarity={current['clarity']}<{CLARITY_FAIL:.0f} 判糊")
    if "contrast" in current:
        if current["contrast"] < CONTRAST_MIN:
            alarms.append(f"对比度 contrast={current['contrast']}"
                          f"<{CONTRAST_MIN} FAIL")
        elif "contrast" in base and current["contrast"] < base["contrast"] - 0.5:
            alarms.append(f"对比度退步 contrast={current['contrast']}"
                          f" 基线={base['contrast']}（降>0.5）")
    if "ssim" in current and current["ssim"] < SSIM_WARN:
        alarms.append(f"SSIM={current['ssim']}<{SSIM_WARN} 迭代退步")
    if "surv2" in base and "surv2" in current \
            and current["surv2"] < base["surv2"] - 0.15:
        alarms.append(f"字芯存活退步 surv2={current['surv2']}"
                      f" 基线={base['surv2']}（降>0.15）")
    return alarms


def golden_checks(frame, title_box=None, subtitles=None, voice_onsets=None,
                  baseline=None, current_metrics=None):
    """gate 兼容汇总：{name:{pass,warn,detail}}，与 aesthetic_checks
    同格式，集成方 checks.update(golden_checks(...)) 即可。"""
    checks = {}
    r = check_title_pixels(frame, title_box)
    checks["title_glyph_pixels"] = {
        "pass": r["pass"], "warn": r["warn"], "detail": r["detail"]}
    if subtitles is not None:
        s = check_subtitle_onset(subtitles, voice_onsets)
        checks["subtitle_onset_align"] = {
            "pass": s["pass"], "warn": s["warn"], "detail": s["detail"]}
    if baseline is not None:
        cur = dict(r["metrics"])
        cur.update(current_metrics or {})
        alarms = compare_to_baseline(cur, baseline)
        checks["golden_regression"] = {
            "pass": True, "warn": bool(alarms),
            "detail": "；".join(alarms) if alarms else "与金标基线无退步"}
    return checks
