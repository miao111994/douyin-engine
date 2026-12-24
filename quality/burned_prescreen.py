"""烧录文字/贴纸残留自动预筛（2026-12-21 21:05 轮，源门补强）。

教训（cleanpool-2045）：源门 pass 只验规格（裁切/码率/清晰度/fps），
不验烧录；非冷却 pass/conditional 11 条抽帧目检全因烧录标题/字幕/
贴纸淘汰。本模块给源门补一个**预筛**：在抽帧目检之前先算文字状
信号，把疑似源顶到目检队列前面、加密抽帧。

定位（硬规矩）：预筛不是终判。
- suspect（疑似烧录）只意味着强制目检，**不自动淘汰**——彩色直播
  现场（KTV 灯光/白衬衫）会误报，误报成本只是多看一眼。
- no_signal（未检出信号）**不等于干净**，不许据此免目检——小字幕、
  低对比贴纸、采样帧之间闪现的贴纸都可能漏检。
- 接入源门时只把 pass 降为 conditional（须目检），永不单独 reject。

启发式（可解释，纯 ffmpeg + numpy，无新依赖）：
烧录字幕/标题/贴纸的共同形态是「高饱和或近白的填充色 + 锐利描边」，
且在某一横带（标题带/字幕带/贴纸带）内成行聚集。逐帧算：
1. glyph 掩码：(高饱和 | 近白) 且与强边缘相邻的像素——字形填充
   贴着描边，天然大色块内部不贴边、被排除大半。
2. 分区 glyph 密度：顶（2–25%）/中（25–62%）/低（62–97%）三区，
   取各区跨帧中位的最大值（标题在顶、字幕在低、贴纸在中）。
3. 文字带密度：高 8% 滑窗内 glyph 密度最大值的中位——一行字
   在窄带内聚集，场景纹理则摊满全帧。
4. 带内每行 glyph 游程数中位——一行字是许多短游程，
   灯光/衣物是大块少游程。
三信号各自归一化（分母为标定参考值），score 取三者中位，
单信号被场景灌满不至于单独定罪。另报 hit_rate（逐帧分区
glyph 密度 ≥0.006 的帧占比）与 static_glyph（同位置 glyph
在 ≥50% 帧出现的像素占比，静态标题信号）作目检参考，不进 score：
实测逐句字幕换字+镜头移动时 static 接近 0，进 score 会漏检。

标定样本（4 帧/条抽帧 jpg，cleanpool-2045 + audit-1945 已知标注）：
阳性 13 条（烧录贯穿）score 0.77–4.4；竖屏阴性 3 条（732458/
705485/742433）score ≤0.38；横屏阴性 2 条（虎牙 KTV/饭局）
score 0.69/0.95 与弱阳性重叠——横屏彩色现场是已知误报源。
阈值 suspect ≥0.75 / watch ≥0.45 是在同批样本上定的，
样本小、属过拟合标定，须随新标注复校；分档只影响目检优先级，
不影响放行/淘汰，所以阈值偏松（宁可误报进目检，不可漏检当干净）。
mp4 全片 12 帧复验（半独立于标定帧）：阳性 13/13 suspect
（score 1.03–7.59），竖屏阴性 3/3 no_signal（≤0.34），
横屏阴性 1 suspect 误报（KTV 0.87）+1 no_signal。
详见 hidden_files/burned-prescreen-2105.md。

采样：全片模式 12 个稀疏 seek 点（(i+0.5)/12 处各取 1 帧），
长边缩到 640（竖屏 360x640、横屏 640x360，对称采样）；
选段模式（start/duration）只在选段窗内均布取帧，判定的是
「这段能不能剪」而不是全片。贴纸每 6–10 秒闪一枚的源
（如 753803）稀疏采样可能只逮到部分帧，hit_rate 低不等于无贴纸。

取帧路径（2026-12-24 目标机基准，data/benchmarks/
2026-12-24-p2-task6.md）：窗 ≤30s 用单 ffmpeg 进程连续解码
+ select 取每采样点后第一帧（24.7s 高码率选段中位 4.10s，
稀疏 12 次 seek 为 8.04s；长源 30s 窗 3.10s vs 3.89s），
逐帧 hash 与稀疏路径一致、tier/score 不变；60s 窗 select
已反慢（5.15s vs 3.88s），长窗/全片保留稀疏 seek。
select 帧数不足（如窗近片尾）回退稀疏路径，不降采样口径。
"""
import subprocess
from pathlib import Path

import numpy as np

# 归一化参考值（标定见模块 docstring；改阈值须附新标注样本证据）
REF_ZONE_GLYPH = 0.006    # 分区 glyph 密度中位最大值
REF_BAND = 0.030          # 8% 文字带 glyph 密度中位
REF_RUNS = 4.0            # 带内每行 glyph 游程数中位
SUSPECT_SCORE = 0.75
WATCH_SCORE = 0.45
HIT_GLYPH = 0.006         # 逐帧命中线（与 REF_ZONE_GLYPH 同值）
ZONES = {"top": (0.02, 0.25), "mid": (0.25, 0.62), "low": (0.62, 0.97)}
EDGE_THRESH = 70.0        # 灰度梯度（|gx|+|gy|）强边缘线
MIN_FRAMES = 4            # 少于此帧数不判定，强制目检
SELECT_MAX_WINDOW_S = 30.0  # 单进程 select 取帧的窗上限（基准见 docstring）


def glyph_mask(frame):
    """(高饱和|近白) 且贴强边缘的像素掩码。frame: HxWx3 float。"""
    g = frame.mean(axis=2)
    gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    edge = (gx + gy) > EDGE_THRESH
    mx, mn = frame.max(axis=2), frame.min(axis=2)
    fill = (((mx - mn) > 90) & (mx > 140)) | (mn > 205)
    dil = edge.copy()
    dil[1:, :] |= edge[:-1, :]
    dil[:-1, :] |= edge[1:, :]
    dil[:, 1:] |= edge[:, :-1]
    dil[:, :-1] |= edge[:, 1:]
    return fill & dil


def frame_features(frame):
    """单帧：分区 glyph 密度、文字带密度/位置、带内游程。"""
    h, w = frame.shape[:2]
    glyph = glyph_mask(frame)
    zones = {name: float(glyph[int(h * a):int(h * b)].mean())
             for name, (a, b) in ZONES.items()}
    bh = max(4, int(h * 0.08))
    rows = glyph.mean(axis=1)
    csum = np.concatenate([[0.0], np.cumsum(rows)])
    band = (csum[bh:] - csum[:-bh]) / bh
    bi = int(np.argmax(band)) if len(band) else 0
    sub = glyph[bi:bi + bh]
    runs = 0
    for row in sub:
        d = np.diff(np.concatenate([[0], row.view(np.int8), [0]]))
        runs += int((d == 1).sum())
    cols = np.where(sub.any(axis=0))[0]
    span = float(cols.max() - cols.min()) / w if len(cols) > 1 else 0.0
    return {
        "zones": zones,
        "zone_glyph_max": max(zones.values()),
        "band": float(band[bi]) if len(band) else 0.0,
        "band_center": (bi + bh / 2) / h,
        "runs_per_row": runs / bh,
        "band_span": span,
        "_glyph": glyph,
    }


def evaluate_prescreen(frames):
    """纯函数：帧列表（HxWx3 数组）→ 预筛分档。帧数不足不判定。"""
    frames = [np.asarray(f, dtype=np.float64) for f in frames]
    if len(frames) < MIN_FRAMES:
        return {"tier": "unmeasurable", "score": None,
                "frames": len(frames), "metrics": {},
                "detail": f"采样帧 {len(frames)}<{MIN_FRAMES}，"
                          "预筛不判定，强制抽帧目检"}
    feats = [frame_features(f) for f in frames]
    zone_glyph = max(float(np.median([x["zones"][z] for x in feats]))
                     for z in ZONES)
    worst_zone = max(ZONES, key=lambda z: float(
        np.median([x["zones"][z] for x in feats])))
    band = float(np.median([x["band"] for x in feats]))
    runs = float(np.median([x["runs_per_row"] for x in feats]))
    hit_rate = float(np.mean([x["zone_glyph_max"] >= HIT_GLYPH
                              for x in feats]))
    # 静态 glyph：同位置在 ≥50% 帧出现（静态标题/水印信号，仅参考）
    stack = np.stack([x["_glyph"] for x in feats])
    h = frames[0].shape[0]
    static_glyph = max(
        float((stack[:, int(h * a):int(h * b)].mean(axis=0) >= 0.5).mean())
        for a, b in ZONES.values())
    parts = {"zone_glyph": zone_glyph / REF_ZONE_GLYPH,
             "band": band / REF_BAND,
             "runs": runs / REF_RUNS}
    score = float(np.median(list(parts.values())))
    tier = ("suspect" if score >= SUSPECT_SCORE
            else "watch" if score >= WATCH_SCORE else "no_signal")
    detail = {
        "suspect": "疑似烧录文字/贴纸，强制抽帧目检（预筛不自动淘汰）",
        "watch": "弱文字信号，目检优先并加密抽帧（预筛不自动淘汰）",
        "no_signal": "未检出文字信号（不等于干净，仍须常规抽帧目检）",
    }[tier]
    return {
        "tier": tier, "score": round(score, 3), "frames": len(frames),
        "metrics": {
            "zone_glyph_median_max": round(zone_glyph, 4),
            "worst_zone": worst_zone,
            "band_glyph_median": round(band, 4),
            "band_center_median": round(float(np.median(
                [x["band_center"] for x in feats])), 3),
            "runs_per_row_median": round(runs, 2),
            "hit_rate": round(hit_rate, 2),
            "static_glyph_max": round(static_glyph, 4),
            "score_parts": {k: round(v, 3) for k, v in parts.items()},
        },
        "detail": detail,
    }


def _sample_frames_select(p, start_s, duration_s, n_frames, long_side, size):
    """单进程批量取帧：窗内连续解码，select 取每采样点后第一帧。

    采样点/缩放与稀疏 seek 路径完全一致（基准逐帧 hash 等价）。
    失败/帧数不足返回已取帧（可能为空），由调用方回退稀疏路径。
    """
    times = [duration_s * (i + 0.5) / n_frames for i in range(n_frames)]
    pst = "if(isnan(prev_selected_t),-1,prev_selected_t)"
    cond = "+".join(f"(gte(t,{t:.3f})*lt({pst},{t:.3f}))" for t in times)
    vf = (f"select='{cond}',"
          f"scale='if(gt(iw,ih),{long_side},-2)':"
          f"'if(gt(iw,ih),-2,{long_side})'")
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{start_s:.3f}",
             "-t", f"{duration_s:.3f}", "-i", str(p), "-vf", vf,
             "-fps_mode", "vfr", "-frames:v", str(n_frames),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=120)
    except Exception:
        return []
    if out.returncode != 0:
        return []
    h, w = size
    buf = np.frombuffer(out.stdout, dtype=np.uint8)
    frames = []
    for i in range(n_frames):
        chunk = buf[i * h * w * 3:(i + 1) * h * w * 3]
        if len(chunk) >= h * w * 3:
            frames.append(chunk.reshape(h, w, 3).astype(np.float64))
    return frames


def sample_frames_sparse(path, start_s=0.0, duration_s=None,
                         n_frames=12, long_side=640):
    """稀疏 seek 采样：窗内均布 n_frames 个时间点各取 1 帧。

    duration_s 为空时先 ffprobe 全片时长。返回 (frames, 窗时长)。
    单帧 seek 失败跳过该点（帧数不足由 evaluate_prescreen 兜底）。
    """
    p = Path(path).expanduser()
    from quality.source_gate import probe_source
    probe = probe_source(p)
    if duration_s is None:
        duration_s = (probe["duration_s"] or 0) - start_s
    if not duration_s or duration_s <= 0:
        return [], 0.0
    w0, h0 = probe["width"], probe["height"]
    if w0 > h0:  # 横屏：(h, w) = (按比例高, long_side)
        size = (max(2, round(long_side * h0 / w0 / 2) * 2), long_side)
    else:        # 竖屏：(h, w) = (long_side, 按比例宽)
        size = (long_side, max(2, round(long_side * w0 / h0 / 2) * 2))
    if duration_s <= SELECT_MAX_WINDOW_S:
        frames = _sample_frames_select(
            p, start_s, duration_s, n_frames, long_side, size)
        if len(frames) == n_frames:
            return frames, float(duration_s)
        # 帧数不足回退稀疏 seek，保持采样点/帧数口径不变
    frames = []
    for i in range(n_frames):
        t = start_s + duration_s * (i + 0.5) / n_frames
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(p),
             "-frames:v", "1",
             "-vf", f"scale='if(gt(iw,ih),{long_side},-2)':"
                    f"'if(gt(iw,ih),-2,{long_side})'",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=120)
        buf = np.frombuffer(out.stdout, dtype=np.uint8)
        h, w = size
        if len(buf) >= h * w * 3:
            frames.append(buf[:h * w * 3].reshape(h, w, 3)
                          .astype(np.float64))
    return frames, float(duration_s)


def prescreen_source(path, start_s=0.0, duration_s=None, n_frames=12):
    """源片烧录预筛入口。返回分档 dict（不含放行/淘汰语义）。"""
    p = Path(path).expanduser()
    if not p.exists():
        return {"source": str(p), "tier": "unmeasurable", "score": None,
                "frames": 0, "metrics": {},
                "detail": "源文件不存在，预筛不判定"}
    try:
        frames, window = sample_frames_sparse(
            p, start_s=start_s, duration_s=duration_s, n_frames=n_frames)
    except Exception as exc:
        return {"source": str(p), "tier": "unmeasurable", "score": None,
                "frames": 0, "metrics": {},
                "detail": f"采样失败（{str(exc)[:120]}），强制抽帧目检"}
    result = evaluate_prescreen(frames)
    result["source"] = str(p)
    result["metrics"]["window_start_s"] = start_s
    result["metrics"]["window_duration_s"] = round(window, 1)
    return result
