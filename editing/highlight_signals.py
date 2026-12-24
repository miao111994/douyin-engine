"""高光落点峰值组装（2026-12-24 A轨补位）。

为 highlight_production.decide_highlight 的 peak_times_s 供数：
把现有信号（highlight_shadow.extract_signals 的输出结构）里的
笑声 onset 与 RMS 序列组装成峰值时间列表，供 ±1.5s 落点吸附。

字段口径（出处见各函数 docstring）：
- signals["rms"]: [[t_s, rms], ...]，0.5s 桶中心点
  （highlight_shadow.extract_signals）；
- signals["extra_laugh_onsets"]: [(t_s, peak_score), ...]
  YAMNet 笑声 onset（editing/laughter.laughter_onsets），
  不是纯时间列表，须取每对的 t；
- 句界不在本模块重复实现：用
  highlight_production.sentence_boundaries_from_segments(segments)，
  segments 为 [{start, end, text}]（transcribe 统一格式）。

缺字段/None 一律容错返回已有部分，不伪造峰值。
"""


def _clean_series(series):
    """[[t, v], ...] -> [(t, v)] 按 t 排序；非法项跳过。"""
    pts = []
    for item in series or []:
        try:
            t, v = item[0], item[1]
            if t is None or v is None:
                continue
            pts.append((float(t), float(v)))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    pts.sort(key=lambda p: p[0])
    return pts


def rms_peak_times(rms_series, *, min_prominence_ratio=0.5,
                   min_distance_s=2.0):
    """RMS 序列 -> 局部峰值时间列表（秒，升序）。

    口径对齐现有 B1/B0，不自创：
    - 突出度 = 值 - 全片中位数（highlight.score_highlights 的
      prominence 与 highlight_v2._percentile_prominence 同口径：
      音乐全程响时原始 RMS 处处接近峰值，须减中位数）；
    - 突出度按最大值归一（highlight._norm_series 的 0..1 口径），
      局部峰值须 >= min_prominence_ratio（默认 0.5，即突出度
      至少为全片最大突出度的一半）；
    - 峰间隔贪心去重：按突出度降序保留、间隔 < min_distance_s
      的弱峰丢弃（同 highlight_v2.baseline_rms_peak 的选峰方式；
      间隔默认 2.0s 与 laughter.laughter_onsets 的 onset 合并
      间隔一致，落点吸附窗为 ±1.5s，间隔再大易漏掉近峰）。

    序列少于 3 点、无正突出度（全平/全零）时返回 []，不伪造。
    平台段（相邻等值）只取首点。
    """
    pts = _clean_series(rms_series)
    if len(pts) < 3:
        return []
    vals = sorted(v for _, v in pts)
    med = vals[len(vals) // 2]
    prom = [(t, max(v - med, 0.0)) for t, v in pts]
    top = max(p for _, p in prom)
    if top <= 0:
        return []
    peaks = []
    for i, (t, p) in enumerate(prom):
        if p / top < min_prominence_ratio:
            continue
        left = prom[i - 1][1] if i > 0 else None
        right = prom[i + 1][1] if i + 1 < len(prom) else None
        # 局部峰：不低于两侧，且至少严格高于一侧（平台取首点；
        # 序列端点只比一侧）
        if left is not None and p < left:
            continue
        if right is not None and p < right:
            continue
        if left is not None and right is not None \
                and p == left and p == right:
            continue
        if left is not None and p == left:
            continue  # 平台非首点
        peaks.append((t, p))
    picked = []
    for t, _p in sorted(peaks, key=lambda x: -x[1]):
        if all(abs(t - q) >= min_distance_s for q in picked):
            picked.append(t)
    return sorted(picked)


def _laugh_onset_times(onsets):
    """[(t, peak), ...] 或 [t, ...] -> [t]；非法项跳过。"""
    out = []
    for item in onsets or []:
        try:
            if isinstance(item, (tuple, list)):
                if not item or item[0] is None:
                    continue
                out.append(float(item[0]))
            elif item is not None:
                out.append(float(item))
        except (TypeError, ValueError):
            continue
    return out


def assemble_peak_times(signals, *, min_prominence_ratio=0.5,
                        min_distance_s=2.0):
    """信号 dict -> 峰值时间列表（笑声 onset + RMS 峰值）。

    signals 为 highlight_shadow.extract_signals 的输出结构
    {rms, frame_diff, laugh_feat, extra_laugh_onsets, errors}，
    只取 rms 与 extra_laugh_onsets 两路（laugh_onsets 为别名键，
    两键都有时合并）。字段缺失/None/信号 dict 本身为 None 时
    返回已有部分（可为空列表），不伪造。

    合并后按 0.01s 精度去重（信号时间本身即 round 到 2 位）、
    升序返回，可直接传给 decide_highlight(peak_times_s=...)。
    """
    signals = signals or {}
    times = _laugh_onset_times(signals.get("extra_laugh_onsets"))
    times += _laugh_onset_times(signals.get("laugh_onsets"))
    times += rms_peak_times(
        signals.get("rms"),
        min_prominence_ratio=min_prominence_ratio,
        min_distance_s=min_distance_s)
    return sorted({round(t, 2) for t in times})
