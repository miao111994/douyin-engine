"""高光识别五信号（2026-12-21 拆解报告落模板）。

用户驳回反馈：高光点即看点的捕捉判断弱、很致命。拆解 8 条爆火原片
得五信号（按优先级）：转写疑问/感叹/重复词、音量峰值段、笑声/停顿、
表情变化帧差、弹幕密度峰值。本模块把五信号做成可测的纯函数评分：
每信号先归一化到 0-1，再加权求和；缺失信号不计分也不当 0 惩罚
（权重按在场信号重归一），并在结果里标明用了哪几路、缺哪几路，
避免把「没数据」伪装成「没高光」。

高光位置偏好：拆解规律为高光落在成片 40%-80% 区间（包袱/情绪峰值），
区间外按距离衰减；前 3 秒是钩子区，不作高光（钩子另行检查）。
"""
import math
import re
from collections import Counter

# 权重按拆解优先级：转写标记最可靠，弹幕最易缺失故权重最低。
WEIGHTS = {
    "transcript": 0.34,   # 疑问/感叹/重复词/金句标记
    "audio_peak": 0.24,   # 音量 RMS 峰值段
    "laughter_pause": 0.18,  # 笑声词 + 包袱前停顿
    "frame_diff": 0.14,   # 表情变化/镜头帧差
    "danmaku": 0.10,      # 弹幕密度峰值
}

_PUNCH_RE = re.compile(r"[！？!?]|哈哈|笑死|真的|记住|我跟你说|离谱|绝了|天哪|居然|没想到")
_LAUGH_RE = re.compile(r"哈哈+|呵呵|笑死|笑疯|绷不住")


def _norm_series(points):
    """[(t, v)] -> {round(t,1): 0..1}，按最大值归一；空/全零返回 {}。"""
    if not points:
        return {}
    vals = [max(float(v), 0.0) for _, v in points]
    top = max(vals) if vals else 0.0
    if top <= 0:
        return {}
    return {round(float(t), 1): max(float(v), 0.0) / top
            for t, v in points}


def transcript_signal(segments):
    """转写段 -> [(中心秒, 分)]：疑问/感叹/笑点词 + 重复词 chant。"""
    out = []
    for seg in segments or []:
        text = str(seg.get("text", ""))
        if not text:
            continue
        score = len(_PUNCH_RE.findall(text)) * 1.0
        # 重复词 chant（拆解 D：「走走走走走」字幕即鼓点）
        words = [w for w in re.findall(r"[\u4e00-\u9fff]{1,3}", text)]
        repeats = sum(c - 1 for c in Counter(words).values() if c >= 3)
        score += repeats * 0.8
        # 同字连写（走走走）同样是 chant
        score += sum(len(m.group(0)) - 2 for m in re.finditer(r"(.)\1{2,}", text)) * 0.5
        if score > 0:
            mid = (float(seg["start"]) + float(seg["end"])) / 2
            out.append((mid, score))
    return out


def laughter_pause_signal(segments):
    """笑声词落点 + 长停顿后的首句（包袱常在停顿后落）。"""
    out = []
    segs = [s for s in (segments or []) if str(s.get("text", ""))]
    for i, seg in enumerate(segs):
        text = str(seg["text"])
        if _LAUGH_RE.search(text):
            out.append(((float(seg["start"]) + float(seg["end"])) / 2, 1.0))
        if i > 0:
            gap = float(seg["start"]) - float(segs[i - 1]["end"])
            if gap >= 0.8:  # 停顿后首句，停顿越长权重越高（封顶）
                out.append((float(seg["start"]) + 0.3,
                            min(gap, 2.5) / 2.5))
    return out


def position_factor(t, duration_s):
    """高光位置因子：40%-80% 满分，前 3 秒钩子区压低，尾部衰减。"""
    if duration_s <= 0:
        return 1.0
    if t < 3.0:
        return 0.25
    ratio = t / duration_s
    if 0.40 <= ratio <= 0.80:
        return 1.0
    if ratio < 0.40:
        return 0.55 + 0.45 * (ratio / 0.40)
    return max(0.35, 1.0 - (ratio - 0.80) * 2.5)


def score_highlights(duration_s, segments=None, audio_rms=None,
                     frame_diff=None, danmaku=None, top_n=3,
                     min_gap_s=4.0):
    """五信号融合打分，返回按分排序的高光候选。

    audio_rms / frame_diff / danmaku 为 [(秒, 值)] 序列，缺失传 None。
    每候选含 signals 明细（在场信号的归一分）与 signals_present，
    调用方据此判断证据强度；少于两路信号时 confidence=low。
    """
    def prominence(points):
        # 音乐全程响时原始RMS处处接近峰值,须减中位数看突出度
        pts = list(points or [])
        if len(pts) < 4:
            return pts
        vals = sorted(float(v) for _, v in pts)
        med = vals[len(vals) // 2]
        return [(t, max(float(v) - med, 0.0)) for t, v in pts]
    raw = {
        "transcript": transcript_signal(segments),
        "audio_peak": prominence(audio_rms),
        "laughter_pause": laughter_pause_signal(segments),
        "frame_diff": prominence(frame_diff),
        "danmaku": list(danmaku or []),
    }
    normed = {k: _norm_series(v) for k, v in raw.items()}
    present = [k for k, v in normed.items() if v]
    if not present or duration_s <= 0:
        return {"candidates": [], "signals_present": present,
                "confidence": "none",
                "note": "无可用信号，不编造高光点"}
    weight_sum = sum(WEIGHTS[k] for k in present)
    # 候选时刻：各信号落点并集，按 0.5s 网格吸附后逐点评分，
    # 邻域 ±1s 取信号最大值（信号落点与真实高光容差）。
    times = sorted({round(t * 2) / 2 for v in raw.values() for t, _ in v
                    if 0 <= t <= duration_s})
    scored = []
    for t in times:
        detail = {}
        total = 0.0
        for k in present:
            near = [v for tt, v in normed[k].items() if abs(tt - t) <= 1.0]
            detail[k] = round(max(near), 3) if near else 0.0
            total += WEIGHTS[k] / weight_sum * detail[k]
        total *= position_factor(t, duration_s)
        scored.append({"at_s": t, "score": round(total, 4),
                       "signals": detail,
                       "position_ratio": round(t / duration_s, 3)})
    scored.sort(key=lambda c: -c["score"])
    picked = []
    for cand in scored:
        if all(abs(cand["at_s"] - p["at_s"]) >= min_gap_s for p in picked):
            picked.append(cand)
        if len(picked) >= top_n:
            break
    return {"candidates": picked, "signals_present": present,
            "signals_missing": [k for k in WEIGHTS if k not in present],
            "confidence": "high" if len(present) >= 4 else
                          "medium" if len(present) >= 2 else "low"}


def audio_rms_series(path, bucket_s=0.5):
    """ffmpeg 提单声道 PCM -> [(秒, RMS)]。本地计算，不发网络请求。"""
    import subprocess
    import tempfile
    import wave
    from pathlib import Path
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn",
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav_path],
            check=True, capture_output=True, timeout=300)
        with wave.open(wav_path) as w:
            rate, frames = w.getframerate(), w.readframes(w.getnframes())
        import struct
        samples = struct.unpack(f"<{len(frames) // 2}h", frames)
        step = max(int(rate * bucket_s), 1)
        out = []
        for i in range(0, len(samples), step):
            chunk = samples[i:i + step]
            if not chunk:
                continue
            rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
            out.append((round(i / rate + bucket_s / 2, 2), round(rms, 1)))
        return out
    finally:
        Path(wav_path).unlink(missing_ok=True)


def frame_diff_series(path, fps=2):
    """ffmpeg scene 分数 -> [(秒, 帧差分)]，作表情/镜头变化代理信号。"""
    import subprocess
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(path),
         "-vf", f"fps={fps},select='gte(scene,0)',"
                "metadata=print:key=lavfi.scene_score",
         "-an", "-f", "null", "-"],
        capture_output=True, text=True, timeout=600)
    out, cur_t = [], None
    for line in proc.stderr.splitlines():
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            cur_t = float(m.group(1))
        m = re.search(r"lavfi\.scene_score=([\d.]+)", line)
        if m and cur_t is not None:
            out.append((round(cur_t, 2), round(float(m.group(1)), 4)))
    return out
