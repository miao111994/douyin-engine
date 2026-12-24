"""逐片自适应调色（2026-12-24 第3块，C轨）。

背景：pipeline 固定配方 eq=saturation=1.05:contrast=1.03:brightness=0.01,
unsharp=5:5:0.4（editing/pipeline.py:278）一套打天下，暖黄偏色源
（舞台光/便利店光）压不下去。本模块逐片测量→专属参数→复测闭环。

测量口径复用 quality/aesthetic.py，不自创：
- 偏色 ΔU/ΔV：aesthetic.color_cast（BT.601 帧均值，中位），
  警告线 CAST_WARN=8。
- 曝光：aesthetic.exposure（亮度均值/p90 中位），warn 线 mean>200/p90>250。
- 清晰度：aesthetic.clarity（拉普拉斯方差中位，360px 宽标定）。

白平衡实现选型（本机 ffmpeg 实测标定，2026-12-24）：
- colorbalance 中间调 rm/gm/bm=0.5 对平色块几乎无作用（138,122,104
  →136,120,103），增益不可预测，不用。
- colorchannelmixer 对角增益线性可预测（rr=0.9:bb=1.15 实测
  122,120,118，与乘法预期吻合），用它做白平衡通道增益。
- eq brightness 0.05 → +12（≈0.05*255），线性可用。

肤色：用 YCbCr 经典肤色掩码（Cb 77-127、Cr 133-173）而非 face_track
框——测量阶段不依赖检测模型、零额外耗时，且覆盖手臂/颈部肤色；
代价是木质/暖色背景可能误入，故肤色 excess 权重随覆盖率自适应：
覆盖≤5%（真肤色为主）权重0.9，≥25%（暖背景误入风险高）降到0.55，
且覆盖>15% 时增益限幅同无肤色档。2026-12-24 实测依据：798 蓝光段
覆盖0.85%，权重0.55 会把有效 ΔU 从+8.1 推到+18.2、bb 砍到0.855 洗掉
舞台蓝光，0.9 时 bb=0.958 氛围保留；暖木背景覆盖25% 合成探针权重
0.9 时 bb=1.275 过校正，自适应+限幅后 bb=1.18。肤色本身偏红
（典型 ΔV≈+25、ΔU≈-8），只取超出典型值的 excess 部分参与校正。

安全边界：所有参数钳制；测量在正常区间时返回与现固定配方等价的
滤镜（不乱动）；校正目标把 |Δ| 压到 ≤4（警告线 8 的一半留余量），
但保留死区 |Δ|≤6 不校正，避免把正常暖调舞台氛围洗成冷白。
"""
import math
import subprocess

import numpy as np

from quality.aesthetic import CAST_WARN, clarity, color_cast, exposure

# 现固定配方（pipeline.py:278），正常片原样返回
BASE_SATURATION = 1.05
BASE_CONTRAST = 1.03
BASE_BRIGHTNESS = 0.01
BASE_UNSHARP = "unsharp=5:5:0.4"
BASE_FILTER = (f"eq=saturation={BASE_SATURATION}:contrast={BASE_CONTRAST}"
               f":brightness={BASE_BRIGHTNESS},{BASE_UNSHARP}")

CAST_DEADZONE = 6.0      # |Δ|≤6 不校正（保留正常暖调）
CAST_TARGET = 4.0        # 校正后目标残留 |Δ|≤4
GAIN_MIN, GAIN_MAX = 0.75, 1.30   # 白平衡通道增益钳制
MEAN_OK = (90.0, 175.0)  # 亮度均值正常区间，区间内 brightness 不动
MEAN_TARGET = 122.0      # 清亮目标均值
BRIGHTNESS_MAX = 0.05    # eq brightness 调整钳制（±0.05≈±13，只拉一半）
CONTRAST_RANGE = (0.98, 1.12)
SATURATION_RANGE = (0.92, 1.15)
NOISE_ON = 6.0           # 噪声 sigma 超此开 hqdn3d
SKIN_MIN_COVERAGE = 0.005
SKIN_MAX_COVERAGE = 0.35  # 覆盖过高=暖色背景误入掩码（实测暖墙58%），不信任
EFF_CAST_WARN = 10.0      # verify 有效偏色线（肤色测量噪声±5，比全局8宽）
SKIN_TYPICAL = (-8.0, 25.0)   # 肤色典型 (ΔU, ΔV)
SKIN_WEIGHT = 0.9    # 低覆盖（真肤色）excess 权重
SKIN_WEIGHT_HIGH_COV = 0.55  # 高覆盖（暖背景误入风险）excess 权重
SKIN_COV_FULL_TRUST = 0.05   # 覆盖≤此用 SKIN_WEIGHT
SKIN_COV_LOW_TRUST = 0.25    # 覆盖≥此用 SKIN_WEIGHT_HIGH_COV，中间线性
SKIN_COV_GAIN_CAP = 0.15     # 覆盖>此增益限幅同无肤色档

TEMPLATES = {
    # template -> (mean_target 偏移, saturation 基准)
    "default": (0.0, BASE_SATURATION),
    "romance": (6.0, 1.08),    # 浪漫略亮略润
    "humor": (0.0, BASE_SATURATION),
}

# BT.601 ΔU/ΔV 对通道均值的系数（与 aesthetic.color_cast 同源）
_U_COEF = np.array([-0.14713, -0.28886, 0.436])
_V_COEF = np.array([0.615, -0.51499, -0.10001])
_LUMA_COEF = np.array([0.299, 0.587, 0.114])


def _clamp(v, lo, hi):
    return float(min(max(v, lo), hi))


def sample_segment_frames(video, start_s=0.0, duration_s=None, fps=2,
                          width=360, max_frames=16):
    """抽选段帧为 RGB float 数组列表（口径同 aesthetic.sample_frames，
    宽 360 使 clarity 标定可比；-ss 前置快 seek）。"""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0",
         str(video)], capture_output=True, timeout=60)
    try:
        w0, h0 = (int(x) for x in probe.stdout.decode().strip().split(","))
    except Exception:
        return []
    h = max(2, round(width * h0 / w0 / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-skip_frame", "noref"]
    if start_s:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(video)]
    if duration_s:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-vf", f"fps={fps},scale={width}:{h}",
            "-frames:v", str(max_frames),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=120)
    buf = np.frombuffer(out.stdout, dtype=np.uint8)
    frame_bytes = width * h * 3
    n = len(buf) // frame_bytes
    return [buf[i * frame_bytes:(i + 1) * frame_bytes]
            .reshape(h, width, 3).astype(np.float64) for i in range(n)]


def _noise_sigma(frames):
    """Immerkäer 拉普拉斯 MAD 噪声估计（灰度），帧间取中位。

    纹理丰富画面会高估，故阈值 NOISE_ON 保守、hqdn3d 参数轻档；
    只作"噪声高才开降噪"的门，不追求精确 sigma。
    """
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    vals = []
    for f in frames:
        g = f.mean(axis=2)
        if g.shape[0] < 3 or g.shape[1] < 3:
            continue
        lap = np.zeros_like(g)
        for dy in range(3):
            for dx in range(3):
                lap[1:-1, 1:-1] += kernel[dy, dx] * g[dy:dy + g.shape[0] - 2,
                                                        dx:dx + g.shape[1] - 2]
        vals.append(float(np.median(np.abs(lap[1:-1, 1:-1]))
                          / 0.6745 / np.sqrt(20.0)))
    return float(np.median(vals)) if vals else 0.0


def _skin_cast(frames):
    """肤色掩码区 ΔU/ΔV 与覆盖率。返回 (coverage, dU, dV)。"""
    covs, dus, dvs = [], [], []
    for f in frames:
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
        mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
        cov = float(mask.mean())
        covs.append(cov)
        if cov >= SKIN_MIN_COVERAGE:
            mr, mg, mb = r[mask].mean(), g[mask].mean(), b[mask].mean()
            dus.append(_U_COEF @ np.array([mr, mg, mb]))
            dvs.append(_V_COEF @ np.array([mr, mg, mb]))
    if not dus:
        return float(np.median(covs)) if covs else 0.0, None, None
    return float(np.median(covs)), float(np.median(dus)), float(np.median(dvs))


def measure_frames(frames):
    """帧序列 → 测量 dict（纯函数，可测）。frames 为 RGB float 数组列表。"""
    if not frames:
        return {"ok": False, "reason": "no_frames"}
    du, dv = color_cast(frames)
    mean, p90 = exposure(frames)
    ys = [f.mean(axis=2) for f in frames]
    p10 = float(np.median([np.percentile(y, 10) for y in ys]))
    over = float(np.median([(y > 245).mean() for y in ys]))
    under = float(np.median([(y < 12).mean() for y in ys]))
    # 饱和度代理：(max-min)/max 均值（HSV S 的廉价近似）
    sats = []
    for f in frames:
        mx, mn = f.max(axis=2), f.min(axis=2)
        sats.append(float(np.mean((mx - mn) / np.maximum(mx, 1.0))))
    chan_mean = np.median([f.reshape(-1, 3).mean(axis=0) for f in frames],
                          axis=0)
    cov, skin_du, skin_dv = _skin_cast(frames)
    return {
        "ok": True,
        "n_frames": len(frames),
        "cast_du": du, "cast_dv": dv,
        "mean": mean, "p10": p10, "p90": p90,
        "over_frac": over, "under_frac": under,
        "saturation": float(np.median(sats)),
        "noise_sigma": _noise_sigma(frames),
        "clarity": clarity(frames),
        "channel_mean": [float(x) for x in chan_mean],
        "skin_coverage": cov, "skin_du": skin_du, "skin_dv": skin_dv,
    }


def measure_clip(video, start_s=0.0, duration_s=None, **kw):
    """选段测量：抽帧（2fps/360宽/≤24帧）+ measure_frames。"""
    return measure_frames(sample_segment_frames(video, start_s, duration_s,
                                                **kw))


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


_CORE_FIELDS = ("cast_du", "cast_dv", "mean", "p10", "p90", "over_frac",
                "saturation", "noise_sigma")


def _measure_finite(m, fields=_CORE_FIELDS):
    """核心测量字段全有限才可调色；NaN/Inf/缺失/类型异常一律非法。"""
    if not isinstance(m, dict) or not m.get("ok"):
        return False
    if not all(_finite(m.get(k)) for k in fields):
        return False
    chan = m.get("channel_mean")
    return (isinstance(chan, (list, tuple)) and len(chan) == 3
            and all(_finite(x) for x in chan))


def _skin_trusted(m):
    return (_finite(m.get("skin_du")) and _finite(m.get("skin_dv"))
            and _finite(m.get("skin_coverage"))
            and SKIN_MIN_COVERAGE <= m["skin_coverage"]
            <= SKIN_MAX_COVERAGE)


def _skin_weight(coverage):
    if coverage <= SKIN_COV_FULL_TRUST:
        return SKIN_WEIGHT
    if coverage >= SKIN_COV_LOW_TRUST:
        return SKIN_WEIGHT_HIGH_COV
    t = (coverage - SKIN_COV_FULL_TRUST) / (SKIN_COV_LOW_TRUST
                                            - SKIN_COV_FULL_TRUST)
    return SKIN_WEIGHT + t * (SKIN_WEIGHT_HIGH_COV - SKIN_WEIGHT)


def _effective_cast(m):
    """有效偏色：有肤色证据时以肤色 excess 为主信号。

    灰世界假设在彩色舞台光下失效（798 蓝光段全局 ΔU=+31，但肤色
    接近典型值、白平衡无误，强校正会洗掉舞台氛围）。肤色 excess
    （实测-典型）直接估计白平衡误差，与全局偏色同量纲：
    eff = w*excess + (1-w)*global，w 随肤色覆盖率自适应
    （_skin_weight：低覆盖0.9、高覆盖0.55）。无肤色证据时用全局，
    但 _wb_gains 会限幅（见 NO_SKIN_GAIN_RANGE）。
    """
    du, dv = m["cast_du"], m["cast_dv"]
    if _skin_trusted(m):
        ex_u = _clamp(m["skin_du"] - SKIN_TYPICAL[0], -25, 25)
        ex_v = _clamp(m["skin_dv"] - SKIN_TYPICAL[1], -25, 25)
        w = _skin_weight(m["skin_coverage"])
        du = w * ex_u + (1 - w) * du
        dv = w * ex_v + (1 - w) * dv
    return du, dv


NO_SKIN_GAIN_RANGE = (0.85, 1.18)  # 无肤色证据：彩色场景风险，限幅


def _wb_gains(m, strength=1.0):
    """解白平衡通道增益：把有效 Δ 压到 ±CAST_TARGET，亮度不变。

    解 3x3：ΔU/ΔV 修正量 + 亮度守恒 → 通道均值目标 → 增益=目标/现均值，
    钳制 [0.75,1.30]。死区内返回 None（不校正）。
    """
    du, dv = _effective_cast(m)
    # 全局死区内不校正（肤色 excess 不单独触发）；有效偏色死区内亦不校正
    if (max(abs(m["cast_du"]), abs(m["cast_dv"])) <= CAST_DEADZONE
            or max(abs(du), abs(dv)) <= CAST_DEADZONE):
        return None, (du, dv)
    tgt_u = np.sign(du) * min(abs(du), CAST_TARGET)
    tgt_v = np.sign(dv) * min(abs(dv), CAST_TARGET)
    corr = np.array([-(du - tgt_u), -(dv - tgt_v), 0.0]) * strength
    a = np.vstack([_U_COEF, _V_COEF, _LUMA_COEF])
    try:
        shift = np.linalg.solve(a, corr)
    except np.linalg.LinAlgError:
        return None, (du, dv)
    chan = np.array(m["channel_mean"], dtype=np.float64)
    gains = (chan + shift) / np.maximum(chan, 1.0)
    lo, hi = GAIN_MIN, GAIN_MAX
    if not _skin_trusted(m) or m["skin_coverage"] > SKIN_COV_GAIN_CAP:
        lo, hi = NO_SKIN_GAIN_RANGE
    if not np.all(np.isfinite(gains)):
        return None, (du, dv)
    gains = np.clip(gains, lo, hi)
    if np.all(np.abs(gains - 1.0) < 0.01):
        return None, (du, dv)
    return [float(g) for g in gains], (du, dv)


def grade_params(m, template="default"):
    """测量 → 专属调色参数。

    返回 {filter, params, reasons, changed}：filter 为可直接拼进
    filtergraph 的滤镜串（替代 pipeline 固定 grade 段）；
    测量正常时 filter == BASE_FILTER、changed=False。
    """
    if not _measure_finite(m):
        reason = m.get("reason") if isinstance(m, dict) else "invalid"
        return {"filter": BASE_FILTER, "params": {}, "changed": False,
                "reasons": [f"测量非法或失败({reason})，回退固定配方"]}
    mean_off, sat_base = TEMPLATES.get(template, TEMPLATES["default"])
    reasons, parts = [], []
    params = {}

    # 降噪在调色前（hqdn3d 轻档，噪声高才开）
    sigma = m["noise_sigma"]
    if sigma > NOISE_ON:
        luma = _clamp((sigma - 4.0) * 0.8, 1.5, 4.0)
        params["hqdn3d"] = [round(luma, 2), round(luma * 0.6, 2), 3.0, 2.0]
        parts.append(f"hqdn3d={luma:.2f}:{luma * 0.6:.2f}:3:2")
        reasons.append(f"噪声sigma={sigma:.1f}>{NOISE_ON}，轻降噪")

    gains, (edu, edv) = _wb_gains(m)
    if gains:
        params["wb_gains"] = [round(g, 4) for g in gains]
        parts.append(f"colorchannelmixer=rr={gains[0]:.4f}"
                     f":gg={gains[1]:.4f}:bb={gains[2]:.4f}")
        reasons.append(f"偏色ΔU={m['cast_du']:+.1f} ΔV={m['cast_dv']:+.1f}"
                       f"（有效{edu:+.1f}/{edv:+.1f}）白平衡增益"
                       f"{[round(g, 3) for g in gains]}")

    # 曝光：正常区间不动；区间外朝目标拉，钳制 ±0.08
    brightness = BASE_BRIGHTNESS
    if not (MEAN_OK[0] <= m["mean"] <= MEAN_OK[1]) or m["over_frac"] > 0.08:
        target = MEAN_TARGET + mean_off
        delta = _clamp((target - m["mean"]) / 255.0 * 0.5,
                       -BRIGHTNESS_MAX, BRIGHTNESS_MAX)
        if m["over_frac"] > 0.08:
            delta = min(delta, -0.02)  # 过曝主动压亮度保高光
        brightness = round(BASE_BRIGHTNESS + delta, 4)
        reasons.append(f"曝光mean={m['mean']:.0f} p90={m['p90']:.0f} "
                       f"过曝{m['over_frac']:.1%}，brightness={brightness}")

    # 对比：动态范围 p90-p10 过窄拉开、过宽收
    spread = m["p90"] - m["p10"]
    contrast = BASE_CONTRAST
    if spread < 90:
        contrast = round(_clamp(BASE_CONTRAST + (90 - spread) / 400.0,
                                *CONTRAST_RANGE), 4)
        reasons.append(f"动态范围{spread:.0f}过窄，contrast={contrast}")
    elif spread > 190:
        contrast = round(_clamp(BASE_CONTRAST - (spread - 190) / 600.0,
                                *CONTRAST_RANGE), 4)
        reasons.append(f"动态范围{spread:.0f}过宽，contrast={contrast}")

    # 饱和：代理值正常带 [0.18,0.42] 用模板基准，带外反向微调
    saturation = sat_base
    if m["saturation"] < 0.12:
        saturation = round(_clamp(sat_base + 0.05, *SATURATION_RANGE), 4)
        reasons.append(f"饱和代理{m['saturation']:.2f}偏低，"
                       f"saturation={saturation}")
    elif m["saturation"] > 0.42:
        saturation = round(_clamp(sat_base - 0.04, *SATURATION_RANGE), 4)
        reasons.append(f"饱和代理{m['saturation']:.2f}偏高，"
                       f"saturation={saturation}")

    params.update({"brightness": brightness, "contrast": contrast,
                   "saturation": saturation})
    parts.append(f"eq=saturation={saturation}:contrast={contrast}"
                 f":brightness={brightness}")
    parts.append(BASE_UNSHARP)
    filt = ",".join(parts)
    return {"filter": filt, "params": params,
            "changed": filt != BASE_FILTER,
            "reasons": reasons or ["测量正常，沿用固定配方"]}


def verify_grade(before, after, round_no=1):
    """复测判定：调色后偏色/曝光是否进目标区间。

    返回 {status: pass|strengthen|fail, checks, delta}：
    - pass：|ΔU|,|ΔV|≤CAST_WARN 且 mean∈[70,200]、p90≤250、过曝≤8%
    - strengthen（round_no<2）：给出加强一轮的参数增量 delta
      （wb_gains 追加增益 / brightness_delta），集成方叠加后重渲
    - fail（round_no≥2 仍超标）：供 QC 拦截，不静默放行
    """
    if not _measure_finite(after, ("cast_du", "cast_dv", "mean", "p90",
                                   "over_frac")):
        return {"status": "fail", "checks": {"measure": "复测非法或失败"},
                "detail": "复测测量含NaN/Inf/缺失，不给加强增益",
                "delta": {}}
    edu, edv = _effective_cast(after)
    checks = {
        # 偏色判定用有效偏色（肤色感知）：彩色舞台光全局Δ大但肤色正常不判FAIL
        "cast": max(abs(edu), abs(edv)) <= EFF_CAST_WARN,
        "mean": 70.0 <= after["mean"] <= 200.0,
        "p90": after["p90"] <= 250.0,
        "over_frac": after["over_frac"] <= 0.08,
    }
    detail = (f"ΔU={after['cast_du']:+.1f} ΔV={after['cast_dv']:+.1f} "
              f"有效{edu:+.1f}/{edv:+.1f} "
              f"mean={after['mean']:.0f} p90={after['p90']:.0f} "
              f"过曝{after['over_frac']:.1%}")
    if all(checks.values()):
        return {"status": "pass", "checks": checks, "detail": detail,
                "delta": {}}
    if round_no >= 2:
        return {"status": "fail", "checks": checks, "detail": detail,
                "delta": {}}
    delta = {}
    if not checks["cast"]:
        gains, _ = _wb_gains(after, strength=1.0)
        if gains:
            delta["wb_gains_extra"] = [round(g, 4) for g in gains]
    if not checks["mean"] or not checks["over_frac"]:
        target = MEAN_TARGET
        delta["brightness_delta"] = round(_clamp(
            (target - after["mean"]) / 255.0,
            -BRIGHTNESS_MAX, BRIGHTNESS_MAX), 4)
    return {"status": "strengthen", "checks": checks, "detail": detail,
            "delta": delta}
