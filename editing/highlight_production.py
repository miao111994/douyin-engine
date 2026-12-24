"""高光 v4 转生产定秒（2026-12-24 用户授权）。

背景：v4 盲测 n=60 单判 23/60、中位误差 2.70s，生产 B1
6/60、9.23s。2026-12-22 起 v4 单判影子运行、双判分歧作弃权
信号；2026-12-24 用户授权转生产。本模块只做定秒决策（纯函数），
判读本身复用 highlight_shadow / highlight_v4，不重写判官逻辑；
pipeline 集成由主协调者接线。

决策规则：
- v4 有定秒、未弃权、置信 >= LLM_MIN_CONFIDENCE（沿用 v4
  常数 0.45）、双判无分歧 → 采用 v4，落点在 ±1.5s 内吸附
  最近的笑声/RMS 峰值（无峰值不吸附）；
- v4 无结果 / 弃权 / 置信缺失、非法（非数值/NaN/Inf/越界
  [0,1]）或低于阈值 / onset 非法（非数值/NaN/负数）/ 双判
  分歧 → 回退 B1 并标 low_confidence，不硬定；
- B1 缺失或非法（非数值/NaN/负数）时 at_s=None，调用方须
  自行处置（不伪造定秒）。
"""
import math

from editing.highlight_v4 import LLM_MIN_CONFIDENCE, SAME_PEAK_TOL_S

# 落点峰值吸附窗与双判同峰容差同口径（1.5s）
PEAK_SNAP_WINDOW_S = SAME_PEAK_TOL_S
# 句界吸附只做小幅对齐，避免把高光点拖离峰值
SENTENCE_SNAP_TOL_S = 0.35


def _safe_float(value):
    """安全转有限 float；非数值/NaN/Inf/bool 一律返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _safe_time_s(value):
    """安全转非负有限秒数；非法返回 None（0 秒合法）。"""
    out = _safe_float(value)
    return out if out is not None and out >= 0 else None


def _boundary_times(boundaries):
    """句界列表归一为 float 秒列表。

    接受 float 秒、(start, end) 元组、{"start":..,"end":..}
    分句 dict 三种形态，混排亦可；非法项（非数值/NaN/负数）
    跳过。"""
    out = []
    if not isinstance(boundaries, (list, tuple)):
        return out
    for item in boundaries:
        if isinstance(item, dict):
            values = [item.get("start"), item.get("end")]
        elif isinstance(item, (tuple, list)):
            values = list(item)
        else:
            values = [item]
        for value in values:
            t = _safe_time_s(value)
            if t is not None:
                out.append(t)
    return sorted(set(out))


def snap_to_sentence(t, boundaries, max_shift_s=None):
    """把 t 吸附到最近句界；无句界或超出 max_shift_s 时原样返回。

    供选段起止点对齐句界用（不切半句话）。等距时取较早句界。"""
    t = _safe_time_s(t)
    if t is None:
        return None
    times = _boundary_times(boundaries)
    if not times:
        return t
    nearest = min(times, key=lambda b: (abs(b - t), b))
    max_shift = _safe_time_s(max_shift_s)
    if max_shift is not None and abs(nearest - t) > max_shift:
        return t
    return float(nearest)


def snap_to_peak(t, peak_times_s, window_s=PEAK_SNAP_WINDOW_S):
    """t 在 ±window_s 内吸附最近峰值（笑声/RMS），无峰值不吸附。

    等距时取较早峰值。返回 (吸附后秒, 是否吸附)。"""
    t = _safe_time_s(t)
    if t is None:
        return None, False
    window = _safe_time_s(window_s)
    if window is None:
        return t, False
    if not isinstance(peak_times_s, (list, tuple)):
        peak_times_s = []
    peaks = [p for p in (_safe_time_s(x) for x in peak_times_s)
             if p is not None]
    inside = [p for p in peaks if abs(p - t) <= window]
    if not inside:
        return t, False
    nearest = min(inside, key=lambda p: (abs(p - t), p))
    return float(nearest), True


def decide_highlight(*, v4_onset_s=None, v4_confidence=None,
                     v4_abstain=False, dual_disagreement=False,
                     b1_at_s=None, sentence_boundaries=None,
                     peak_times_s=None,
                     min_confidence=LLM_MIN_CONFIDENCE,
                     peak_snap_window_s=PEAK_SNAP_WINDOW_S):
    """v4 单判转生产定秒决策（纯函数）。

    输入：v4 单判 onset/置信/弃权、双判分歧标志、B1 定秒、
    句界列表、RMS/笑声峰值时间列表。
    输出 dict：{method: "v4"|"b1_fallback", at_s, confidence,
    reason, low_confidence}，另带审计字段 onset_s（吸附前 v4
    原始定秒）与 peak_snapped。"""
    onset_s = _safe_time_s(v4_onset_s)
    confidence = _safe_float(v4_confidence)
    b1_s = _safe_time_s(b1_at_s)
    threshold = _safe_float(min_confidence)
    if threshold is None or not 0 <= threshold <= 1:
        threshold = LLM_MIN_CONFIDENCE

    def fallback(reason):
        return {
            "method": "b1_fallback",
            "at_s": b1_s,
            "confidence": confidence,
            "reason": reason,
            "low_confidence": True,
            "onset_s": onset_s,
            "peak_snapped": False,
        }

    if v4_onset_s is None:
        return fallback("v4_missing")
    if onset_s is None:
        return fallback("v4_onset_invalid")
    if v4_abstain:
        return fallback("v4_abstain")
    if dual_disagreement:
        return fallback("dual_disagreement")
    if v4_confidence is None:
        return fallback("v4_confidence_missing")
    if confidence is None:
        return fallback("v4_confidence_invalid")
    if not 0 <= confidence <= 1:
        return fallback("v4_confidence_out_of_range")
    if confidence < threshold:
        return fallback("v4_low_confidence")

    at_s, snapped = snap_to_peak(onset_s, peak_times_s,
                                 peak_snap_window_s)
    # 句界只做小幅对齐（<=0.35s），不拖离峰值落点
    at_s = snap_to_sentence(at_s, sentence_boundaries,
                            max_shift_s=SENTENCE_SNAP_TOL_S)
    return {
        "method": "v4",
        "at_s": float(at_s),
        "confidence": confidence,
        "reason": "v4_adopted_peak_snapped" if snapped else "v4_adopted",
        "low_confidence": False,
        "onset_s": onset_s,
        "peak_snapped": snapped,
    }


def sentence_boundaries_from_segments(segments):
    """分句 [{start,end,text}] -> 句界秒列表（start+end 去重排序）。"""
    return _boundary_times(segments)


def decide_from_shadow_record(record, *, sentence_boundaries=None,
                              peak_times_s=None,
                              min_confidence=LLM_MIN_CONFIDENCE):
    """从 highlight_shadow 记录结构取字段做生产决策。

    字段对齐影子记录：shadow.at_s / shadow.confidence /
    shadow.abstain / shadow.status，dual.agreement /
    dual.abstain_signal，production.at_s（B1）。
    pending/error/no_candidates 等非 ok 状态一律回退 B1。"""
    if not isinstance(record, dict):
        record = {}
    shadow = record.get("shadow")
    dual = record.get("dual")
    production = record.get("production")
    shadow = shadow if isinstance(shadow, dict) else {}
    dual = dual if isinstance(dual, dict) else {}
    production = production if isinstance(production, dict) else {}
    status = shadow.get("status")
    disagreement = bool(
        dual.get("abstain_signal")
        or dual.get("agreement") == "disagree")
    return decide_highlight(
        v4_onset_s=shadow.get("at_s")
        if status in ("ok", "abstain") else None,
        v4_confidence=shadow.get("confidence"),
        v4_abstain=bool(shadow.get("abstain")) or status == "abstain",
        dual_disagreement=disagreement,
        b1_at_s=production.get("at_s"),
        sentence_boundaries=sentence_boundaries,
        peak_times_s=peak_times_s,
        min_confidence=min_confidence,
    )
