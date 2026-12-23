"""抖音干净高码率原素材下载前预筛（2026-12-21 用户源片规矩）。

下载后最终判定以 quality/source_gate.check_source 为准（9:16 裁切
放大倍数+bpp+裁切窗清晰度，横屏裁切线远严于此处粗筛）；本模块只
负责取源前排序、截断判定与播放量排名，不单独放行素材进剪辑。

原则：画面糊是选源问题，糊源淘汰换素材，不靠后期救；带烧录字幕/
贴纸标题的成片不当素材。播放量只决定排名，不豁免源门——爆款成片
播放再高，烧录/低码率照样淘汰出素材池（只作对标学习）。

分级：
- pass：短边>=1080、总码率>=1.8Mbps、bpp>=0.028，且抽帧目检干净；
- reserve：短边>=720、码率>=1.2Mbps，或规格过但目检未做/存疑；
- reject：短边<720、码率<1.2Mbps、文件截断、或目检见烧录字幕/
  贴纸标题/弹幕满屏/黑边包装。
bpp = 码率 / (宽*高*fps)，fps 缺失按 30 估并标注。
"""
import re

FINISHED_DESC_MARKERS = ("切片", "合集", "字幕版", "搬运", "转载",
                         "名场面合集", "高光合集", "直播切片")
# 标题党/包装词只升风险分，不单独淘汰
PACKAGING_MARKERS = ("名场面", "高光", "封神", "爆笑", "笑死", "必看")


def duration_matches(actual_s, expected_ms, tol_s=2.0, tol_ratio=0.05):
    """下载完整性：实测时长与详情时长比对。截断文件 ffprobe 仍能
    读出分辨率，旧逻辑误报成功并污染缓存（2026-12-21 实测 3 例）。
    expected 缺失时返回 None（无法判定，不冒充通过）。"""
    if actual_s is None or not expected_ms:
        return None
    expected_s = expected_ms / 1000.0
    return abs(actual_s - expected_s) <= max(tol_s, expected_s * tol_ratio)


def size_matches(actual_bytes, tier_bitrate_bps, duration_s,
                 min_ratio=0.5):
    """体积完整性：时长对得上但体积远低于档位码率*时长，同样是
    残片/低档冒充（2026-12-21 实测 7717488630603905957 等）。
    参数缺失返回 None，不冒充通过。"""
    if not actual_bytes or not tier_bitrate_bps or not duration_s:
        return None
    expected = tier_bitrate_bps * duration_s / 8
    return actual_bytes >= expected * min_ratio


def spec_verdict(width, height, bitrate_bps, fps=None):
    """规格/码率分级。返回 dict(verdict, short_side, mbps, bpp, reasons)。"""
    reasons = []
    if not width or not height or not bitrate_bps:
        return {"verdict": "reject", "short_side": None, "mbps": None,
                "bpp": None, "reasons": ["规格/码率缺失，无法判定"]}
    short = min(width, height)
    mbps = bitrate_bps / 1e6
    bpp = bitrate_bps / (width * height * (fps or 30))
    if short < 720:
        reasons.append(f"短边{short}<720，糊源淘汰")
    if mbps < 1.2:
        reasons.append(f"码率{mbps:.2f}Mbps<1.2，糊源淘汰")
    if reasons:
        verdict = "reject"
    elif short >= 1080 and mbps >= 1.8 and bpp >= 0.028:
        verdict = "pass"
        reasons.append(f"短边{short}/码率{mbps:.2f}Mbps/bpp{bpp:.3f} 达标")
    else:
        verdict = "reserve"
        reasons.append(
            f"短边{short}/码率{mbps:.2f}Mbps/bpp{bpp:.3f} 未达高码率线"
            "（短边>=1080且>=1.8Mbps且bpp>=0.028），仅储备")
    return {"verdict": verdict, "short_side": short,
            "mbps": round(mbps, 2), "bpp": round(bpp, 4),
            "fps_assumed": fps is None, "reasons": reasons}


def finished_risk(desc, width, height, duration_s):
    """下载前成片风险预筛（话题发现元数据）：竖屏短时长最像已剪成片
    （烧录字幕概率高），横屏长时长更像原始直播/随拍段。
    只用于排序与决定先取谁，最终干净与否以抽帧目检为准。"""
    score, reasons = 0, []
    text = desc or ""
    for m in FINISHED_DESC_MARKERS:
        if m in text:
            score += 3
            reasons.append(f"描述含「{m}」")
            break
    for m in PACKAGING_MARKERS:
        if m in text:
            score += 1
            reasons.append(f"描述含包装词「{m}」")
            break
    if width and height:
        if height > width:
            score += 2
            reasons.append("竖屏（成片形态）")
        elif width > height:
            score -= 2
            reasons.append("横屏（原始形态倾向）")
    if duration_s is not None:
        if duration_s < 30:
            score += 2
            reasons.append(f"时长{duration_s:.0f}s<30（成片形态）")
        elif duration_s >= 90:
            score -= 2
            reasons.append(f"时长{duration_s:.0f}s>=90（原始段倾向）")
    level = "high" if score >= 4 else "mid" if score >= 1 else "low"
    return {"score": score, "level": level, "reasons": reasons}


def gate_verdict(spec, clean):
    """合并规格与目检：clean True/False/None（未检）。
    目检不干净一票淘汰；未检最高 reserve，不冒充合格。"""
    if clean is False:
        return "reject"
    if spec["verdict"] == "reject":
        return "reject"
    if spec["verdict"] == "pass" and clean is True:
        return "pass"
    return "reserve"


def rank_by_playcount(rows):
    """播放量排名：play_count 缺失（None）排最后且标 rank=None，
    绝不静默当 0 与真实低播放混排。原地加 rank 后返回新列表。"""
    known = sorted((r for r in rows if r.get("play_count")),
                   key=lambda r: -r["play_count"])
    unknown = [r for r in rows if not r.get("play_count")]
    out = []
    for i, r in enumerate(known, 1):
        out.append({**r, "rank": i})
    for r in unknown:
        out.append({**r, "rank": None})
    return out
