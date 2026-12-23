"""源片质量门（选源前置质检，2026-12-21 源片规矩落地）。

教训案例：1920x1080 / H.264 / 30fps / 2.64Mbps 的虎牙横屏源，
真 9:16 主体裁切只剩 608x1080（保留面积 31.7%），再放大 1.78x
到 1080x1920，成片糊。旧门槛 ``editing.pipeline.source_framing_ok``
只看分辨率（横屏>=1080p 放行），这个源会被放行——分辨率达标
不等于裁切后达标，码率与放大倍数必须一起算。

门槛（v1，单负例标定，须随标注样本复校）：
- 裁切分辨率：9:16 裁切宽 <540px（放大>2.0x）FAIL；
  540-719px（放大 1.5-2.0x，含 1080p 横屏的 608px）警告，
  须靠码率+清晰度双证据补偿；>=720px（放大<=1.5x）过。
- 码率：不用绝对 Mbps 一刀切（竖屏原生与横屏裁切不可同线），
  用归一化 bits/pixel：bpp = 码率/(宽*高*30*sqrt(fps/30))，
  再按编码效率折 H.264 等效（HEVC 0.65 / VP9 0.70 / AV1 0.55）。
  FAIL 线 = 0.016*放大倍数^2，警告线 = 0.024*放大倍数^2。
  教训源：bpp=0.0425，放大1.78 的 FAIL 线=0.0507 → FAIL。
  换算成 1080p30 横屏 H.264：FAIL <3.16Mbps，警告 <4.74Mbps，
  >=4.74Mbps 才算码率干净过。竖屏 1080x1920 原生（放大1.0）：
  FAIL <1.00Mbps，警告 <1.49Mbps（抖音原生压缩源多落警告带，
  靠清晰度实测决定去留，不因码率单独误杀对标级素材）。
- 清晰度：在**裁切窗内**抽帧、缩到 360px 宽采样（与成片审美
  质检同标尺，见 aesthetic.py / aesthetic-calibration.md），
  拉普拉斯方差中位 <100 或任一三段中位 <60 FAIL（真糊）；
  中位 <200 或三段最低 <100 警告（对标氛围片 114-155 落此带，
  警告不误杀）。未测清晰度 = 无证据，只能条件放行、不得干净过。
  注意清晰度会被直播弹幕/贴字/水印的锐边灌满：教训源实测中位
  高达 1960，单靠清晰度会高分放行糊源——所以码率 FAIL 不许被
  清晰度救回，两项必须独立过线。
- 帧率：<20fps FAIL，20-24 警告，>=24 过。fps 取
  avg_frame_rate（r_frame_rate 有 90000/1 这类容器假值）。
- 码率真实性：流标称码率与 文件大小*8/时长 交叉核对，取小者
  为有效码率；标称/实际 >2 倍判疑似截断或标称虚高 FAIL
  （素材池实测有 duration=510s 却只有 1.4MB 的截断文件，
  只信标称码率会把残片当高清源）。
- 补偿规则：放大>1.5x 时，码率与清晰度**双警告 = FAIL**
  （放大镜下两项都勉强，糊是必然）；一项干净过、一项警告
  = 条件放行，须抽帧目检后才可送确认。

判定三档：pass（干净过）/ conditional（条件放行：可剪，
但须目检证据，不得直接送确认包）/ reject（淘汰换素材，
不许靠调色/锐化/超分硬救后冒充达标；超分救回须复测本门）。
"""
import json
import math
import subprocess
from pathlib import Path

OUT_W, OUT_H = 1080, 1920
CROP_W_FAIL = 540          # 放大 >2.0x
CROP_W_WARN = 720          # 放大 >1.5x
BPP_FAIL_COEF = 0.016      # FAIL 线 = coef * upscale^2
BPP_WARN_COEF = 0.024      # 警告线 = coef * upscale^2
CLARITY_FAIL = 100.0       # 裁切窗清晰度中位（360px 采样）
CLARITY_WARN = 200.0
CLARITY_SEG_FAIL = 60.0    # 三段中位最低
CLARITY_SEG_WARN = 100.0
FPS_FAIL = 20.0
FPS_WARN = 24.0
CODEC_EFFICIENCY = {       # 相对 H.264 的码率需求系数（越小越省码率）
    "h264": 1.0, "hevc": 0.65, "h265": 0.65,
    "vp9": 0.70, "av1": 0.55, "mpeg4": 1.30,
}


def crop_geometry(width, height, crop_bottom_ratio=0.0):
    """9:16 主体裁切几何（与 pipeline.build_filter 同口径）。

    crop_bottom_ratio 先裁底部烧录字幕带，有效高度变小、
    裁切宽随之变窄、放大倍数变大——去字幕带是有画质代价的，
    必须计入门槛而不是剪完才发现更糊。
    """
    r = min(max(float(crop_bottom_ratio or 0.0), 0.0), 0.2)
    h_eff = int(height * (1 - r) / 2) * 2 if r > 0 else int(height)
    crop_w = min(float(width), h_eff * 9 / 16)
    crop_h = crop_w * 16 / 9
    return {
        "crop_w": round(crop_w), "crop_h": round(crop_h),
        "h_eff": h_eff,
        "upscale": OUT_W / crop_w if crop_w else float("inf"),
        "retained_fraction": (crop_w * crop_h) / (width * height)
        if width and height else 0.0,
        "route": ("横屏裁切" if width > height else
                  "竖屏原生" if height >= width * 4 / 3 else "方屏裁切"),
    }


def required_bpp(upscale):
    """(FAIL线, 警告线)：放大倍数越大，对源 bpp 要求按平方涨。"""
    u2 = float(upscale) ** 2
    return BPP_FAIL_COEF * u2, BPP_WARN_COEF * u2


def normalized_bpp(bitrate_bps, width, height, fps, codec="h264"):
    """H.264 等效 bpp（30fps 基准，fps 按 sqrt 折算）。

    60fps 源每帧码率天然约减半、但帧间冗余更高，线性除 fps
    会误杀 60fps 源；sqrt 是经验折中，未经标注样本验证。
    """
    if not bitrate_bps or not width or not height or not fps:
        return None
    fps_eff = min(max(float(fps), 1.0), 60.0)
    raw = bitrate_bps / (width * height * 30.0 * math.sqrt(fps_eff / 30.0))
    eff = CODEC_EFFICIENCY.get(str(codec or "h264").lower(), 1.0)
    return raw / eff


def evaluate_source(width, height, bitrate_bps=None, fps=None,
                    codec="h264", clarity_median=None,
                    clarity_segment_min=None, crop_bottom_ratio=0.0,
                    bitrate_mismatch_ratio=None):
    """纯函数判定（可单测）。bitrate_mismatch_ratio=标称/实际码率比。"""
    geo = crop_geometry(width, height, crop_bottom_ratio)
    upscale = geo["upscale"]
    checks = {}

    def add(name, ok, detail, warn=False):
        checks[name] = {"pass": bool(ok), "warn": bool(warn),
                        "detail": detail}

    add("crop_resolution", geo["crop_w"] >= CROP_W_FAIL,
        f"{width}x{height} {geo['route']} 裁切{geo['crop_w']}x{geo['crop_h']}"
        f" 放大{upscale:.2f}x 保留面积{geo['retained_fraction']:.1%}"
        f"（裁切宽<{CROP_W_FAIL} FAIL，<{CROP_W_WARN} 警告）",
        warn=CROP_W_FAIL <= geo["crop_w"] < CROP_W_WARN)

    bpp = normalized_bpp(bitrate_bps, width, height, fps, codec)
    fail_line, warn_line = required_bpp(upscale)
    if bpp is None:
        add("bitrate_bpp", False,
            "码率/fps 缺失，无证据不放行（不许默认达标）")
    else:
        add("bitrate_bpp", bpp >= fail_line,
            f"{codec} {bitrate_bps/1e6:.2f}Mbps {fps:.4g}fps "
            f"H.264等效bpp={bpp:.4f}（放大{upscale:.2f}x 要求"
            f" FAIL<{fail_line:.4f} 警告<{warn_line:.4f}）",
            warn=fail_line <= bpp < warn_line)

    if clarity_median is None:
        add("crop_clarity", True,
            "裁切窗清晰度未测（警告：无证据不得干净过，须抽帧实测）",
            warn=True)
    else:
        seg = clarity_segment_min
        seg_fail = seg is not None and seg < CLARITY_SEG_FAIL
        add("crop_clarity",
            clarity_median >= CLARITY_FAIL and not seg_fail,
            f"裁切窗清晰度中位={clarity_median:.0f}"
            + (f" 三段最低={seg:.0f}" if seg is not None else "")
            + f"（中位<{CLARITY_FAIL:.0f}或三段最低<{CLARITY_SEG_FAIL:.0f} "
              f"FAIL，<{CLARITY_WARN:.0f} 警告，360px采样）",
            warn=clarity_median < CLARITY_WARN
            or (seg is not None and seg < CLARITY_SEG_WARN))

    if not fps:
        add("fps", False, "fps 缺失/异常，无证据不放行")
    else:
        add("fps", fps >= FPS_FAIL,
            f"{fps:.4g}fps（<{FPS_FAIL:g} FAIL，<{FPS_WARN:g} 警告）",
            warn=FPS_FAIL <= fps < FPS_WARN)

    if bitrate_mismatch_ratio is not None:
        add("bitrate_integrity", bitrate_mismatch_ratio <= 2.0,
            f"标称/实际码率比={bitrate_mismatch_ratio:.2f}"
            "（>2 疑似截断/标称虚高 FAIL，>1.25 警告）",
            warn=1.25 < bitrate_mismatch_ratio <= 2.0)

    if str(codec or "").lower() not in CODEC_EFFICIENCY:
        add("codec", True, f"编码{codec} 效率系数未知，按 H.264 估（警告）",
            warn=True)

    # 补偿规则：放大镜下码率与清晰度双警告 = 糊是必然，直接淘汰。
    both_warn = (checks["bitrate_bpp"]["warn"]
                 and checks["crop_clarity"]["warn"])
    if upscale > 1.5 and both_warn and all(
            c["pass"] for c in checks.values()):
        add("upscale_compensation", False,
            f"放大{upscale:.2f}x 且码率/清晰度双警告：无一项干净证据"
            "撑得起放大，淘汰换高码率源或竖屏原生源")

    failed = [k for k, c in checks.items() if not c["pass"]]
    warnings = [k for k, c in checks.items() if c.get("warn")]
    verdict = "reject" if failed else "conditional" if warnings else "pass"
    remediation = []
    if "crop_resolution" in failed:
        remediation.append("换更高分辨率源（横屏>=1440p 裁切宽810px，"
                           "或竖屏宽>=720px），720p横屏裁9:16必糊")
    if "bitrate_bpp" in failed or "upscale_compensation" in failed:
        remediation.append("换高码率版本/竖屏原生源；同素材只有低码率版"
                           "则换素材，不靠锐化/调色硬救")
    if "crop_clarity" in failed:
        remediation.append("源本身糊/柔焦过重，换段落或换素材；"
                           "超分救回须复测本门清晰度")
    if "bitrate_integrity" in failed:
        remediation.append("文件疑似截断，重新取源并核对大小/时长")
    if verdict == "conditional":
        remediation.append("条件放行：剪后抽帧目检主体清晰度，"
                           "目检不过即淘汰，不送确认包")
    return {
        "verdict": verdict,
        "pass": verdict == "pass",
        "acceptable_for_edit": verdict != "reject",
        "checks": checks,
        "failed": failed, "warnings": warnings,
        "metrics": {
            "width": width, "height": height, "codec": codec,
            "fps": round(fps, 2) if fps else fps, "bitrate_mbps": (round(bitrate_bps / 1e6, 3)
                                         if bitrate_bps else None),
            "bpp_h264eq": round(bpp, 4) if bpp is not None else None,
            "bpp_fail_line": round(fail_line, 4),
            "bpp_warn_line": round(warn_line, 4),
            "clarity_median": clarity_median,
            "clarity_segment_min": clarity_segment_min,
            **{k: (round(v, 3) if isinstance(v, float) else v)
               for k, v in geo.items()},
        },
        "remediation": remediation,
    }


def _parse_rate(value):
    try:
        num, den = str(value).split("/")
        rate = float(num) / float(den)
    except Exception:
        return None
    return rate if 0 < rate <= 240 else None


def probe_source(path):
    """ffprobe 源片：分辨率/编码/fps/有效码率（标称与实际取小）。"""
    p = Path(path).expanduser()
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,avg_frame_rate,"
         "r_frame_rate,bit_rate", "-show_entries",
         "format=duration,bit_rate,size", "-of", "json", str(p)],
        capture_output=True, text=True, timeout=120)
    try:
        d = json.loads(out.stdout)
        v = next(s for s in d["streams"] if s["codec_type"] == "video")
    except Exception as exc:
        raise ValueError(f"ffprobe 无视频流（文件损坏/为空）: {exc}") from exc
    fmt = d.get("format") or {}
    duration = float(fmt.get("duration") or 0) or None
    size = int(fmt.get("size") or (p.stat().st_size if p.exists() else 0))
    audio_bps = sum(int(s["bit_rate"]) for s in d["streams"]
                    if s["codec_type"] == "audio" and s.get("bit_rate"))
    nominal = int(v["bit_rate"]) if v.get("bit_rate") else None
    # 实际平均总码率是视频码率的硬上限；标称高于它必有虚高/截断。
    actual_total = size * 8 / duration if duration and size else None
    mismatch = (nominal / actual_total
                if nominal and actual_total else None)
    if nominal and actual_total:
        effective = min(nominal, actual_total)
    elif nominal:
        effective = nominal
    elif actual_total:
        effective = max(actual_total - audio_bps, 0) or None
    else:
        effective = None
    fps = _parse_rate(v.get("avg_frame_rate")) or _parse_rate(
        v.get("r_frame_rate"))
    return {
        "width": int(v["width"]), "height": int(v["height"]),
        "codec": v.get("codec_name") or "unknown", "fps": round(fps, 2) if fps else fps,
        "duration_s": duration, "size_bytes": size,
        "nominal_bitrate_bps": nominal,
        "effective_bitrate_bps": effective,
        "bitrate_mismatch_ratio": mismatch,
    }


def measure_crop_clarity(path, start_s=0.0, duration_s=None, focus_x=0.5,
                         crop_bottom_ratio=0.0, max_frames=30):
    """裁切窗内抽帧测清晰度（与成片 360px 采样同标尺）。

    返回 (中位, 三段最低, 帧数)；测不了返回 (None, None, 0)。
    只测选段窗（start/duration），不拿全片平均掩盖选段糊。
    """
    import numpy as np

    from quality.aesthetic import clarity, segment_clarity

    probe = probe_source(path)
    w, h = probe["width"], probe["height"]
    geo = crop_geometry(w, h, crop_bottom_ratio)
    cw, ch, h_eff = geo["crop_w"], geo["crop_h"], geo["h_eff"]
    fx = min(max(float(focus_x), 0.0), 1.0)
    x = int(min(max(fx * w - cw / 2, 0), max(w - cw, 0)))
    y = int(min(max((h_eff - ch) / 2, 0), max(h_eff - ch, 0)))
    vf = (f"fps=1,crop={cw}:{ch}:{x}:{y},scale=360:640")
    cmd = ["ffmpeg", "-v", "error", "-ss", str(max(start_s, 0.0))]
    if duration_s:
        cmd += ["-t", str(duration_s)]
    cmd += ["-i", str(Path(path).expanduser()), "-vf", vf,
            "-frames:v", str(max_frames),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=300)
    buf = np.frombuffer(out.stdout, dtype=np.uint8)
    frame_bytes = 360 * 640 * 3
    n = len(buf) // frame_bytes
    if n == 0:
        return None, None, 0
    frames = [buf[i * frame_bytes:(i + 1) * frame_bytes]
              .reshape(640, 360, 3).astype(np.float64) for i in range(n)]
    return clarity(frames), min(segment_clarity(frames)), n


def check_source(path, start_s=0.0, duration_s=None, focus_x=0.5,
                 crop_bottom_ratio=0.0, measure_clarity=True,
                 burned_prescreen=False):
    """源片质量门入口：probe + 裁切窗清晰度 → 三档判定。

    burned_prescreen=True 时附带烧录文字/贴纸预筛（见
    quality/burned_prescreen.py）：suspect/watch/unmeasurable 只把
    pass 降为 conditional 并加警告（强制目检），永不单独 reject；
    no_signal 不升级判定（未检出 ≠ 干净）。默认关，避免批量盘点
    时每条多 12 次 seek；入库选源时应开。
    """
    p = Path(path).expanduser()
    if not p.exists():
        return {"source": str(p), "verdict": "reject", "pass": False,
                "acceptable_for_edit": False,
                "checks": {"exists": {"pass": False, "detail": "missing"}},
                "failed": ["exists"], "warnings": [], "metrics": {},
                "remediation": ["源文件不存在，重新取源"]}
    try:
        probe = probe_source(p)
    except Exception as exc:
        return {"source": str(p), "verdict": "reject", "pass": False,
                "acceptable_for_edit": False,
                "checks": {"probe": {"pass": False, "detail": str(exc)[:200]}},
                "failed": ["probe"], "warnings": [], "metrics": {},
                "remediation": ["文件损坏/截断，重新取源"]}
    clar_med = clar_seg = None
    frames = 0
    if measure_clarity:
        clar_med, clar_seg, frames = measure_crop_clarity(
            p, start_s=start_s, duration_s=duration_s, focus_x=focus_x,
            crop_bottom_ratio=crop_bottom_ratio)
    result = evaluate_source(
        probe["width"], probe["height"],
        bitrate_bps=probe["effective_bitrate_bps"], fps=probe["fps"],
        codec=probe["codec"], clarity_median=clar_med,
        clarity_segment_min=clar_seg,
        crop_bottom_ratio=crop_bottom_ratio,
        bitrate_mismatch_ratio=probe["bitrate_mismatch_ratio"])
    result["source"] = str(p)
    result["metrics"].update({
        "duration_s": probe["duration_s"],
        "nominal_bitrate_mbps": (round(probe["nominal_bitrate_bps"] / 1e6, 3)
                                 if probe["nominal_bitrate_bps"] else None),
        "clarity_frames": frames,
        "segment_start_s": start_s, "segment_duration_s": duration_s,
    })
    if burned_prescreen:
        from quality.burned_prescreen import prescreen_source
        pre = prescreen_source(p, start_s=start_s,
                               duration_s=duration_s)
        result["burned_prescreen"] = pre
        if pre["tier"] != "no_signal":
            result["checks"]["burned_prescreen"] = {
                "pass": True, "warn": True,
                "detail": f"{pre['tier']} score={pre['score']} "
                          f"{pre['detail']}"}
            if "burned_prescreen" not in result["warnings"]:
                result["warnings"].append("burned_prescreen")
            if result["verdict"] == "pass":
                result["verdict"] = "conditional"
                result["pass"] = False
            result["remediation"].append(
                "烧录预筛未排除：抽帧目检标题/字幕/贴纸/标识字，"
                "无 ≥15s 干净连续段即淘汰换源（预筛不自动判死）")
    return result
