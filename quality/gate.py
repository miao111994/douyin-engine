"""Quality gate (decision 13): machine checks before an approval package.

Fail -> caller re-edits once, then drops to the next candidate.
Never present a degraded cut for approval. Look checks (clear/detailed,
MV texture, v6 minimum) stay a human/frame-sample judgement and are
reported as pending, not faked as passed.
"""
import json
import re
import subprocess
from pathlib import Path

from editing.pipeline import TEMPLATES
from quality.aesthetic import aesthetic_checks
from quality.compliance import check_package_texts, compliance_detail


def title_variants_check(meta):
    """用户2026-12-21:每次给多个标题版本供挑选,风格不能千篇一律。
    返回 (ok, detail)。须>=3个互异标题、>=2种风格,且逐版合规无拦截。"""
    from quality.compliance import check_text
    variants = [str(v).strip() for v in (meta.get("title_variants") or [])
                if str(v).strip()]
    styles = [str(s).strip() for s in (meta.get("title_variant_styles") or [])
              if str(s).strip()]
    distinct = list(dict.fromkeys(variants))
    blocking = [h for v in distinct for h in check_text(v, "title_variant")
                if h["level"] in ("fail", "replace")]
    ok = len(distinct) >= 3 and len(set(styles)) >= 2 and not blocking
    detail = (f"标题版本={len(distinct)}个(须>=3) 风格={len(set(styles))}种"
              f"(须>=2,禁千篇一律黄字) 合规拦截="
              f"{[h['word'] for h in blocking] or '无'}")
    return ok, detail


def _run(cmd, timeout=300):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _disposition(meta):
    """meta warnings_disposition 原样回传（空文本在未处置判定中不算覆盖）。"""
    raw = (meta or {}).get("warnings_disposition")
    return dict(raw) if isinstance(raw, dict) else {}


def _look_check(meta):
    """观感项：有 look_checked+detail 证据才 passed，否则 pending 待目检。"""
    meta = meta or {}
    detail = str(meta.get("look_check_detail") or "").strip()
    if meta.get("look_checked") is True and detail:
        extras = []
        if meta.get("look_checked_by"):
            extras.append(f"by={meta['look_checked_by']}")
        frames = meta.get("look_frames")
        if frames is not None:
            n = len(frames) if isinstance(frames, (list, tuple)) else frames
            extras.append(f"frames={n}")
        suffix = f"（{'，'.join(extras)}）" if extras else ""
        return f"passed: {detail}{suffix}"
    return "pending: clear/detailed/MV texture vs v6 line"


def _preflight_check(meta):
    """前置三门（源门/烧录预筛/BGM适配）verdict 必须进质检，无证据必FAIL。"""
    pf = (meta or {}).get("preflight")
    if not pf:
        return False, "无preflight前置门结果（源门/烧录预筛/BGM适配未记录），不得送确认包"
    try:
        from quality.preflight import format_preflight_line, validate_preflight
    except Exception as exc:  # 模块未就绪时不放行无从验证的 verdict
        return False, f"preflight校验模块不可用，无法验证前置门：{exc}"
    ok, problems = validate_preflight(pf)
    try:
        line = format_preflight_line(pf)
    except Exception:
        line = ""
    if ok:
        return True, line or "前置门通过"
    detail = "；".join(str(p) for p in (problems or [])) or "前置门未通过"
    return False, f"{detail}｜{line}" if line else detail



def _color_grade_check(meta):
    """调色复测 verdict 硬项（第3块）：meta 有证据按证据判，
    verdict=fail（加强一轮仍超标）FAIL；开关关闭 warn 放行；
    无证据（旧 meta）warn 未测，不冒充已复测。偏色口径以此项
    （肤色感知有效偏色）为准，aesthetic color_cast 全局 Δ 只
    作 warn 参考，同一偏色不双记 FAIL。"""
    cg = (meta or {}).get("color_grade")
    if not cg:
        return {"pass": True, "warn": True,
                "detail": "无调色复测证据（旧meta/未resolve），未测（警告）"}
    if cg.get("enabled") is False:
        return {"pass": True, "warn": True,
                "detail": "逐片调色已由开关关闭（--no-color-grade，旧固定配方）"}
    if cg.get("verdict") == "fail":
        return {"pass": False, "warn": False,
                "detail": (f"调色加强{cg.get('rounds')}轮仍超标："
                           f"{cg.get('verify_detail')} "
                           f"mode={cg.get('mode')} params={cg.get('params')}")}
    return {"pass": True, "warn": False,
            "detail": (f"调色复测 pass mode={cg.get('mode')} "
                       f"rounds={cg.get('rounds')} "
                       f"{cg.get('verify_detail') or cg.get('reason') or ''}")}


def _apply_denoise_clarity(checks, meta):
    """降噪 clarity 口径（监工 R2）：噪声抬高拉普拉斯方差，
    hqdn3d 后 clarity 跌破 60 可能是指标耦合误杀而非真糊。
    调色确开降噪时，clarity/segment 阈值单独标定为 30（60 的
    一半）：≥30 降 warn 留痕，<30 仍 FAIL（真糊不放行）。"""
    import re as _re
    cg = (meta or {}).get("color_grade") or {}
    if not (cg.get("params") or {}).get("hqdn3d"):
        return checks
    for name in ("clarity", "segment_clarity_uniform"):
        c = checks.get(name)
        if not c or c["pass"]:
            continue
        nums = [float(x) for x in _re.findall(r"[\d.]+", c["detail"])
                if float(x) != 60.0]
        worst = min(nums) if nums else 0.0
        if worst >= 30.0:
            checks[name] = {
                "pass": True, "warn": True,
                "detail": c["detail"] + "（已开hqdn3d降噪，clarity按"
                          "降噪口径阈值30判，噪声抬高方差的耦合修正）"}
    return checks


def _title_frames(path, dur):
    """标题金标抽帧：1080 宽两帧（25%/60% 处），金标阈值口径。
    返回 RGB 数组列表，失败返回 []。"""
    import numpy as np
    probe = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                  "-show_entries", "stream=width,height",
                  "-of", "csv=p=0", str(path)])
    try:
        w0, h0 = (int(x) for x in probe.stdout.strip().split(","))
    except Exception:
        return []
    w = 1080
    h = max(2, round(w * h0 / w0 / 2) * 2)
    frames = []
    for frac in (0.25, 0.6):
        ts = max(0.1, min(dur * frac, max(dur - 0.2, 0.1)))
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{ts:.2f}", "-i", str(path),
             "-frames:v", "1", "-vf", f"scale={w}:{h}",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=120)
        buf = np.frombuffer(out.stdout, dtype=np.uint8)
        if len(buf) >= w * h * 3:
            frames.append(buf[:w * h * 3].reshape(h, w, 3))
    return frames


def _golden_checks_gate(path, dur, meta):
    """金标质检接 gate（第4块）分级：标题撕裂/色块/黄边/黑底
    硬指标 FAIL（golden_check 已标定，dom/小字号/glyph 低只
    warn）；字幕起音偏差 warn（先 warn 后 FAIL）；开关可关。
    双帧任一过即过（防背景误拦，R4），两帧都测不到字芯标未测
    warn 不冒充 pass。"""
    meta = meta or {}
    qg = meta.get("quality_golden") or {}
    if qg.get("enabled") is False:
        return {"title_glyph_pixels": {
                    "pass": True, "warn": True,
                    "detail": "金标质检已由开关关闭（--no-golden-check）"},
                "subtitle_onset_align": {
                    "pass": True, "warn": True,
                    "detail": "金标质检已由开关关闭（--no-golden-check）"}}
    from quality.golden_check import check_subtitle_onset, check_title_pixels
    checks = {}
    if meta.get("title"):
        results = []
        for frame in _title_frames(path, dur):
            try:
                results.append(check_title_pixels(frame))
            except Exception:
                continue
        measured = [r for r in results
                    if r["metrics"].get("glyph_components", 0) > 0]
        if not measured:
            checks["title_glyph_pixels"] = {
                "pass": True, "warn": True,
                "detail": "标题带未测到字芯组件（标题位置/样式非包装口径），未测（警告）"}
        elif any(r["pass"] for r in measured):
            best = next(r for r in measured if r["pass"])
            checks["title_glyph_pixels"] = {
                "pass": True, "warn": best["warn"],
                "detail": best["detail"]}
        else:
            checks["title_glyph_pixels"] = {
                "pass": False, "warn": False,
                "detail": "；".join(r["detail"] for r in measured)}
    else:
        checks["title_glyph_pixels"] = {
            "pass": True, "warn": True, "detail": "无标题，未测标题像素（警告）"}
    # 字幕起音：优先 meta.subtitle_alignment 证据，缺则用
    # subtitle_track + voice_onsets 现算；都缺标未测 warn。
    align = meta.get("subtitle_alignment") or {}
    if align.get("source") not in (None, "unmeasured"):
        ok = bool(align.get("ok"))
        checks["subtitle_onset_align"] = {
            "pass": True, "warn": not ok,
            "detail": align.get("detail") or str(align)}
    else:
        track = meta.get("subtitle_track") or []
        onsets = meta.get("voice_onsets") or []
        if track and onsets:
            r = check_subtitle_onset(
                [float(s["start"]) for s in track], onsets)
            checks["subtitle_onset_align"] = {
                "pass": True, "warn": not r["pass"],
                "detail": r["detail"]}
        elif track or meta.get("subtitles"):
            checks["subtitle_onset_align"] = {
                "pass": True, "warn": True,
                "detail": "无转写分句起音数据，未测字幕起音对齐（警告）"}
        else:
            checks["subtitle_onset_align"] = {
                "pass": True, "warn": True,
                "detail": "无字幕，未测起音对齐（警告）"}
    return checks

def check_clip(path, template=None, meta=None):
    p = Path(path)
    meta = meta or {}
    checks = {}

    def add(name, ok, detail):
        checks[name] = {"pass": bool(ok), "detail": detail}

    if not p.exists():
        return {"clip": str(p), "pass": False,
                "checks": {"exists": {"pass": False, "detail": "missing"}},
                "warnings": [], "warnings_undisposed": [],
                "warnings_disposition": _disposition(meta),
                "look_check": _look_check(meta)}
    size_mb = p.stat().st_size / 1e6
    add("file_size", 0.1 <= size_mb <= 50, f"{size_mb:.2f} MB")

    probe = _run(["ffprobe", "-v", "error", "-show_entries",
                  "stream=codec_type,width,height,sample_rate,channels",
                  "-show_entries", "format=duration", "-of", "json", str(p)])
    try:
        d = json.loads(probe.stdout)
        v = next(s for s in d["streams"] if s["codec_type"] == "video")
        audio_stream = next((s for s in d["streams"]
                             if s["codec_type"] == "audio"), None)
        has_audio = audio_stream is not None
        w, h, dur = int(v["width"]), int(v["height"]), float(d["format"]["duration"])
    except Exception as exc:
        add("probe", False, str(exc)[:200])
        return {"clip": str(p), "pass": False, "checks": checks,
                "warnings": [], "warnings_undisposed": [],
                "warnings_disposition": _disposition(meta),
                "look_check": _look_check(meta)}
    add("resolution", w >= 720 and h >= 1280, f"{w}x{h}")
    # 硬项(用户2026-12-21驳回反馈):真9:16主体满幅,4:5/横屏加边一律不过
    add("aspect_true_9_16", abs(w / h - 9 / 16) < 0.02,
        f"{w}x{h} ratio={w/h:.3f}")
    if template in TEMPLATES:
        pf_ok, pf_detail = _preflight_check(meta)
        add("preflight_gates", pf_ok, pf_detail)
        # 硬项（用户2026-12-21驳回四点+拆解参数）：无 meta 证据一律不过，
        # 不许靠不传 meta 绕过质检送确认包。
        add("no_blur_fill", meta.get("reframe") in
            ("crop_9_16", "crop_9_16_landscape"),
            f"reframe={meta.get('reframe')}")
        style = meta.get("title_style") or TEMPLATES[template]["title_style"]
        if style == "visual":
            add("title_designed", bool(meta.get("caption")),
                "纯视觉零标题须有desc命题句(caption)")
        else:
            add("title_designed", bool(meta.get("title")),
                f"标题设计 style={style}" if meta.get("title") else "无标题")
        add("hook_first3s", bool(meta.get("hook_type")) and
            meta.get("hook_type") in TEMPLATES[template]["hook_types"],
            f"hook={meta.get('hook_type') or '未标'} "
            f"可选={TEMPLATES[template]['hook_types']}")
        beat, hl = meta.get("bgm_beat_s"), meta.get("highlight_at_s")
        # 监工收紧:必须有真实bgm音频文件且存在,只有曲名不算有配乐
        bgm_file_ok = bool(meta.get("bgm_path")) and Path(str(meta["bgm_path"])).expanduser().exists()
        add("bgm_present", bgm_file_ok,
            f"bgm={meta.get('bgm_title') or meta.get('bgm_path') or '无'} "
            f"file={'ok' if bgm_file_ok else '缺失'} beat={beat}")
        add("bgm_beat_aligned",
            beat is not None and hl is not None and beat >= 0 and hl >= 0
            and abs(float(beat) - float(hl)) <= 0.3,
            f"卡点{beat} vs 高光{hl}，容差±0.3s")
        lo, hi = TEMPLATES[template]["highlight_ratio"]
        ratio = (float(hl) / dur) if (hl is not None and hl >= 0 and dur) else -1
        add("highlight_marked",
            hl is not None and hl >= 0 and bool(meta.get("highlight_text"))
            and lo <= ratio <= hi,  # 监工:容差收回拆解原值
            f"highlight_at={hl} ratio={ratio:.2f} 应在{lo}-{hi} "
            f"text={meta.get('highlight_text') or '无修饰字'}")
        # 用户2026-12-21主包反馈：标识字不要进画面、字幕须对嘴型、BGM须搭情绪
        add("no_source_identifier",
            not meta.get("kicker")
            and meta.get("source_identifier_checked") is True,
            f"kicker={meta.get('kicker') or '无'} "
            f"抽帧核查={meta.get('source_identifier_checked')}")
        add("subtitle_sync",
            meta.get("subtitle_sync_checked") is True
            or (not meta.get("subtitles") and bool(meta.get("caption"))),
            f"逐句对齐抽查={meta.get('subtitle_sync_checked')}")
        add("bgm_mood_match", bool(str(meta.get("bgm_mood_match") or "").strip()),
            f"情绪判定={meta.get('bgm_mood_match') or '未判'}")
        add("no_decorative_border",
            meta.get("decorative_border_checked") is True,
            f"无装饰边框抽帧核查={meta.get('decorative_border_checked')}")
        add("bgm_single_track",
            meta.get("bgm_single_track_checked") is True,
            f"单轨干净配乐试听={meta.get('bgm_single_track_checked')}")
        tv_ok, tv_detail = title_variants_check(meta)
        add("title_variants", tv_ok, tv_detail)
        add("internal_iterations_3",
            (meta.get("internal_iterations") or 0) >= 3,
            f"内部迭代={meta.get('internal_iterations') or 0}轮（须≥3，第三版才送验收）")
        if template == "humor":
            add("subtitles_present", (meta.get("subtitles") or 0) > 0,
                f"subtitles={meta.get('subtitles')}")
        else:
            add("subtitles_present",
                (meta.get("subtitles") or 0) > 0 or bool(meta.get("caption")),
                f"subtitles={meta.get('subtitles')} caption={bool(meta.get('caption'))}")
        # HyperFrames 包装层（2026-12-22 默认启用）：无包装证据一律不过，
        # 显式关闭开关的成片放行但挂警告，不许无 meta 冒充已包装。
        if meta.get("packaging") == "hyperframes":
            ev = meta.get("hyperframes") or {}
            add("packaging_hyperframes",
                bool(ev.get("cli_version")) and ev.get("width") == 1080
                and ev.get("height") == 1920,
                f"cli={ev.get('cli_version')} render={ev.get('render_s')}s "
                f"base={meta.get('base_clip')}")
            add("packaging_no_black_box",
                meta.get("packaging_no_black_box") is True,
                "字幕无黑底盒(composition样式确定性检查)="
                f"{meta.get('packaging_no_black_box')}")
            add("packaging_title_present", bool(meta.get("title")),
                f"包装标题={meta.get('title') or '无'} "
                f"accent={meta.get('title_accent') or '无'}")
            track = meta.get("subtitle_track") or []
            track_ok = bool(track) and all(
                0 <= float(s["start"]) < float(s["end"]) <= dur + 0.6
                and str(s["text"]).strip() for s in track)
            add("packaging_subtitle_track", track_ok,
                f"字幕轨={len(track)}段 时间轨合法={track_ok}")
        elif meta.get("packaging") == "ffmpeg" and meta.get("packaging_enabled") is False:
            checks["packaging_hyperframes"] = {
                "pass": True, "warn": True,
                "detail": "HyperFrames 包装层已由开关关闭（旧烧录路径）"}
        else:
            add("packaging_hyperframes", False,
                f"无包装层证据 packaging={meta.get('packaging')}（默认启用，须经包装）")
        # 高光 v4 转生产（2026-12-24）：展示生产定秒方法与回退原因，
        # 永不拦截（回退 B1 是合法生产路径）；b1_fallback 挂 warn
        # 提示回退原因，旧记录按判读状态 warn。
        from editing.highlight_shadow import format_shadow_line
        shadow = meta.get("highlight_shadow")
        decision = meta.get("highlight_decision")
        sh_status = (shadow or {}).get("shadow", {}).get("status")
        if decision:
            warn = decision.get("method") == "b1_fallback"
        else:
            warn = sh_status not in ("ok", "abstain", "disabled",
                                     "manual_override")
        checks["highlight_shadow"] = {
            "pass": True, "warn": warn,
            "detail": format_shadow_line(shadow, decision)}
    add("audio_present", has_audio, "audio stream" if has_audio else "no audio")
    # 立体声 48kHz 硬口径（2026-12-23 v3 单声道 96kHz 丢 BGM 立体声教训）
    sample_rate = int(audio_stream.get("sample_rate") or 0) \
        if audio_stream else 0
    channels = int(audio_stream.get("channels") or 0) if audio_stream else 0
    add("audio_stereo_48k", sample_rate == 48000 and channels == 2,
        f"sample_rate={sample_rate} channels={channels}（须48000/2）")
    if template in TEMPLATES and meta.get("bgm_path"):
        # 叠 BGM 前源背景音必须清除干净只留人声（默认开）；显式关
        # 开关放行但挂警告，无证据一律不过。
        clean = meta.get("audio_clean") or {}
        if clean.get("enabled") is True and \
                clean.get("method") == "gtcrn+spectral_gate":
            add("source_audio_clean", True,
                f"GTCRN+谱门控 rms源{clean.get('rms_db_source')}→"
                f"清{clean.get('rms_db_clean')}dB cache={clean.get('cache_hit')}")
        elif meta.get("audio_clean_enabled") is False:
            checks["source_audio_clean"] = {
                "pass": True, "warn": True,
                "detail": "源背景音清除已由开关关闭（--no-audio-clean）"}
        else:
            add("source_audio_clean", False,
                "叠BGM但无源背景音清除证据（默认须GTCRN+谱门控清源）")
    if template in TEMPLATES:
        t = TEMPLATES[template]
        add("duration_template", t["min_s"] - 0.6 <= dur <= t["max_s"] + 0.6,
            f"{dur:.1f}s vs {t['min_s']}-{t['max_s']}s")
    else:
        add("duration", dur >= 5, f"{dur:.1f}s")

    dec = _run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"])
    add("decodable", dec.returncode == 0, dec.stderr.strip()[-200:] or "full decode ok")

    blk = _run(["ffmpeg", "-v", "info", "-i", str(p), "-vf",
                "blackdetect=d=0.1:pix_th=0.10", "-an", "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"black_start:([\d.]+)", blk.stderr)]
    early = [s for s in starts if s < 0.5]
    add("no_black_opening", not early,
        f"black segments at {starts}" if starts else "none")

    vol = _run(["ffmpeg", "-v", "info", "-i", str(p), "-af", "volumedetect",
                "-vn", "-f", "null", "-"])
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", vol.stderr)
    mean_db = float(m.group(1)) if m else None
    add("loudness", mean_db is not None and -30 <= mean_db <= -6,
        f"mean {mean_db} dB" if mean_db is not None else "unmeasured")

    # 审美监察机器项（2026-12-21）：偏色/黄边/字幕对比度/
    # BorderStyle3/清晰度/曝光/迭代防退步。warn 不拦截但须报告。
    if template in TEMPLATES:
        comp = check_package_texts(
            title=meta.get("title"), caption=meta.get("caption"),
            tags=meta.get("tags"), subtitle_text=meta.get("subtitle_text"),
            pinned=meta.get("pinned_comment"))
        checks["compliance_text"] = {
            "pass": comp["pass"], "warn": bool(comp["warnings"]),
            "detail": compliance_detail(comp)}
    checks.update(aesthetic_checks(p, meta))
    if template in TEMPLATES:
        # 第3块调色 verdict + 降噪 clarity 口径；第4块金标质检
        checks["color_grade_verdict"] = _color_grade_check(meta)
        checks = _apply_denoise_clarity(checks, meta)
        checks.update(_golden_checks_gate(p, dur, meta))

    warnings = [k for k, c in checks.items() if c.get("warn")]
    disposition = _disposition(meta)
    return {"clip": str(p), "template": template, "duration_s": round(dur, 2),
            "resolution": f"{w}x{h}", "size_mb": round(size_mb, 2),
            "checks": checks,
            "warnings": warnings,
            "warnings_undisposed": [
                w for w in warnings
                if not str(disposition.get(w) or "").strip()],
            "warnings_disposition": disposition,
            "pass": all(c["pass"] for c in checks.values()),
            "look_check": _look_check(meta)}
