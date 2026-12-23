"""rea-video 三模块适配层（切镜 / OCR字幕 / 人声BGM分离）。

审计结论（2026-12-21，hidden_files/rea-hyperframes-audit/）：
- 只取确定性三模块；判定层（实拍/AI、TTS/真人、BGM来源）对抖音转码
  素材不可用，输出一律只作「待确认」标记，不进 records 判定字段。
- 不装原版 SKILL.md（赞助导流）、不开付费 VLM（agent 看图复核）。
- moments 只作高光候选召回证据，不覆盖 B1/P 高光判断。

安装状态：vendor 源码 pin commit 克隆至 teardown/vendor/rea-video
（951275620a906f2aa16bd071af1c50aecc89be0d）；用户 2026-12-22 明确批准
执行 vendor 代码，隔离 venv（teardown/.venv，rea-video[ocr,asr]）已装
CLI 并跑通 1 条验证（见 install-rea.md）。不跑 install_skill.sh、
不装原版 SKILL.md、不开付费 VLM。
"""
import json
import os
import statistics
import subprocess
from pathlib import Path

PINNED_COMMIT = "951275620a906f2aa16bd071af1c50aecc89be0d"
VENDOR_DIR = Path(__file__).parent / "vendor" / "rea-video"
VENV_DIR = Path(__file__).parent / ".venv"
REA_HOME = Path(__file__).parent / ".rea-home"
# 复用 2026-12-21 实测模型缓存，避免重复下载约 400MB
MODELS_DIR = Path.home() / ".cache" / "rea-video" / "models"


class ReaInstallBlocked(RuntimeError):
    """隔离 venv/CLI 缺失时抛出，不静默降级。"""


def run_rea_decompose(video_path, out_dir, timeout_s=1800):
    """运行 rea-video decompose（--no-vlm --no-whole，零付费）。

    返回 breakdown.json 路径。API key 环境变量一律剔除，防误开付费 VLM。
    """
    cli = VENV_DIR / "bin" / "rea-video"
    if not cli.exists():
        raise ReaInstallBlocked(
            f"rea-video CLI 未装：{cli} 不存在；按 install-rea.md 隔离 venv 安装。"
            f" pinned={PINNED_COMMIT} vendor={VENDOR_DIR}")
    video_path, out_dir = Path(video_path), Path(out_dir)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
                        "REA_VLM_API_KEY", "REA_VLM_BASE_URL", "REA_VLM_MODEL")}
    env["REA_VIDEO_HOME"] = str(REA_HOME)
    if MODELS_DIR.exists():
        env["REA_VIDEO_MODELS"] = str(MODELS_DIR)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(cli), "decompose", "--no-vlm", "--no-whole",
         "-o", str(out_dir), str(video_path)],
        check=True, env=env, timeout=timeout_s)
    breakdown = out_dir / "breakdown.json"
    if not breakdown.exists():
        raise ReaInstallBlocked(f"decompose 完成但无 breakdown.json：{out_dir}")
    return breakdown


def _subtitle_style(cues):
    subs = [c for c in cues if c.get("kind") == "subtitle"]
    if not subs:
        return None, []
    heights = [c["line_h"] for c in subs if c.get("line_h")]
    bands = [c.get("band") for c in subs if c.get("band")]
    fills = [(c.get("style") or {}).get("fill_name") for c in subs]
    fills = [f for f in fills if f]
    parts = []
    if fills:
        parts.append(f"{max(set(fills), key=fills.count)}字")
    if heights:
        parts.append(f"字高{statistics.median(heights) * 100:.1f}%")
    if bands:
        parts.append(f"{max(set(bands), key=bands.count)}部")
    parts.append(f"OCR检出{len(subs)}句")
    timeline = [
        {"t0": c.get("t0"), "t1": c.get("t1"), "text": c.get("text"),
         "conf": c.get("conf"), "style_zh": c.get("style_zh")}
        for c in subs
    ]
    return "、".join(parts), timeline


def map_breakdown(breakdown, meta=None):
    """breakdown.json -> {entry: records schema 字段, evidence: 证据包}。

    meta 提供 creator/tier/route_tags/work_title/source_url 等必填字段；
    缺失时 entry 保持 None，由 validate_entry 报错，不编造。
    """
    meta = meta or {}
    src = breakdown.get("source") or {}
    shots = breakdown.get("shots") or []
    packaging = breakdown.get("packaging") or {}
    cues = packaging.get("text_cues") or []
    audio = breakdown.get("audio") or {}
    stems = breakdown.get("stems") or {}
    summary = breakdown.get("summary") or {}

    subtitle_style, subtitle_timeline = _subtitle_style(cues)
    # 花字/标注误报率高（画面内文字），只作待确认，不写 title_design 定论
    overlay_pending = [
        {"kind": c.get("kind"), "text": c.get("text"), "t0": c.get("t0"),
         "status": "待确认（可能为画面内文字误报）"}
        for c in cues if c.get("kind") in ("huazi", "label")
    ]
    cuts = [round(s["start"], 3) for s in shots[1:] if s.get("start") is not None]
    tempo = audio.get("tempo_bpm") or (audio.get("music") or {}).get("tempo_bpm")

    entry = {
        "creator": meta.get("creator"),
        "tier": meta.get("tier"),
        "route_tags": meta.get("route_tags"),
        "work_title": meta.get("work_title"),
        "source_url": meta.get("source_url"),
        "aweme_id": meta.get("aweme_id"),
        "duration_s": src.get("duration") or summary.get("duration"),
        "aspect_ratio": src.get("aspect_ratio"),
        "subtitle_style": subtitle_style,
        "shot_structure": (
            f"{len(shots)}镜，切点{cuts}，平均镜长"
            f"{summary.get('avg_shot_s')}s" if shots else None
        ),
        "pacing_cuts": cuts or None,
        "template_params": {
            "rea_bgm_tempo_bpm": tempo,
            "rea_cuts_on_beat_ratio": audio.get("cuts_on_beat_ratio"),
            "rea_subtitle_cues": len(subtitle_timeline),
        },
        "teardown_notes": (
            "rea-video三模块证据（切镜/OCR字幕/分离）；判定层输出待确认，"
            "不作定论；高光定秒仍用B1/P。"
        ),
    }
    evidence = {
        "pinned_commit": PINNED_COMMIT,
        "shots": [
            {"index": s.get("index"), "start": s.get("start"),
             "end": s.get("end"), "transition_in": s.get("transition_in"),
             "keyframes": s.get("keyframes")}
            for s in shots
        ],
        "subtitle_timeline": subtitle_timeline,
        "overlay_pending_confirmation": overlay_pending,
        "stems": {
            "ok": stems.get("ok"), "model": stems.get("model"),
            "vocals": stems.get("vocals"), "music": stems.get("music"),
            "effects": stems.get("effects"), "level_db": stems.get("level_db"),
        },
        "bgm": {"tempo_bpm": tempo,
                "music_present": (audio.get("music") or {}).get("present")},
        # 判定层：只作待确认标记，禁止写入 entry 判定字段
        "judgment_pending_confirmation": {
            "verdict": summary.get("verdict"),
            "confidence": summary.get("confidence"),
            "status": "待确认（判定层对抖音转码素材不可用，须agent看图复核）",
        },
        "moments_candidates_only": breakdown.get("moments"),
    }
    return {"entry": entry, "evidence": evidence}


def map_breakdown_file(path, meta=None):
    with open(path, encoding="utf-8") as fh:
        return map_breakdown(json.load(fh), meta)
