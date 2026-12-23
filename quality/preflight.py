"""前置三门串联（QC P0-2）：source-quality + burned-prescreen + bgm-fit。

断点背景：三道前置门各自存在，但未串联、verdict 不进确认包，
剪辑/打包可绕过任一门。本模块把三门收成一个 preflight 结果 dict，
供 CLI/gate/package 共用同一判定口径：

- 源门：quality.source_gate.check_source(..., burned_prescreen=True)，
  一次调用同时拿源质量 verdict 与烧录预筛 tier/score/detail。
- BGM 门：editing.bgm_fit.rank_candidates(profile, candidates)，
  selected = 第一个 gate_pass 的曲名；语义不过门不许凑分选曲。
- 判定优先级：reject > incomplete > conditional > pass。
  * source reject，或 BGM 跑了但无 selected -> reject（不可剪）。
  * BGM 未跑（profile/candidates 不齐）-> incomplete（不可剪，
    obligations 注明须跑 bgm-fit）；烧录预筛结果缺失同为
    incomplete（无 tier 证据不得冒充已检）。
  * source conditional，或 burned tier != no_signal -> conditional
    （可剪，obligations 含抽帧目检，目检不过不送确认包）。
  * 其余 -> pass。
  * source reject 时不跑 BGM 省时，bgm_fit.status 如实记 not_run，
    verdict 仍为 reject（reject 优先于 incomplete）。

validate_preflight 是确认包侧的复核口：preflight 缺失/verdict 不在
pass|conditional/烧录预筛缺失/bgm 未跑/无 selected/selected 未过门，
任一成立即报 problem，包不得放行。
"""
from datetime import datetime, timezone

# compact track 保留字段（确认包可读、JSON 可序列化，不塞全量 vars）
_TRACK_FIELDS = (
    "name", "path", "gate_pass", "semantic_margin", "semantic_pos",
    "semantic_neg", "bpm", "peak_sec_in_clip", "segment_start_sec",
    "best_window_sec", "rank_score", "vocal_band_ratio", "arc_corr",
    "downbeat_dist_sec", "loops_needed", "reasons",
    "margin_min", "pos_min", "cache_hit",
)

_PROFILE_FIELDS = (
    "scene_en", "transcript_en", "emotion_en", "positive_prompts",
    "negative_prompts", "highlight_sec", "duration_sec", "bpm_range",
)


def _jsonable(value):
    """numpy 标量等转原生类型，保证结果可直接 json.dumps 进确认包。"""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    item = getattr(value, "item", None)  # numpy scalar
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(value)


def _compact_track(score):
    """TrackScore 对象或 dict -> compact dict（字段缺失记 None）。"""
    if isinstance(score, dict):
        get = score.get
    else:
        get = lambda k, _s=score: getattr(_s, k, None)  # noqa: E731
    track = {k: _jsonable(get(k)) for k in _TRACK_FIELDS}
    gate_pass = track["gate_pass"]
    track["gate_pass"] = gate_pass is True or gate_pass == 1 \
        if isinstance(gate_pass, (bool, int)) else False
    if track["reasons"] is None:
        track["reasons"] = []
    return track


def _coerce_profile(bgm_profile):
    """dict -> ContentProfile：带 template 套画像模板（弱画像补齐提示），
    旧式全字段 dict 兼容；已是 ContentProfile 原样透传。"""
    if not isinstance(bgm_profile, dict):
        return bgm_profile
    from editing.bgm_fit import profile_from_dict
    raw = {k: v for k, v in bgm_profile.items()
           if k in _PROFILE_FIELDS or k in ("template", "no_bgm")}
    return profile_from_dict(raw)


def _profile_no_bgm(bgm_profile):
    return isinstance(bgm_profile, dict) and (
        bgm_profile.get("no_bgm") is True
        or bgm_profile.get("template") == "voice_dense_no_bgm")


def _thresholds(tracks=None):
    """显示阈值按实际模型：track 带 margin_min 用它（CLAP2=0.08），
    无 track 时默认 CLAP2 口径 0.08，不再显示旧 CLAP 的 0.02。"""
    for t in tracks or []:
        if isinstance(t, dict) and t.get("margin_min") is not None:
            return {"margin_min": t["margin_min"],
                    "pos_min": t.get("pos_min", 0.10)}
    try:
        from editing.bgm_fit import DEFAULT_MARGIN_MIN, SEMANTIC_POS_MIN
        return {"margin_min": DEFAULT_MARGIN_MIN,
                "pos_min": SEMANTIC_POS_MIN}
    except Exception:
        return {"margin_min": 0.08, "pos_min": 0.10}


def run_preflight(source, start_s=0.0, duration_s=None, focus_x=0.5,
                  crop_bottom_ratio=0.0, bgm_profile=None,
                  bgm_candidates=None, source_checker=None,
                  bgm_ranker=None, no_bgm=False):
    """串联跑前置三门，返回 preflight dict（schema 见模块 docstring）。

    source_checker 可注入，签名同 check_source、关键字调用，
    且必传 burned_prescreen=True；默认 check_source。
    bgm_profile 可为 dict 或 ContentProfile，bgm_candidates 为
    dict 曲名->路径，两者齐才跑 BGM 门；bgm_ranker 可注入
    (profile, candidates) -> scores（对象或 dict 列表），
    默认 rank_candidates。
    """
    if source_checker is None:
        from quality.source_gate import check_source as source_checker
    raw = source_checker(
        path=source, start_s=start_s, duration_s=duration_s,
        focus_x=focus_x, crop_bottom_ratio=crop_bottom_ratio,
        burned_prescreen=True)
    if not isinstance(raw, dict):
        raw = {"verdict": "reject", "failed": ["source_checker"],
               "warnings": [], "metrics": {},
               "remediation": ["source_checker 返回非 dict，无证据不放行"]}

    source_verdict = raw.get("verdict")
    source_gate = {
        "verdict": source_verdict,
        "failed": list(raw.get("failed") or []),
        "warnings": list(raw.get("warnings") or []),
        "metrics": _jsonable(raw.get("metrics") or {}),
        "remediation": list(raw.get("remediation") or []),
    }
    burned_raw = raw.get("burned_prescreen")
    if isinstance(burned_raw, dict) and burned_raw.get("tier"):
        burned = {"tier": burned_raw.get("tier"),
                  "score": _jsonable(burned_raw.get("score")),
                  "detail": burned_raw.get("detail")}
    else:
        burned = None

    obligations = []
    bgm_fit = {"status": "not_run", "selected": None,
               "selected_track": None, "tracks": [], "thresholds": None}

    if source_verdict == "reject":
        # reject 优先：不跑 BGM 省时，status 如实 not_run。
        verdict = "reject"
        obligations.append(
            "源门reject：按 source_gate.remediation 换源/整改后复测"
            " preflight，不得剪辑、不得送确认包")
        return _result(source, verdict, False, obligations,
                       source_gate, burned, bgm_fit)
    if source_verdict not in ("pass", "conditional"):
        verdict = "reject"
        obligations.append(
            f"源门 verdict={source_verdict!r} 异常，无证据不放行："
            "复测 preflight，不得剪辑、不得送确认包")
        return _result(source, verdict, False, obligations,
                       source_gate, burned, bgm_fit)

    needs_visual = (source_verdict == "conditional"
                    or (burned is not None
                        and burned["tier"] != "no_signal"))
    visual_obligation = (
        "抽帧目检：源门条件放行/烧录预筛未排除，剪后抽帧目检主体"
        "清晰度与烧录标题/字幕/贴纸/标识，目检不过即淘汰、不送确认包")

    if no_bgm or _profile_no_bgm(bgm_profile):
        # 人声密集默认无 BGM 纯人声（2026-12-23 定版）：跳过语义门，
        # 不跑 CLAP；status 明示 skipped_no_bgm 供确认包复核。
        bgm_fit = {"status": "skipped_no_bgm", "selected": None,
                   "selected_track": None, "tracks": [],
                   "thresholds": _thresholds(),
                   "reason": "人声密集无BGM纯人声，跳过BGM语义门"}
        if burned is None:
            obligations.append(
                "须补跑burned-prescreen烧录预筛：无 tier 证据"
                "不得送确认包")
            if needs_visual:
                obligations.append(visual_obligation)
            return _result(source, "incomplete", False, obligations,
                           source_gate, burned, bgm_fit)
        if needs_visual:
            obligations.append(visual_obligation)
            return _result(source, "conditional", True, obligations,
                           source_gate, burned, bgm_fit)
        return _result(source, "pass", True, obligations,
                       source_gate, burned, bgm_fit)

    if not bgm_profile or not bgm_candidates:
        verdict = "incomplete"
        obligations.append(
            "须跑bgm-fit：提供 BGM 内容画像（bgm_profile）与候选曲"
            "（bgm_candidates）跑 bgm-fit 选曲门，selected 过门后"
            "才可剪辑/送确认包")
        if burned is None:
            obligations.append(
                "须补跑burned-prescreen烧录预筛：无 tier 证据"
                "不得送确认包")
        if needs_visual:
            obligations.append(visual_obligation)
        return _result(source, verdict, False, obligations,
                       source_gate, burned, bgm_fit)

    profile = _coerce_profile(bgm_profile)
    if bgm_ranker is None:
        from editing.bgm_fit import rank_candidates as bgm_ranker
    scores = bgm_ranker(profile, bgm_candidates) or []
    tracks = [_compact_track(s) for s in scores]
    selected_track = next((t for t in tracks if t["gate_pass"]), None)
    bgm_fit = {
        "status": "ran",
        "selected": selected_track["name"] if selected_track else None,
        "selected_track": dict(selected_track) if selected_track else None,
        "tracks": tracks,
        "thresholds": _thresholds(tracks),
    }

    if selected_track is None:
        verdict = "reject"
        obligations.append(
            "BGM无过门曲：换/补 BGM 候选或修正内容画像后重跑"
            " bgm-fit，不得凑分选曲、不得剪辑送确认包")
        return _result(source, verdict, False, obligations,
                       source_gate, burned, bgm_fit)

    if burned is None:
        verdict = "incomplete"
        obligations.append(
            "须补跑burned-prescreen烧录预筛：无 tier 证据"
            "不得送确认包")
        if needs_visual:
            obligations.append(visual_obligation)
        return _result(source, verdict, False, obligations,
                       source_gate, burned, bgm_fit)

    if needs_visual:
        verdict = "conditional"
        obligations.append(visual_obligation)
        return _result(source, verdict, True, obligations,
                       source_gate, burned, bgm_fit)

    return _result(source, "pass", True, obligations,
                   source_gate, burned, bgm_fit)


def _result(source, verdict, acceptable, obligations,
            source_gate, burned, bgm_fit):
    return {
        "ran_at": datetime.now(timezone.utc).astimezone()
                          .isoformat(timespec="seconds"),
        "source": str(source),
        "verdict": verdict,
        "acceptable_for_edit": bool(acceptable),
        "obligations": obligations,
        "source_gate": source_gate,
        "burned_prescreen": burned,
        "bgm_fit": bgm_fit,
    }


def validate_preflight(pf):
    """确认包侧复核：返回 (ok, problems)。任一 problem 即不得放行。"""
    if not pf or not isinstance(pf, dict):
        return False, ["preflight缺失或非dict：前置三门未跑，"
                       "不得送确认包"]
    problems = []
    if pf.get("verdict") not in ("pass", "conditional"):
        problems.append(
            f"preflight verdict={pf.get('verdict')!r} "
            "不在 pass/conditional，不得送确认包")
    burned = pf.get("burned_prescreen")
    if not isinstance(burned, dict) or not burned.get("tier"):
        problems.append("burned_prescreen缺失：烧录预筛无 tier 证据，"
                        "不得送确认包")
    bgm = pf.get("bgm_fit")
    if isinstance(bgm, dict) and bgm.get("status") == "skipped_no_bgm":
        if not bgm.get("reason"):
            problems.append("bgm_fit skipped_no_bgm 缺 reason："
                            "无BGM跳过须明示理由，不得送确认包")
        return (not problems), problems
    if not isinstance(bgm, dict) or bgm.get("status") != "ran":
        problems.append("bgm_fit.status!=ran：bgm-fit 选曲门未跑，"
                        "不得送确认包")
        bgm = bgm if isinstance(bgm, dict) else {}
    if not bgm.get("selected"):
        problems.append("bgm_fit.selected为空：无过门 BGM，"
                        "不得送确认包")
    selected_track = bgm.get("selected_track")
    if not isinstance(selected_track, dict) \
            or selected_track.get("gate_pass") is not True:
        problems.append("bgm_fit.selected_track.gate_pass非True："
                        "selected 未过 BGM 门，不得送确认包")
    return (not problems), problems


def _fmt_num(value, digits):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—" if value is None else str(value)
    return f"{value:.{digits}f}"


def format_preflight_line(pf):
    """一行中文摘要：源门 verdict、烧录 tier、BGM selected/margin/bpm。"""
    if not pf or not isinstance(pf, dict):
        return ("preflight未跑：源门/烧录预筛/bgm-fit 前置三门"
                "无结果，不得送确认包")
    source_gate = pf.get("source_gate") or {}
    burned = pf.get("burned_prescreen") or {}
    bgm = pf.get("bgm_fit") or {}
    track = bgm.get("selected_track") or {}
    selected = bgm.get("selected")
    if selected:
        bgm_part = (f"BGM {selected} "
                    f"margin={_fmt_num(track.get('semantic_margin'), 3)} "
                    f"bpm={_fmt_num(track.get('bpm'), 1)}")
    elif bgm.get("status") == "skipped_no_bgm":
        bgm_part = "BGM无（人声密纯人声，跳过语义门）"
    elif bgm.get("status") == "ran":
        bgm_part = "BGM 无过门曲"
    else:
        bgm_part = "BGM未跑"
    tier = burned.get("tier") or "缺失"
    score = burned.get("score")
    burned_part = f"烧录{tier}" + (
        f"(score={_fmt_num(score, 3)})" if score is not None else "")
    line = (f"preflight {pf.get('verdict') or '未知'}｜"
            f"源门{source_gate.get('verdict') or '未知'}｜"
            f"{burned_part}｜{bgm_part}")
    return " ".join(line.splitlines())
