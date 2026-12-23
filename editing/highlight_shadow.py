"""高光 v4 影子运行（2026-12-22 用户拍板）。

v4 盲测 n=60：双判集成 22/60、中位误差 2.70s，全面优于生产
B1（6/60、9.23s），但九门只过八——集成未证明比 A 单判（23/60）
强。用户决定：单判影子运行，双判只作分歧弃权信号，不切生产。

本模块纪律：
- 生产定秒仍 B1（pipeline 的 highlight_at_s 原样不动），影子只
  并行记录 v4 单判（A）定秒与 B1 的差异，攒真实样本对照；
- 双判（A/B 独立打乱）只产出 agreement / 分歧弃权信号，不做
  Borda 融合定秒、不派第三判（省额度，信号价值在挡坏定秒）；
- judge 由生产方注入 agent 判读（零付费，引擎不调付费 API）；
  无 judge 时落盘 pending 记录（packet+prompt+mapping），agent
  事后用 complete_pending_shadow 补判，影子不阻塞出片；
- 任何失败只记 status=error，绝不抛给 pipeline 阻断生产。
"""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from editing import highlight_v4 as _v4

ENGINE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LOG = "data/highlight_shadow.jsonl"
SAME_PEAK_TOL_S = _v4.SAME_PEAK_TOL_S


def resolve_log_path(log_path=None):
    p = Path(log_path or DEFAULT_LOG).expanduser()
    return p if p.is_absolute() else ENGINE_DIR / p


def append_shadow_log(record, log_path=None):
    """影子记录追加落盘 JSONL，返回日志路径字符串。"""
    path = resolve_log_path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return str(path)


def _audio16k(media_path, start_s=0.0, duration_s=None):
    """ffmpeg 解源片段 16k 单声道波形（盲测信号缓存同口径）。"""
    import numpy as np
    cmd = ["ffmpeg", "-v", "error"]
    if start_s:
        cmd += ["-ss", str(start_s)]
    if duration_s:
        cmd += ["-t", str(duration_s)]
    cmd += ["-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000",
            "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _laugh_features(a):
    """笑声声学特征 0.25s 步进，公式与 build_signal_cache 一致。"""
    import numpy as np
    sr = 16000
    hop = sr // 4
    out = []
    env = np.abs(a)
    env100 = env[:len(env) // 160 * 160].reshape(-1, 160).mean(1)
    for i in range(0, len(a) - hop, hop):
        seg = a[i:i + hop]
        t = i / sr
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) + 1e-9
        flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
        s = seg - seg.mean()
        ac = np.correlate(s, s, 'full')[len(s) - 1:]
        per = float(np.max(ac[40:320]) / (ac[0] + 1e-9)) if ac[0] > 0 else 0.0
        c = int(t * 100)
        w = env100[max(0, c - 100):c + 100]
        if len(w) > 50:
            ms = np.abs(np.fft.rfft((w - w.mean()) * np.hanning(len(w)))) ** 2
            fr = np.fft.rfftfreq(len(w), 0.01)
            mod = float(ms[(fr >= 3) & (fr <= 7)].sum() /
                        (ms[(fr >= 0.5) & (fr <= 15)].sum() + 1e-12))
        else:
            mod = 0.0
        out.append([round(t, 2), round(rms, 5), round(flat, 4),
                    round(per, 4), round(mod, 4)])
    return out


def _packet_motion(media_path, start_s=0.0, duration_s=None):
    """packet 运动代理 0.5s 分桶，与 build_signal_cache 一致，
    时间平移到成片相对秒。"""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,size,flags", "-of", "csv",
         str(media_path)], capture_output=True, text=True).stdout
    buckets = {}
    for line in out.splitlines():
        parts = line.split(",")
        if len(parts) < 4:
            continue
        try:
            t = float(parts[1]) - start_s
            size = float(parts[2])
        except ValueError:
            continue
        if t < 0 or (duration_s and t > duration_s):
            continue
        if "K" in parts[3]:
            size *= 0.3
        b = round(int(t * 2) / 2, 2)
        buckets[b] = buckets.get(b, 0) + size
    return [[t, round(v, 1)] for t, v in sorted(buckets.items())]


SIGNAL_CACHE_DIR = ENGINE_DIR / "data" / "signal_cache"


def _signal_cache_path(media_path, start_s, duration_s):
    """缓存键：源文件身份（路径+大小+mtime）+选段。同源同区间
    迭代重渲不再重抽四路信号（效率审计B）；源文件一变即失效。"""
    try:
        st = Path(media_path).stat()
        ident = f"{Path(media_path).resolve()}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return None
    key = hashlib.sha256(
        f"{ident}|{start_s}|{duration_s}".encode()).hexdigest()
    return SIGNAL_CACHE_DIR / f"{key}.json"


def extract_signals(media_path, start_s=0.0, duration_s=None,
                    use_cache=True):
    """源片段 -> 与盲测信号缓存同口径的四路信号。

    rms 0.5s 中心点、laugh_feat 声学 0.25s、frame_diff packet
    运动代理 0.5s、extra_laugh_onsets YAMNet 笑声 onset（反应
    证据）。单路失败记 errors 不抛，其余照常返回。
    use_cache 时同源同区间命中磁盘缓存直接返回（errors 非空
    的结果不入缓存，避免把瞬时失败固化）。"""
    cache_path = _signal_cache_path(media_path, start_s, duration_s) \
        if use_cache else None
    if cache_path is not None and cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass  # 缓存损坏当未命中重抽
    import numpy as np
    signals = {"rms": None, "frame_diff": None, "laugh_feat": None,
               "extra_laugh_onsets": None, "errors": {}}
    try:
        a = _audio16k(media_path, start_s, duration_s)
        signals["rms"] = [
            [round(i / 16000 + 0.25, 2),
             round(float(np.sqrt(np.mean(a[i:i + 8000] ** 2))), 5)]
            for i in range(0, len(a) - 8000, 8000)]
        signals["laugh_feat"] = _laugh_features(a)
        try:
            from editing.laughter import laughter_onsets, laughter_series
            signals["extra_laugh_onsets"] = laughter_onsets(
                laughter_series(a))
        except Exception as exc:
            signals["errors"]["yamnet"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        signals["errors"]["audio"] = f"{type(exc).__name__}: {exc}"
    try:
        signals["frame_diff"] = _packet_motion(
            media_path, start_s, duration_s)
    except Exception as exc:
        signals["errors"]["frame_diff"] = f"{type(exc).__name__}: {exc}"
    if cache_path is not None and not signals["errors"]:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(signals, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    return signals


def _clean_segments(segments):
    out = []
    for seg in segments or []:
        text = str(seg.get("text", "")).replace("**", "").strip()
        if not text:
            continue
        item = {"start": float(seg["start"]), "end": float(seg["end"]),
                "text": text, "punct": seg.get("punct", "")}
        if seg.get("speaker") is not None:
            item["speaker"] = seg["speaker"]
        out.append(item)
    return out


def _top_fields(ranked_keys, pool_by_key):
    if not ranked_keys:
        return None
    cand = pool_by_key.get(ranked_keys[0]) or {}
    return {"at_s": cand.get("onset_s"), "anchor_s": cand.get("anchor_s"),
            "proposition": cand.get("proposition"),
            "top3_at_s": [(pool_by_key.get(k) or {}).get("onset_s")
                          for k in ranked_keys[:3]]}


def _diff(production_at_s, shadow_at_s):
    if production_at_s is None or shadow_at_s is None:
        return {"delta_s": None, "abs_delta_s": None, "same_peak": None}
    delta = round(float(shadow_at_s) - float(production_at_s), 2)
    return {"delta_s": delta, "abs_delta_s": abs(delta),
            "same_peak": abs(delta) <= SAME_PEAK_TOL_S}


def _base_record(clip_id, source, template, category, duration_s,
                 production_at_s, production_text):
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clip_id": clip_id, "source": source, "template": template,
        "category": category, "duration_s": duration_s,
        "production": {"method": "B1", "at_s": production_at_s,
                       "text": production_text or ""},
        "shadow": {"method": "v4_single_judge", "status": "pending",
                   "at_s": None, "anchor_s": None, "proposition": None,
                   "confidence": None, "abstain": None, "top3_at_s": []},
        "dual": {"agreement": "unknown", "abstain_signal": None,
                 "judges_called": 0, "decision": None},
        "diff": _diff(production_at_s, None),
    }


def _judge_and_fill(record, result, judge_a, judge_b, duration_s,
                    desc, seed):
    """A 单判定影子秒；B 只比对出分歧信号。judge 失败不抛。"""
    pool = result.get("rerank_pool") or result.get("candidates") or []
    pool_by_key = {_v4._candidate_key(c): c for c in pool}
    judges, errors = {}, {}
    for name, fn, sd in (("a", judge_a, seed), ("b", judge_b, seed + 7919)):
        if fn is None:
            continue
        record["dual"]["judges_called"] += 1
        try:
            judges[name] = _v4._judge_once(result, fn, duration_s, desc, sd)
        except Exception as exc:  # 影子失败不阻断生产
            errors[name] = f"{type(exc).__name__}: {exc}"
    record["dual"]["judge_errors"] = errors
    if not judges:
        record["shadow"]["status"] = "error"
        record["dual"]["decision"] = "all_judges_failed"
        return record
    primary_name = "a" if "a" in judges else "b"
    primary = judges[primary_name]
    top = _top_fields(primary["ranked_keys"], pool_by_key)
    parsed = primary["parsed"]
    abstain = bool(parsed["abstain"]) or (
        parsed["confidence"] is not None
        and parsed["confidence"] < _v4.LLM_MIN_CONFIDENCE)
    record["shadow"].update(
        status="abstain" if abstain else "ok",
        judge=primary_name, confidence=parsed["confidence"],
        abstain=abstain, **(top or {}))
    record["diff"] = _diff(record["production"]["at_s"],
                           record["shadow"]["at_s"])
    if len(judges) == 2:
        top_a = judges["a"]["ranked_keys"][0]
        top_b = judges["b"]["ranked_keys"][0]
        same = _v4._same_peak(top_a, top_b)
        weak = any(j["parsed"]["abstain"] or (
            j["parsed"]["confidence"] is not None
            and j["parsed"]["confidence"] < _v4.LLM_MIN_CONFIDENCE)
            for j in judges.values())
        record["dual"]["agreement"] = "same_peak" if same else "disagree"
        # 分歧/弱判读 = 弃权信号：标低置信不硬定，但影子秒保留对照
        record["dual"]["abstain_signal"] = bool(not same or weak)
        record["dual"]["decision"] = (
            "consensus" if same and not weak else "disagreement_signal")
    else:
        record["dual"]["decision"] = "single_judge_only"
    return record


def run_shadow(*, duration_s, segments=None, category="mixed",
               desc=None, production_at_s=None, production_text="",
               clip_id="", source="", template="",
               judge_a=None, judge_b=None, rms=None, frame_diff=None,
               laugh_feat=None, extra_laugh_onsets=None,
               media_path=None, media_start_s=0.0,
               log_path=None, write_log=True):
    """跑一轮 v4 影子定秒并落盘。永不抛异常（失败记 error）。

    segments 为成片相对秒分句 [{start,end,text}]。judge_a/b 为
    (packet, prompt)->ranking JSON 的 callable（agent 判读注入）；
    两者皆 None 时落 pending 记录待补判。返回 record（不含
    pending 的 packet/mapping 大字段，完整件在日志里）。
    """
    record = _base_record(clip_id, source, template, category,
                          duration_s, production_at_s, production_text)
    # 信号口径与盲测对齐：未注入的信号从源片段现提取
    # （RMS/帧差/laugh_feat/YAMNet 笑声），提取失败只记不阻断。
    if media_path and (rms is None or frame_diff is None
                       or laugh_feat is None
                       or extra_laugh_onsets is None):
        sig = extract_signals(media_path, media_start_s, duration_s)
        rms = rms if rms is not None else sig["rms"]
        frame_diff = frame_diff if frame_diff is not None \
            else sig["frame_diff"]
        laugh_feat = laugh_feat if laugh_feat is not None \
            else sig["laugh_feat"]
        extra_laugh_onsets = extra_laugh_onsets \
            if extra_laugh_onsets is not None \
            else sig["extra_laugh_onsets"]
        record["signals"] = {
            "source": "extracted_from_media",
            "n_rms": len(rms or []), "n_frame_diff": len(frame_diff or []),
            "n_laugh_feat": len(laugh_feat or []),
            "n_laugh_onsets": len(extra_laugh_onsets or []),
            "errors": sig["errors"]}
    else:
        record["signals"] = {
            "source": "injected" if any(
                x is not None for x in
                (rms, frame_diff, laugh_feat, extra_laugh_onsets))
            else "none",
            "n_rms": len(rms or []), "n_frame_diff": len(frame_diff or []),
            "n_laugh_feat": len(laugh_feat or []),
            "n_laugh_onsets": len(extra_laugh_onsets or []),
            "errors": {}}
    try:
        result = _v4.score_candidates_v4(
            duration_s, segments=_clean_segments(segments), rms=rms,
            frame_diff=frame_diff, laugh_feat=laugh_feat,
            category=category, desc=desc,
            extra_laugh_onsets=extra_laugh_onsets)
        record["subtype"] = result.get("subtype")
        record["pool_size"] = result.get("pool_size")
        pool = result.get("rerank_pool") or []
        if not pool:
            record["shadow"]["status"] = "no_candidates"
            record["dual"]["decision"] = "no_candidates"
        elif "romance_no_aligned_or_complete_span" in (
                result.get("abstain_reasons") or []):
            record["shadow"].update(status="abstain", abstain=True)
            record["dual"].update(agreement="unknown",
                                  abstain_signal=True,
                                  decision="structural_abstain")
        elif judge_a is None and judge_b is None:
            seed = _seed_for(clip_id, source)
            packet, mapping = _v4.build_packet_v4(
                result, duration_s=duration_s, desc=desc, seed=seed)
            record["shadow"]["status"] = "pending_judge"
            record["dual"]["decision"] = "awaiting_agent_judge"
            record["_pending"] = {
                "packet": packet, "prompt": _v4.render_prompt_v4(packet),
                "mapping_letters": mapping["letters"],
                "result_pool": pool, "seed": seed, "desc": desc}
        else:
            _judge_and_fill(record, result, judge_a, judge_b,
                            duration_s, desc, _seed_for(clip_id, source))
    except Exception as exc:  # 影子任何失败都不阻断生产
        record["shadow"]["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    if write_log:
        try:
            record["log_path"] = append_shadow_log(record, log_path)
        except Exception as exc:
            record["log_error"] = f"{type(exc).__name__}: {exc}"
    return {k: v for k, v in record.items() if k != "_pending"}


def _seed_for(clip_id, source):
    digest = hashlib.sha256(f"{clip_id}|{source}".encode()).hexdigest()
    return int(digest[:8], 16)


def complete_pending_shadow(log_path=None, clip_id=None,
                            judge_a=None, judge_b=None):
    """补判日志里最近一条 pending 记录，追加完成记录并返回。

    agent 出片后拿 pending prompt 判读时走这里：judge 注入同
    run_shadow。无 pending / 无 judge 时抛 ValueError（调用方是
    agent 补判动作，不是生产路径，失败要显式）。"""
    if judge_a is None and judge_b is None:
        raise ValueError("补判须注入 judge_a 或 judge_b")
    path = resolve_log_path(log_path)
    pending = None
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("shadow", {}).get("status") == "pending_judge" \
                    and (clip_id is None or rec.get("clip_id") == clip_id):
                pending = rec
    if pending is None:
        raise ValueError(f"日志 {path} 无 pending_judge 记录"
                         f"（clip_id={clip_id}）")
    pend = pending["_pending"]
    result = {"rerank_pool": pend["result_pool"],
              "subtype": pending.get("subtype")}
    record = {k: v for k, v in pending.items() if k != "_pending"}
    record["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record["completed_from_pending"] = True
    _judge_and_fill(record, result, judge_a, judge_b,
                    pending.get("duration_s"), pend.get("desc"),
                    pend.get("seed") or 0)
    record["log_path"] = append_shadow_log(record, log_path)
    return record


def judge_from_ranking_file(path):
    """CLI 补判注入：agent 读 pending prompt 判读后把 ranking JSON
    写文件，本函数把它包成 judge callable（packet/prompt 忽略，
    解析校验仍走 v4 parse，非法排名显式报错不伪造）。"""
    text = Path(path).expanduser().read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"ranking 文件为空: {path}")
    return lambda packet, prompt: text


def _read_shadow_log(log_path=None):
    path = resolve_log_path(log_path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def pending_shadow_record(log_path=None, clip_id=None):
    """最近一条 pending_judge 记录（含 _pending prompt/packet），
    供 CLI shadow-pending 给 agent 判读；无则 None。"""
    found = None
    for rec in _read_shadow_log(log_path):
        if rec.get("shadow", {}).get("status") == "pending_judge" \
                and (clip_id is None or rec.get("clip_id") == clip_id):
            found = rec
    return found


def latest_shadow_record(log_path=None, clip_id=None):
    """某 clip 最近一条影子记录（补判完成件优先于 pending：
    同 clip 后追加的完成记录覆盖先前 pending）。打包时用它把
    meta 里的 pending 影子换成已补判结果。无则 None。"""
    found = None
    for rec in _read_shadow_log(log_path):
        if clip_id is None or rec.get("clip_id") == clip_id:
            found = {k: v for k, v in rec.items() if k != "_pending"}
    return found


def format_shadow_line(shadow):
    """QC/确认包展示一行：B1 vs 影子差异 + 双判信号。"""
    if not shadow:
        return "高光影子（v4单判）：未记录"
    if shadow.get("enabled") is False or \
            shadow.get("shadow", {}).get("status") == "disabled":
        return "高光影子（v4单判）：已由开关关闭"
    sh = shadow.get("shadow") or {}
    prod = shadow.get("production") or {}
    dual = shadow.get("dual") or {}
    diff = shadow.get("diff") or {}
    status = sh.get("status")
    if status in ("ok", "abstain"):
        delta = diff.get("delta_s")
        delta_txt = f"{delta:+.2f}s" if delta is not None else "—"
        same = "同峰" if diff.get("same_peak") else "异峰"
        signal = ("双判分歧弃权信号" if dual.get("abstain_signal")
                  else "双判一致" if dual.get("agreement") == "same_peak"
                  else "单判无双判对照")
        return (f"高光影子（v4单判）：{sh.get('at_s')}s"
                f"「{sh.get('proposition') or ''}」vs 生产B1 "
                f"{prod.get('at_s')}s，差 {delta_txt}（{same}）；{signal}"
                f"{'；影子弃权' if sh.get('abstain') else ''}")
    return (f"高光影子（v4单判）：{status or '未记录'}"
            f"（生产B1 {prod.get('at_s')}s 不受影响）")
