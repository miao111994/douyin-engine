"""rea 深度拆解 -> 对标学习环（不是成片审计/QC）。

定位：对标样本入选后触发 rea 深拆（切镜 / OCR字幕样式时间轴 /
人声BGM分离），结果经 teardown.rea_adapter 映射写入 benchmark
teardowns 库，模板/参数学习经 learning_params() 读取聚合参数。

单条约 350s（约 8 倍实时），所以走异步抽查队列：入选只 enqueue
（毫秒级，不阻塞出片流水线），process_queue 由独立调用/排程每次
限量消费（默认 1 条）。判定层（实拍/AI、TTS、花字）只进证据文件
待确认，绝不进 entry / rea_deep / 学习参数。
"""
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from benchmark.library import TeardownLibrary

ENGINE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE = ENGINE_DIR / "data" / "rea_deep_queue.jsonl"
DEFAULT_EVIDENCE_DIR = ENGINE_DIR / "benchmark" / "rea_evidence"
# 抽查上限：单条 ~350s，一轮默认只消费 1 条，防拖垮共享 CPU
DEFAULT_LIMIT = 1


def _load_jobs(queue_path):
    queue_path = Path(queue_path)
    if not queue_path.exists():
        return []
    return [json.loads(line) for line in
            queue_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _save_jobs(queue_path, jobs):
    queue_path = Path(queue_path)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n"
                           for j in jobs), encoding="utf-8")
    tmp.replace(queue_path)


def _job_key(meta):
    return meta.get("aweme_id") or meta.get("source_url")


def enqueue_selected(meta, video_path, queue_path=DEFAULT_QUEUE,
                     reason="benchmark_selected", breakdown_path=None):
    """对标样本入选后触发：只入队不深拆，立即返回（不阻塞出片）。

    meta 须含 creator/tier/route_tags/work_title/source_url（入库必填）。
    breakdown_path 仅供已有产物干跑/复用，正常入选留空、消费时真跑。
    同 aweme_id/source_url 已 pending/done 不重复入队。
    """
    jobs = _load_jobs(queue_path)
    key = _job_key(meta)
    for job in jobs:
        if _job_key(job["meta"]) == key and job["status"] in (
                "pending", "running", "done"):
            return {"enqueued": False, "reason": f"already_{job['status']}",
                    "key": key}
    job = {
        "meta": meta, "video_path": str(video_path),
        "breakdown_path": str(breakdown_path) if breakdown_path else None,
        "reason": reason, "status": "pending",
        "enqueued_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "finished_at": None, "error": None, "evidence_path": None,
    }
    jobs.append(job)
    _save_jobs(queue_path, jobs)
    return {"enqueued": True, "key": key, "pending": sum(
        1 for j in jobs if j["status"] == "pending")}


def _rea_deep_params(mapped):
    """确定性三模块 -> 学习参数。判定/花字/moments 一律不进。"""
    entry, evidence = mapped["entry"], mapped["evidence"]
    timeline = evidence.get("subtitle_timeline") or []
    cues_dur = [c["t1"] - c["t0"] for c in timeline
                if c.get("t0") is not None and c.get("t1") is not None]
    shots = evidence.get("shots") or []
    shot_dur = [s["end"] - s["start"] for s in shots
                if s.get("start") is not None and s.get("end") is not None]
    return {
        "source": "rea-video三模块(切镜/OCR字幕/分离)",
        "pinned_commit": evidence.get("pinned_commit"),
        "shot_count": len(shots),
        "cuts_s": entry.get("pacing_cuts"),
        "avg_shot_s": (round(statistics.mean(shot_dur), 3)
                       if shot_dur else None),
        "subtitle_style": entry.get("subtitle_style"),
        "subtitle_cues": len(timeline),
        "subtitle_cue_median_s": (round(statistics.median(cues_dur), 3)
                                  if cues_dur else None),
        "subtitle_timeline": timeline,
        "bgm_tempo_bpm": (evidence.get("bgm") or {}).get("tempo_bpm"),
        "stems_ok": (evidence.get("stems") or {}).get("ok"),
    }


def process_queue(queue_path=DEFAULT_QUEUE, library=None,
                  evidence_dir=DEFAULT_EVIDENCE_DIR, limit=DEFAULT_LIMIT,
                  runner=None):
    """消费深拆队列（抽查限量）。runner 可注入便于测试/干跑；
    默认 teardown.rea_adapter.run_rea_decompose 真跑（~350s/条）。
    失败记 error 并标 failed，不静默降级、不写半成品入库。"""
    if library is None:
        cfg = json.loads((ENGINE_DIR / "config.json").read_text(
            encoding="utf-8"))
        library = TeardownLibrary(ENGINE_DIR / cfg["benchmark"]["teardowns"])
    if runner is None:
        from teardown.rea_adapter import run_rea_decompose
        runner = run_rea_decompose
    from teardown.rea_adapter import map_breakdown_file

    jobs = _load_jobs(queue_path)
    results = []
    for job in jobs:
        if len(results) >= limit:
            break
        if job["status"] != "pending":
            continue
        job["status"] = "running"
        _save_jobs(queue_path, jobs)
        try:
            if job.get("breakdown_path"):
                breakdown = Path(job["breakdown_path"])
            else:
                key = _job_key(job["meta"]) or Path(job["video_path"]).stem
                out_dir = Path(evidence_dir) / str(key) / "rea_out"
                breakdown = runner(job["video_path"], out_dir)
            mapped = map_breakdown_file(breakdown, job["meta"])
            entry = dict(mapped["entry"])
            entry["rea_deep"] = _rea_deep_params(mapped)
            if entry["rea_deep"]["bgm_tempo_bpm"]:
                entry["bgm_beat_s"] = round(
                    60.0 / entry["rea_deep"]["bgm_tempo_bpm"], 3)
            saved, created = library.upsert(entry)
            # 证据包（含判定待确认）单独落盘，不进学习参数
            key = _job_key(job["meta"]) or Path(job["video_path"]).stem
            ev_path = Path(evidence_dir) / f"{key}.json"
            ev_path.parent.mkdir(parents=True, exist_ok=True)
            ev_path.write_text(json.dumps(
                {"meta": job["meta"], "evidence": mapped["evidence"]},
                ensure_ascii=False, indent=2), encoding="utf-8")
            job.update(status="done", error=None,
                       evidence_path=str(ev_path),
                       finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            results.append({"key": key, "status": "done",
                            "created": created,
                            "subtitle_style": saved.get("subtitle_style"),
                            "evidence_path": str(ev_path)})
        except Exception as exc:  # 记账不吞错
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                       finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            results.append({"key": _job_key(job["meta"]),
                            "status": "failed", "error": job["error"]})
        _save_jobs(queue_path, jobs)
    return {"processed": results,
            "pending_left": sum(1 for j in jobs if j["status"] == "pending")}


def learning_params(library, route_tag=None):
    """模板/参数学习读取口：聚合已深拆样本的确定性参数。

    只读 rea_deep（切镜节奏/字幕样式与句长/BGM tempo），判定层
    待确认不在库中、天然不参与。无深拆样本时 n=0，不编造默认值。
    """
    entries = [e for e in library.query(route_tag=route_tag)
               if e.get("rea_deep")]
    tempos = [e["rea_deep"]["bgm_tempo_bpm"] for e in entries
              if e["rea_deep"].get("bgm_tempo_bpm")]
    avg_shots = [e["rea_deep"]["avg_shot_s"] for e in entries
                 if e["rea_deep"].get("avg_shot_s")]
    cue_meds = [e["rea_deep"]["subtitle_cue_median_s"] for e in entries
                if e["rea_deep"].get("subtitle_cue_median_s")]
    styles = Counter(e["rea_deep"]["subtitle_style"] for e in entries
                     if e["rea_deep"].get("subtitle_style"))
    return {
        "route_tag": route_tag,
        "n_deep": len(entries),
        "aweme_ids": [e.get("aweme_id") for e in entries],
        "bgm_tempo_bpm_median": (statistics.median(tempos)
                                 if tempos else None),
        "avg_shot_s_median": (statistics.median(avg_shots)
                              if avg_shots else None),
        "subtitle_cue_median_s": (statistics.median(cue_meds)
                                  if cue_meds else None),
        "subtitle_styles": dict(styles.most_common()),
        "per_work": [{
            "aweme_id": e.get("aweme_id"), "creator": e["creator"],
            "cuts_s": e["rea_deep"].get("cuts_s"),
            "subtitle_style": e["rea_deep"].get("subtitle_style"),
            "bgm_tempo_bpm": e["rea_deep"].get("bgm_tempo_bpm"),
        } for e in entries],
    }
