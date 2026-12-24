"""rea 深度拆解 -> 对标学习环（不是成片审计/QC）。

定位：对标样本入选后触发 rea 深拆（切镜 / OCR字幕样式时间轴 /
人声BGM分离），结果经 teardown.rea_adapter 映射写入 benchmark
teardowns 库，模板/参数学习经 learning_params() 读取聚合参数。

单条约 350s（约 8 倍实时），所以走异步抽查队列：入选只 enqueue
（毫秒级，不阻塞出片流水线），process_queue 由独立调用/排程每次
限量消费（默认 1 条）。判定层（实拍/AI、TTS、花字）只进证据文件
待确认，绝不进 entry / rea_deep / 学习参数。

CPU 重任务锁（P0-2）：process_queue 持跨进程锁消费（与 CLI edit/
本地 ASR/GTCRN 串行），enqueue/learning_params 纯 I/O 不拿 CPU 锁。
锁路径：显式 cpu_lock_path > 环境/config 统一配置 > 队列文件同级
locks/（生产队列在 data/ 时即 data/locks/，测试临时队列时锁也
落临时目录）。

队列跨进程认领（P1）：独立队列文件锁（fcntl.flock，锁文件在队列
同级 locks/<队列名>.lock）只保护读/去重/认领/写回小段；rea 执行
期间释放队列锁（仍持 CPU 锁），enqueue 不等 rea 完成，写回时在
队列锁内重读后只更新本任务，不覆盖执行期间新入队的任务。
全局锁顺序：CPU 重任务锁 > rea 队列锁 > library 锁 > publish
registry 锁 > snapshots 锁，禁止反向；本模块认领段不碰 library，
入库时已释放队列锁，两锁不嵌套。

running 遗留恢复口径（认领段内、已持 CPU 锁时判定）：记录
started_at 与 worker_pid；worker_pid 缺失/非法/进程不存在 ->
恢复 pending（reason=worker_pid_not_alive）；PID 尚存活但
started_at 距今超过 RUNNING_STALE_SECONDS（单条 rea 约
350–700s，阈值取 2 小时，覆盖慢机与 PID 复用）-> 恢复 pending
（reason=started_at_timeout）；PID 存活且未超时 -> 活跃任务，
不误改 pending、不重复执行。恢复留 recovered_at/recovery_reason
审计字段。
"""
import copy
import fcntl
import json
import os
import statistics
import tempfile
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from benchmark.library import TeardownLibrary

ENGINE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE = ENGINE_DIR / "data" / "rea_deep_queue.jsonl"
DEFAULT_EVIDENCE_DIR = ENGINE_DIR / "benchmark" / "rea_evidence"
# 抽查上限：单条 ~350s，一轮默认只消费 1 条，防拖垮共享 CPU
DEFAULT_LIMIT = 1
# running 遗留超时阈值：单条 rea 约 350–700s，2 小时仍未结束
# 视为 worker 已挂死或 PID 已被复用，可恢复（见模块头口径）。
RUNNING_STALE_SECONDS = 2 * 60 * 60


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


@contextmanager
def _queue_lock(queue_path):
    """队列文件锁：只包读/去重/认领/写回小段，禁止跨 rea 执行持有。

    锁文件放队列同级 locks/（测试临时队列时随临时目录隔离）；
    锁文件不删除，避免删文件竞态导致两进程锁不同 inode。
    """
    queue_path = Path(queue_path)
    lock_path = queue_path.parent / "locks" / (queue_path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _load_jobs(queue_path):
    queue_path = Path(queue_path)
    if not queue_path.exists():
        return []
    return [json.loads(line) for line in
            queue_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _save_jobs(queue_path, jobs):
    """同目录唯一临时文件 + os.replace 原子写回。调用方须持队列锁。"""
    queue_path = Path(queue_path)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(queue_path.parent),
        prefix=queue_path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(j, ensure_ascii=False) + "\n"
                             for j in jobs))
        os.replace(tmp_name, queue_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _job_key(meta):
    return meta.get("aweme_id") or meta.get("source_url")


def enqueue_selected(meta, video_path, queue_path=DEFAULT_QUEUE,
                     reason="benchmark_selected", breakdown_path=None):
    """对标样本入选后触发：只入队不深拆，立即返回（不阻塞出片）。

    meta 须含 creator/tier/route_tags/work_title/source_url（入库必填）。
    breakdown_path 仅供已有产物干跑/复用，正常入选留空、消费时真跑。
    同 aweme_id/source_url 已 pending/done 不重复入队。
    """
    key = _job_key(meta)
    # 队列锁内读/去重/写回：并发同作品只入一条；不拿 CPU 锁，
    # rea 执行期间队列锁已释放，入队不等深拆完成。
    with _queue_lock(queue_path):
        jobs = _load_jobs(queue_path)
        for job in jobs:
            if _job_key(job["meta"]) == key and job["status"] in (
                    "pending", "running", "done"):
                return {"enqueued": False,
                        "reason": f"already_{job['status']}", "key": key}
        job = {
            "job_id": uuid.uuid4().hex,
            "meta": meta, "video_path": str(video_path),
            "breakdown_path": (str(breakdown_path)
                               if breakdown_path else None),
            "reason": reason, "status": "pending",
            "enqueued_at": _now_iso(),
            "started_at": None, "worker_pid": None,
            "finished_at": None, "error": None, "evidence_path": None,
            "recovered_at": None, "recovery_reason": None,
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
                  runner=None, cpu_lock_path=None):
    """消费深拆队列（抽查限量）。runner 可注入便于测试/干跑；
    默认 teardown.rea_adapter.run_rea_decompose 真跑（~350s/条）。
    失败记 error 并标 failed，不静默降级、不写半成品入库。
    持 CPU 重任务锁全程消费；锁内才读队列，等锁期间新入队的
    任务不会被旧快照覆盖。"""
    from runtime.resource_lock import (configured_cpu_lock_path,
                                       cpu_heavy_lock)
    lock_path = cpu_lock_path or configured_cpu_lock_path()
    if lock_path is None:
        lock_path = (Path(queue_path).expanduser().resolve().parent
                     / "locks" / "cpu-heavy.lock")
    with cpu_heavy_lock(lock_path):
        return _process_queue_locked(
            queue_path=queue_path, library=library,
            evidence_dir=evidence_dir, limit=limit, runner=runner)


def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _recover_stale_running(jobs):
    """遗留 running 恢复（调用方须持队列锁且已持 CPU 锁）。

    口径见模块头：PID 不存活 -> 恢复；PID 存活但 started_at
    超时 -> 恢复；PID 存活且未超时 -> 活跃，不动。返回是否有改动。
    """
    changed = False
    now = datetime.now()
    for job in jobs:
        if job.get("status") != "running":
            continue
        if not _pid_alive(job.get("worker_pid")):
            reason = "worker_pid_not_alive"
        else:
            try:
                started = datetime.fromisoformat(job.get("started_at") or "")
            except ValueError:
                continue  # PID 存活但无可判时间：按活跃处理，不误改
            if (now - started).total_seconds() <= RUNNING_STALE_SECONDS:
                continue
            reason = "started_at_timeout"
        job.update(status="pending", recovered_at=_now_iso(),
                   recovery_reason=reason)
        changed = True
    return changed


def _claim_next(queue_path):
    """队列锁内恢复遗留 + 原子认领一条 pending，返回任务副本或 None。

    认领即落盘 running + started_at + worker_pid；释放队列锁后
    调用方才执行 rea。无可认领时返回 (None, pending_left)。
    """
    with _queue_lock(queue_path):
        jobs = _load_jobs(queue_path)
        changed = _recover_stale_running(jobs)
        claimed = None
        for job in jobs:
            if job.get("status") == "pending":
                if not job.get("job_id"):  # 存量任务补 id 便于写回定位
                    job["job_id"] = uuid.uuid4().hex
                job.update(status="running", started_at=_now_iso(),
                           worker_pid=os.getpid(), finished_at=None,
                           error=None)
                claimed = copy.deepcopy(job)
                changed = True
                break
        if changed:
            _save_jobs(queue_path, jobs)
        pending_left = sum(1 for j in jobs if j["status"] == "pending")
        return claimed, pending_left


def _writeback(queue_path, job_id, **fields):
    """队列锁内重读后只更新本任务写回，不覆盖期间新入队/他任务。

    返回写回后的 pending 数。任务已被外部移除时不复活它。
    """
    with _queue_lock(queue_path):
        jobs = _load_jobs(queue_path)
        for job in jobs:
            if job.get("job_id") == job_id:
                job.update(fields)
                break
        _save_jobs(queue_path, jobs)
        return sum(1 for j in jobs if j["status"] == "pending")


def _process_queue_locked(queue_path=DEFAULT_QUEUE, library=None,
                          evidence_dir=DEFAULT_EVIDENCE_DIR,
                          limit=DEFAULT_LIMIT, runner=None):
    if library is None:
        cfg = json.loads((ENGINE_DIR / "config.json").read_text(
            encoding="utf-8"))
        library = TeardownLibrary(ENGINE_DIR / cfg["benchmark"]["teardowns"])
    if runner is None:
        from teardown.rea_adapter import run_rea_decompose
        runner = run_rea_decompose
    from teardown.rea_adapter import map_breakdown_file

    results = []
    pending_left = 0
    if limit <= 0:
        with _queue_lock(queue_path):
            pending_left = sum(1 for j in _load_jobs(queue_path)
                               if j["status"] == "pending")
    while len(results) < limit:
        # CPU 锁（外层）> 队列锁（认领小段）；认领后释放队列锁
        job, pending_left = _claim_next(queue_path)
        if job is None:
            break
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
            # 入库（library 锁）在队列锁外完成；写回再取队列锁重读
            pending_left = _writeback(
                queue_path, job["job_id"], status="done", error=None,
                evidence_path=str(ev_path), finished_at=_now_iso())
            results.append({"key": key, "status": "done",
                            "created": created,
                            "subtitle_style": saved.get("subtitle_style"),
                            "evidence_path": str(ev_path)})
        except Exception as exc:  # 记账不吞错
            error = f"{type(exc).__name__}: {exc}"
            pending_left = _writeback(
                queue_path, job["job_id"], status="failed", error=error,
                finished_at=_now_iso())
            results.append({"key": _job_key(job["meta"]),
                            "status": "failed", "error": error})
    return {"processed": results, "pending_left": pending_left}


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
