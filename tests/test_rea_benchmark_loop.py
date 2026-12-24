import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.library import TeardownLibrary
from benchmark.rea_loop import (enqueue_selected, learning_params,
                                process_queue)
from tests.test_rea_adapter import FIXTURE, META


class TestReaBenchmarkLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.queue = root / "queue.jsonl"
        self.lib = TeardownLibrary(root / "teardowns.jsonl")
        self.evidence = root / "evidence"
        self.breakdown = root / "breakdown.json"
        self.breakdown.write_text(json.dumps(FIXTURE), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _enqueue(self):
        return enqueue_selected(META, "/tmp/fake.mp4",
                                queue_path=self.queue,
                                breakdown_path=self.breakdown)

    def test_enqueue_dedup_and_process_ingest(self):
        self.assertTrue(self._enqueue()["enqueued"])
        self.assertFalse(self._enqueue()["enqueued"])  # 不重复入队
        out = process_queue(queue_path=self.queue, library=self.lib,
                            evidence_dir=self.evidence,
                            runner=lambda *a: self.fail("干跑不应真跑"))
        self.assertEqual(out["processed"][0]["status"], "done")
        self.assertEqual(out["pending_left"], 0)
        entries = self.lib.load()
        self.assertEqual(len(entries), 1)
        deep = entries[0]["rea_deep"]
        self.assertEqual(deep["shot_count"], 2)
        self.assertEqual(deep["bgm_tempo_bpm"], 136.0)
        self.assertEqual(entries[0]["pacing_cuts"], [1.667])
        self.assertAlmostEqual(entries[0]["bgm_beat_s"], 60 / 136, places=3)

    def test_judgment_never_in_library_or_params(self):
        self._enqueue()
        process_queue(queue_path=self.queue, library=self.lib,
                      evidence_dir=self.evidence)
        blob = json.dumps(self.lib.load(), ensure_ascii=False)
        self.assertNotIn("ai_video", blob)
        self.assertNotIn("judgment", blob)
        params = learning_params(self.lib, route_tag="幽默")
        self.assertNotIn("ai_video", json.dumps(params))
        # 判定只在证据文件待确认
        ev = json.loads((self.evidence /
                         f"{META['aweme_id']}.json").read_text(
                             encoding="utf-8"))
        self.assertIn("待确认", ev["evidence"]
                      ["judgment_pending_confirmation"]["status"])

    def test_learning_params_aggregate(self):
        self._enqueue()
        process_queue(queue_path=self.queue, library=self.lib,
                      evidence_dir=self.evidence)
        params = learning_params(self.lib)
        self.assertEqual(params["n_deep"], 1)
        self.assertEqual(params["bgm_tempo_bpm_median"], 136.0)
        self.assertEqual(params["per_work"][0]["cuts_s"], [1.667])
        self.assertEqual(learning_params(self.lib, "浪漫")["n_deep"], 0)

    def test_upsert_merges_without_erasing(self):
        self.lib.add({**META, "hook_type": "命题句", "followers": 100,
                      "followers_source": "https://example.com"})
        self._enqueue()
        process_queue(queue_path=self.queue, library=self.lib,
                      evidence_dir=self.evidence)
        entries = self.lib.load()
        self.assertEqual(len(entries), 1)  # 合并不重复
        self.assertEqual(entries[0]["hook_type"], "命题句")  # 旧事实不被抹
        self.assertIsNotNone(entries[0]["rea_deep"])

    def test_process_limit_and_failure_recorded(self):
        meta2 = {**META, "aweme_id": "999", "work_title": "另一条",
                 "source_url": "https://www.douyin.com/video/999"}
        self._enqueue()
        enqueue_selected(meta2, "/tmp/fake2.mp4", queue_path=self.queue)
        def boom(*a):
            raise RuntimeError("decompose boom")
        out = process_queue(queue_path=self.queue, library=self.lib,
                            evidence_dir=self.evidence, limit=1, runner=boom)
        self.assertEqual(len(out["processed"]), 1)  # 抽查限量
        self.assertEqual(out["pending_left"], 1)
        out2 = process_queue(queue_path=self.queue, library=self.lib,
                             evidence_dir=self.evidence, limit=1, runner=boom)
        self.assertEqual(out2["processed"][0]["status"], "failed")
        self.assertIn("boom", out2["processed"][0]["error"])
        self.assertEqual(len(self.lib.load()), 1)  # 失败不写半成品


def _mp_enqueue(queue_path, meta, breakdown, barrier, results):
    barrier.wait(timeout=10)
    out = enqueue_selected(meta, "/tmp/fake.mp4", queue_path=queue_path,
                           breakdown_path=breakdown)
    results.put(out["enqueued"])


def _mp_consume(queue_path, lib_path, evidence, cpu_lock, breakdown,
                count_file, barrier, results, sleep_s=0.6,
                started_file=None):
    def runner(video_path, out_dir):
        with open(count_file, "a", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\n")
        if started_file:
            Path(started_file).write_text("started", encoding="utf-8")
        time.sleep(sleep_s)
        return Path(breakdown)
    if barrier is not None:
        barrier.wait(timeout=10)
    out = process_queue(queue_path=queue_path,
                        library=TeardownLibrary(lib_path),
                        evidence_dir=evidence, limit=1, runner=runner,
                        cpu_lock_path=cpu_lock)
    results.put(out)


class TestReaQueueCrossProcess(unittest.TestCase):
    """P1：队列跨进程认领。临时目录 + 假 runner + 真双进程。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root
        self.queue = root / "queue.jsonl"
        self.lib_path = root / "teardowns.jsonl"
        self.lib = TeardownLibrary(self.lib_path)
        self.evidence = root / "evidence"
        self.cpu_lock = root / "locks" / "cpu-heavy.lock"
        self.breakdown = root / "breakdown.json"
        self.breakdown.write_text(json.dumps(FIXTURE), encoding="utf-8")
        self.ctx = multiprocessing.get_context("fork")

    def tearDown(self):
        self.tmp.cleanup()

    def _jobs(self):
        return [json.loads(line) for line in
                self.queue.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def _write_job(self, **over):
        job = {"meta": META, "video_path": "/tmp/fake.mp4",
               "breakdown_path": str(self.breakdown),
               "reason": "benchmark_selected", "status": "pending",
               "enqueued_at": "2026-12-24T10:00:00",
               "finished_at": None, "error": None, "evidence_path": None}
        job.update(over)
        self.queue.write_text(json.dumps(job, ensure_ascii=False) + "\n",
                              encoding="utf-8")
        return job

    def _process(self, runner=None):
        return process_queue(
            queue_path=self.queue, library=self.lib,
            evidence_dir=self.evidence, limit=1,
            runner=runner or (lambda *a: self.fail("干跑不应真跑")),
            cpu_lock_path=self.cpu_lock)

    def test_concurrent_enqueue_same_work_only_one(self):
        barrier = self.ctx.Barrier(4)
        results = self.ctx.Queue()
        procs = [self.ctx.Process(
            target=_mp_enqueue,
            args=(str(self.queue), META, str(self.breakdown),
                  barrier, results)) for _ in range(4)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=20)
            self.assertEqual(p.exitcode, 0)
        got = [results.get(timeout=5) for _ in procs]
        self.assertEqual(got.count(True), 1)
        self.assertEqual(len(self._jobs()), 1)

    def test_concurrent_consume_same_job_runs_once(self):
        enqueue_selected(META, "/tmp/fake.mp4", queue_path=self.queue)
        count = self.root / "runs.txt"
        barrier = self.ctx.Barrier(2)
        results = self.ctx.Queue()
        procs = [self.ctx.Process(
            target=_mp_consume,
            args=(str(self.queue), str(self.lib_path),
                  str(self.evidence), str(self.cpu_lock),
                  str(self.breakdown), str(count), barrier, results))
            for _ in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)
            self.assertEqual(p.exitcode, 0)
        outs = [results.get(timeout=5) for _ in procs]
        self.assertEqual(
            len(count.read_text(encoding="utf-8").splitlines()), 1)
        self.assertEqual(sum(len(o["processed"]) for o in outs), 1)
        job = self._jobs()[0]
        self.assertEqual(job["status"], "done")
        self.assertTrue(job["started_at"])
        self.assertIsInstance(job["worker_pid"], int)
        self.assertTrue(job["finished_at"])

    def test_enqueue_during_rea_not_blocked_and_not_clobbered(self):
        enqueue_selected(META, "/tmp/fake.mp4", queue_path=self.queue)
        count = self.root / "runs.txt"
        started = self.root / "started.txt"
        results = self.ctx.Queue()
        proc = self.ctx.Process(
            target=_mp_consume,
            args=(str(self.queue), str(self.lib_path),
                  str(self.evidence), str(self.cpu_lock),
                  str(self.breakdown), str(count), None, results, 2.5,
                  str(started)))
        proc.start()
        deadline = time.time() + 10
        while not started.exists() and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(started.exists(), "消费者未进入 rea 执行段")
        meta2 = {**META, "aweme_id": "999", "work_title": "另一条",
                 "source_url": "https://www.douyin.com/video/999"}
        t0 = time.time()
        out = enqueue_selected(meta2, "/tmp/fake2.mp4",
                               queue_path=self.queue)
        elapsed = time.time() - t0
        self.assertTrue(out["enqueued"])
        self.assertLess(elapsed, 1.0, "enqueue 不应等 rea 完成")
        proc.join(timeout=30)
        self.assertEqual(proc.exitcode, 0)
        results.get(timeout=5)
        jobs = self._jobs()
        self.assertEqual(len(jobs), 2, "写回不得覆盖执行期间新入队任务")
        by_id = {j["meta"]["aweme_id"]: j["status"] for j in jobs}
        self.assertEqual(by_id[META["aweme_id"]], "done")
        self.assertEqual(by_id["999"], "pending")

    def test_stale_running_dead_pid_recovered(self):
        self._write_job(status="running", worker_pid=_dead_pid(),
                        started_at=datetime.now().isoformat(
                            timespec="seconds"))
        out = self._process()
        self.assertEqual(out["processed"][0]["status"], "done")
        job = self._jobs()[0]
        self.assertEqual(job["status"], "done")
        self.assertTrue(job["recovered_at"])
        self.assertIn("pid", job["recovery_reason"])

    def test_stale_running_timeout_even_if_pid_alive(self):
        old = datetime.now() - timedelta(hours=3)
        self._write_job(status="running", worker_pid=os.getpid(),
                        started_at=old.isoformat(timespec="seconds"))
        out = self._process()
        self.assertEqual(out["processed"][0]["status"], "done")
        self.assertIn("timeout", self._jobs()[0]["recovery_reason"])

    def test_legacy_running_without_pid_recovered(self):
        self._write_job(status="running")
        out = self._process()
        self.assertEqual(out["processed"][0]["status"], "done")

    def test_active_running_not_recovered(self):
        self._write_job(
            status="running", worker_pid=os.getpid(),
            started_at=datetime.now().isoformat(timespec="seconds"))
        out = self._process()
        self.assertEqual(out["processed"], [])
        self.assertEqual(out["pending_left"], 0)
        self.assertEqual(self._jobs()[0]["status"], "running")

    def test_failed_status_auditable(self):
        enqueue_selected(META, "/tmp/fake.mp4", queue_path=self.queue)

        def boom(*a):
            raise RuntimeError("decompose boom")
        out = self._process(runner=boom)
        self.assertEqual(out["processed"][0]["status"], "failed")
        job = self._jobs()[0]
        self.assertEqual(job["status"], "failed")
        self.assertIn("boom", job["error"])
        self.assertTrue(job["started_at"])
        self.assertEqual(job["worker_pid"], os.getpid())
        self.assertTrue(job["finished_at"])


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


if __name__ == "__main__":
    unittest.main()
