"""JSONL 原子去重 P1 回归：双进程真并发（fork + Barrier 同步起跑）。

覆盖 benchmark/library.py 与 candqueue/publish_log.py：
同 key 并发写最终只有一条、已有非空字段不丢失、重复登记/快照只成功一次。
全部在临时目录隔离，不碰生产 data/。
"""
import json
import multiprocessing as mp
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "candqueue"))
import publish_log as pl  # noqa: E402
from benchmark.library import TeardownLibrary  # noqa: E402

ENTRY = {
    "creator": "示例博主", "tier": "waist", "route_tags": ["浪漫"],
    "work_title": "示例作品", "source_url": "https://www.douyin.com/video/123",
    "aweme_id": "123",
}
REG = {
    "work_id": "7000000000000000001",
    "published_at": "2026-12-21T19:30:00+08:00",
    "route_tags": ["幽默"], "score_parts": {"tier": 1.0},
    "followers_before": 3,
}
PREFILL = 3000  # 拉长读改写窗口，让无锁竞态可复现


def _worker(barrier, queue, kind, args):
    try:
        barrier.wait(timeout=15)
        if kind == "lib_add":
            path, entry = args
            TeardownLibrary(path).add(entry)
            queue.put(("ok", {}))
        elif kind == "lib_upsert":
            path, entry = args
            saved, created = TeardownLibrary(path).upsert(entry)
            queue.put(("ok", {"created": created,
                              "hook_type": saved.get("hook_type"),
                              "bgm_title": saved.get("bgm_title")}))
        elif kind == "register":
            path, record = args
            pl.register_publish(path, record)
            queue.put(("ok", {}))
        elif kind == "snapshot":
            reg, snap, row = args
            saved = pl.record_snapshot(reg, snap, row)
            queue.put(("ok", {"views": saved.get("views"),
                              "followers_gained": saved.get("followers_gained")}))
        else:  # pragma: no cover
            queue.put(("error", "unknown kind"))
    except Exception as exc:  # noqa: BLE001 - 结果回传父进程断言
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def run_pair(jobs):
    """两个独立进程 Barrier 同步起跑；超时视为死锁并杀掉。"""
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(len(jobs))
    queue = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(barrier, queue, kind, args))
             for kind, args in jobs]
    for p in procs:
        p.start()
    results = []
    try:
        for _ in jobs:
            results.append(queue.get(timeout=30))
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    return results


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def prefill_library(path):
    rows = [dict(ENTRY, creator=f"填充{i}", source_url=f"https://x/{i}",
                 aweme_id=str(100000 + i)) for i in range(PREFILL)]
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8")


class LibraryConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "teardowns.jsonl")

    def test_concurrent_add_same_key_only_one(self):
        prefill_library(self.path)
        results = run_pair([("lib_add", (self.path, dict(ENTRY))),
                            ("lib_add", (self.path, dict(ENTRY)))])
        self.assertEqual(sorted(r[0] for r in results), ["error", "ok"], results)
        mine = [r for r in read_jsonl(self.path) if r.get("aweme_id") == "123"]
        self.assertEqual(len(mine), 1)

    def test_concurrent_upsert_new_key_merges_both_fields(self):
        prefill_library(self.path)
        a = dict(ENTRY, hook_type="A钩子")
        b = dict(ENTRY, bgm_title="B曲")
        results = run_pair([("lib_upsert", (self.path, a)),
                            ("lib_upsert", (self.path, b))])
        self.assertEqual([r[0] for r in results], ["ok", "ok"], results)
        self.assertEqual(sorted(r[1]["created"] for r in results), [False, True])
        mine = [r for r in read_jsonl(self.path) if r.get("aweme_id") == "123"]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0]["hook_type"], "A钩子")
        self.assertEqual(mine[0]["bgm_title"], "B曲")

    def test_concurrent_upsert_existing_keeps_nonempty_fields(self):
        prefill_library(self.path)
        TeardownLibrary(self.path).add(dict(ENTRY, teardown_notes="原有笔记"))
        a = dict(ENTRY, hook_type="A钩子")
        b = dict(ENTRY, bgm_title="B曲")
        results = run_pair([("lib_upsert", (self.path, a)),
                            ("lib_upsert", (self.path, b))])
        self.assertEqual([r[0] for r in results], ["ok", "ok"], results)
        mine = [r for r in read_jsonl(self.path) if r.get("aweme_id") == "123"]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0]["hook_type"], "A钩子")
        self.assertEqual(mine[0]["bgm_title"], "B曲")
        self.assertEqual(mine[0]["teardown_notes"], "原有笔记")

    def test_upsert_new_branch_no_reentrant_deadlock_and_lock_file(self):
        lib = TeardownLibrary(self.path)
        saved, created = lib.upsert(dict(ENTRY))  # 新增分支内部走 add 路径
        self.assertTrue(created)
        self.assertEqual(saved["aweme_id"], "123")
        lock = Path(self.path + ".lock")
        self.assertTrue(lock.exists(), "锁文件应与数据文件同目录")
        self.assertEqual(lock.parent, Path(self.tmp.name))
        self.assertEqual(list(Path(self.tmp.name).glob("*.tmp")), [])


class PublishLogConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reg = str(Path(self.tmp.name) / "registry.jsonl")
        self.snap = str(Path(self.tmp.name) / "snapshots.jsonl")

    def _prefill_registry(self):
        rows = [dict(REG, work_id=str(8000000000000000000 + i))
                for i in range(PREFILL)]
        Path(self.reg).write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def _prefill_snapshots(self):
        rows = [{"work_id": str(8000000000000000000 + i), "checkpoint_h": 1,
                 "views": i} for i in range(PREFILL)]
        Path(self.snap).write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_concurrent_register_same_work_only_one(self):
        self._prefill_registry()
        results = run_pair([("register", (self.reg, dict(REG))),
                            ("register", (self.reg, dict(REG)))])
        self.assertEqual(sorted(r[0] for r in results), ["error", "ok"], results)
        mine = [r for r in read_jsonl(self.reg)
                if r["work_id"] == REG["work_id"]]
        self.assertEqual(len(mine), 1)

    def test_concurrent_snapshot_same_checkpoint_only_one(self):
        pl.register_publish(self.reg, dict(REG))
        self._prefill_snapshots()
        row = {"work_id": REG["work_id"], "checkpoint_h": 1, "views": 100}
        results = run_pair([("snapshot", (self.reg, self.snap, dict(row))),
                            ("snapshot", (self.reg, self.snap, dict(row)))])
        self.assertEqual(sorted(r[0] for r in results), ["error", "ok"], results)
        mine = [r for r in read_jsonl(self.snap)
                if r["work_id"] == REG["work_id"] and not r.get("anomaly")]
        self.assertEqual(len(mine), 1)

    def test_concurrent_supplements_keep_both_fields(self):
        pl.register_publish(self.reg, dict(REG))
        self._prefill_snapshots()
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": REG["work_id"], "checkpoint_h": 24,
                            "views": None, "likes": 40})
        a = {"work_id": REG["work_id"], "checkpoint_h": 24, "views": 9000}
        b = {"work_id": REG["work_id"], "checkpoint_h": 24,
             "followers_total": 21}
        results = run_pair([("snapshot", (self.reg, self.snap, a)),
                            ("snapshot", (self.reg, self.snap, b))])
        self.assertEqual([r[0] for r in results], ["ok", "ok"], results)
        mine = [r for r in read_jsonl(self.snap)
                if r["work_id"] == REG["work_id"] and r["checkpoint_h"] == 24]
        last = mine[-1]
        self.assertEqual(last["views"], 9000)
        self.assertEqual(last["followers_gained"], 18)
        self.assertEqual(last["likes"], 40)

    def test_independent_lock_files_same_directory(self):
        pl.register_publish(self.reg, dict(REG))
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": REG["work_id"], "checkpoint_h": 1,
                            "views": 1})
        for data in (self.reg, self.snap):
            lock = Path(data + ".lock")
            self.assertTrue(lock.exists(), f"{data} 应有独立锁文件")
            self.assertEqual(lock.parent, Path(self.tmp.name))
        self.assertNotEqual(Path(self.reg + ".lock"), Path(self.snap + ".lock"))


if __name__ == "__main__":
    unittest.main()
