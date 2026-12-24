"""DouyinGuard 跨进程护栏回归测试（P0-1）。

全部用假请求/临时目录，不发真实抖音网络请求，不碰生产 data/。
验收口径：
- 两独立进程并发时最多一个受护作用域活动（daily_budget 关闭时也一样）；
- daily_budget=1 并发最多放行一次且计数不丢失；
- 同作品快照并发只产生一个请求，另一个得缓存或明确拒绝；
- 进程退出/被杀后锁自动释放；
- 状态锁不持有到网络结束（作用域活动期间 record_external 可完成）；
- 记账单位口径以测试锁定（见 sourcing/guard.py 模块 docstring）。
"""
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from sourcing.guard import DouyinGuard, GuardDenied

ENGINE_DIR = Path(__file__).resolve().parent.parent
CTX = mp.get_context("fork")


def make_guard(tmp, **kw):
    kw.setdefault("min_interval_s", 0)
    kw.setdefault("max_interval_s", 0)
    return DouyinGuard(Path(tmp) / "guard.json", **kw)


def _scope_worker(state_path, active, peak, ran, budget):
    guard = DouyinGuard(state_path, daily_budget=budget,
                        min_interval_s=0, max_interval_s=0)
    try:
        with guard.request_scope("share", "detail", aweme_id="1"):
            with active.get_lock():
                active.value += 1
                peak.value = max(peak.value, active.value)
                ran.value += 1
            time.sleep(0.35)  # 假请求：作用域须全程串行化
            with active.get_lock():
                active.value -= 1
    except GuardDenied:
        pass


def _record_worker(state_path, n):
    guard = DouyinGuard(state_path, daily_budget=None,
                        min_interval_s=0, max_interval_s=0)
    for _ in range(n):
        guard.record_external("douyin_standalone", "fetch_manual_record",
                              reason="并发补记测试")


def _snapshot_worker(state_path, calls_path, results, idx):
    from sourcing.douyin_guest import DouyinGuestClient
    item = {
        "aweme_id": "42", "desc": "t",
        "author": {"nickname": "a"}, "music": {},
        "statistics": {"digg_count": 1, "comment_count": 2,
                       "share_count": 3, "collect_count": 4,
                       "play_count": 5},
        "text_extra": [], "cha_list": None,
        "video": {"play_addr": {"uri": "u"}, "width": 1, "height": 2,
                  "duration": 1000},
    }

    def opener(url):  # 假请求
        with open(calls_path, "a", encoding="utf-8") as fh:
            fh.write(url + "\n")
        time.sleep(0.35)
        return 200, json.dumps({"status_code": 0, "aweme_detail": item})

    guard = DouyinGuard(state_path, daily_budget=None,
                        min_interval_s=0, max_interval_s=0)
    client = DouyinGuestClient(guard, opener=opener)
    try:
        snap = client.snapshot("42")
        results[idx] = ("cached" if snap.get("cached") else "fresh")
    except GuardDenied:
        results[idx] = "denied"


class TestGuardConcurrency(unittest.TestCase):
    def _run_scope_pair(self, tmp, budget):
        active = CTX.Value("i", 0)
        peak = CTX.Value("i", 0)
        ran = CTX.Value("i", 0)
        state = str(Path(tmp) / "guard.json")
        procs = [CTX.Process(target=_scope_worker,
                             args=(state, active, peak, ran, budget))
                 for _ in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(15)
            self.assertEqual(p.exitcode, 0)
        return peak.value, ran.value

    def test_two_processes_scope_serialized_budget_off(self):
        # daily_budget=null 不启用预算，但请求作用域仍跨进程串行
        with tempfile.TemporaryDirectory() as tmp:
            peak, ran = self._run_scope_pair(tmp, None)
            self.assertEqual(peak, 1)
            self.assertEqual(ran, 2)
            self.assertEqual(make_guard(tmp, daily_budget=None)
                             .status()["count_today"], 2)

    def test_daily_budget_1_concurrent_admits_once_count_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            peak, ran = self._run_scope_pair(tmp, 1)
            self.assertEqual(peak, 1)
            self.assertEqual(ran, 1)  # 最多放行一次
            self.assertEqual(make_guard(tmp, daily_budget=1)
                             .status()["count_today"], 1)  # 计数不丢失不超发

    def test_concurrent_record_external_no_lost_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = str(Path(tmp) / "guard.json")
            procs = [CTX.Process(target=_record_worker, args=(state, 20))
                     for _ in range(2)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(15)
                self.assertEqual(p.exitcode, 0)
            self.assertEqual(make_guard(tmp, daily_budget=None)
                             .status()["count_today"], 40)

    def test_snapshot_concurrent_single_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = str(Path(tmp) / "guard.json")
            calls = str(Path(tmp) / "calls.log")
            manager = CTX.Manager()
            shared = manager.list(["", ""])
            procs = [CTX.Process(target=_snapshot_worker,
                                 args=(state, calls, shared, i))
                     for i in range(2)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(15)
                self.assertEqual(p.exitcode, 0)
            lines = Path(calls).read_text(encoding="utf-8").splitlines() \
                if Path(calls).exists() else []
            self.assertEqual(len(lines), 1)  # 只产生一个请求
            outcomes = sorted(shared)
            self.assertIn("fresh", outcomes)
            other = [o for o in outcomes if o != "fresh"]
            self.assertEqual(len(other), 1)
            self.assertIn(other[0], ("cached", "denied"))  # 缓存或明确拒绝

    def test_lock_released_after_holder_process_killed(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "guard.json"
            ready = Path(tmp) / "ready"
            code = (
                "import sys, time\n"
                "from sourcing.guard import DouyinGuard\n"
                "g = DouyinGuard(sys.argv[1], daily_budget=None,"
                " min_interval_s=0, max_interval_s=0)\n"
                "with g.request_scope('share', 'detail', aweme_id='1'):\n"
                "    open(sys.argv[2], 'w').write('ready')\n"
                "    time.sleep(30)\n")
            env = dict(os.environ, PYTHONPATH=str(ENGINE_DIR))
            child = subprocess.Popen(
                [sys.executable, "-c", code, str(state), str(ready)],
                cwd=str(ENGINE_DIR), env=env)
            try:
                deadline = time.time() + 10
                while not ready.exists() and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(ready.exists(), "子进程未进入作用域")
                # 持有期间：请求锁被占（非阻塞 flock 失败）
                import fcntl
                guard = make_guard(tmp, daily_budget=None)
                with open(guard.request_lock_path, "a+") as fh:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # 状态锁未被持有到网络结束：作用域活动期间可补记
                t0 = time.time()
                guard.record_external("douyin_standalone",
                                      "fetch_manual_record", reason="t")
                self.assertLess(time.time() - t0, 2)
            finally:
                child.kill()
                child.wait(timeout=10)
            # 进程退出后锁自动释放：新作用域立即进入
            guard = make_guard(tmp, daily_budget=None)
            t0 = time.time()
            with guard.request_scope("share", "detail", aweme_id="2"):
                pass
            self.assertLess(time.time() - t0, 5)

    def test_denied_scope_releases_lock_and_does_not_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, daily_budget=1)
            with guard.request_scope("share", "detail", aweme_id="1"):
                pass
            with self.assertRaises(GuardDenied):
                with guard.request_scope("share", "detail", aweme_id="2"):
                    self.fail("预算用完不应进入作用域")
            self.assertEqual(guard.status()["count_today"], 1)
            # 拒绝后锁已释放：补记等状态操作仍可进行
            self.assertEqual(guard.record_external(
                "douyin_standalone", "fetch_manual_record"), 2)

    def test_nested_scope_raises_instead_of_deadlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, daily_budget=None)
            with guard.request_scope("share", "detail", aweme_id="1"):
                with self.assertRaises(RuntimeError):
                    with guard.request_scope("share", "detail",
                                             aweme_id="2"):
                        pass


class TestAccountingUnits(unittest.TestCase):
    """记账单位口径锁定：count_today 计受护操作，不计子进程内子 HTTP。"""

    def _log_kinds(self, tmp):
        state = json.loads((Path(tmp) / "guard.json")
                           .read_text(encoding="utf-8"))
        return [e["kind"] for e in state["log"]]

    def test_standalone_one_fetch_counts_one_operation(self):
        # 子进程内详情 API + 媒体下载（多直链/Range 续传）= 1 次取源操作
        with tempfile.TemporaryDirectory() as tmp:
            from sourcing.adapters import DouyinStandaloneAdapter
            guard = make_guard(tmp, daily_budget=None)
            a = DouyinStandaloneAdapter(guard=guard)
            a.DTK_PYTHON = sys.executable
            a._run_once = lambda *args: (1, {"error": "boom"}, "")
            r = a.fetch("https://www.douyin.com/video/7710625818661440640",
                        tmp)
            self.assertFalse(r.success)
            self.assertEqual(guard.status()["count_today"], 1)
            self.assertEqual(self._log_kinds(tmp), ["fetch_detail"])

    def test_standalone_remint_retry_counts_second_operation(self):
        # 访客失效重铸+第二次子进程（详情+下载）= 另 1 次取源操作
        with tempfile.TemporaryDirectory() as tmp:
            from sourcing.adapters import DouyinStandaloneAdapter
            guard = make_guard(tmp, daily_budget=None)
            a = DouyinStandaloneAdapter(guard=guard)
            a.DTK_PYTHON = sys.executable
            calls = []

            def run_once(*args):
                calls.append(1)
                if len(calls) == 1:
                    return 3, {"error": "need_remint"}, ""
                return 1, {"error": "boom"}, ""

            a._run_once = run_once
            a._remint = lambda timeout_s=120: Path(tmp) / "guest.json"
            r = a.fetch("https://www.douyin.com/video/7710625818661440640",
                        tmp)
            self.assertFalse(r.success)
            self.assertEqual(len(calls), 2)
            self.assertEqual(guard.status()["count_today"], 2)
            self.assertEqual(self._log_kinds(tmp),
                             ["fetch_detail", "fetch_detail_retry"])

    def test_guest_detail_and_download_count_separately(self):
        # 分享页详情 1 次 HTTP = 1；play 下载 1 次 HTTP = 1；合计 2
        with tempfile.TemporaryDirectory() as tmp:
            from sourcing.douyin_guest import DouyinGuestClient
            item = {
                "aweme_id": "42", "desc": "t", "author": {}, "music": {},
                "statistics": {"digg_count": 1},
                "text_extra": [], "cha_list": None,
                "video": {"play_addr": {"uri": "u1"}, "width": 1,
                          "height": 2, "duration": 1000},
            }
            html = ("<html><script>window._ROUTER_DATA = " + json.dumps(
                {"loaderData": {"video_(id)/page": {
                    "videoInfoRes": {"item_list": [item]}}}})
                + "</script></html>")

            def opener(url):
                if "iesdouyin" in url:
                    return 200, html
                return 200, b"fake-video-bytes"

            guard = make_guard(tmp, daily_budget=None)
            client = DouyinGuestClient(guard, opener=opener)
            detail = client.share_detail("42")
            dest, cached = client.download_original(
                detail, Path(tmp) / "v.mp4")
            self.assertFalse(cached)
            self.assertEqual(guard.status()["count_today"], 2)
            self.assertEqual(self._log_kinds(tmp), ["detail", "download"])


if __name__ == "__main__":
    unittest.main()
