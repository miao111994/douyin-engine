"""P0-2 CPU 重任务锁 + 线程配置回归测试。

全部用临时目录锁路径，不碰生产 data/，不发网络请求。
覆盖：两独立进程争抢等待、持有者被终止后自动释放、同进程嵌套
不死锁、异线程等待、异常释放、纯 I/O 命令不拿锁、rea process
等待/enqueue 不等待、SenseVoice/faster-whisper/GTCRN 线程可配
且旧配置缺字段不崩、本地 ASR/GTCRN/remux 入口持锁、Groq 网络
等待不占锁。
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from runtime.resource_lock import (  # noqa: E402
    CpuLockBusy, configured_cpu_lock_path, cpu_heavy_lock,
    resolve_cpu_lock_path)


def _child_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ENGINE)
    env.pop("ENGINE_CPU_LOCK_PATH", None)
    return env


def _spawn_holder(lock_path, order_path, hold_s, tag="holder"):
    code = (
        "import sys, time\n"
        "from runtime.resource_lock import cpu_heavy_lock\n"
        "lock_path, order_path, hold_s, tag = sys.argv[1:5]\n"
        "with cpu_heavy_lock(lock_path):\n"
        "    open(order_path, 'a').write(tag + '-in\\n')\n"
        "    time.sleep(float(hold_s))\n"
        "    open(order_path, 'a').write(tag + '-out\\n')\n")
    return subprocess.Popen(
        [sys.executable, "-c", code, str(lock_path), str(order_path),
         str(hold_s), tag], env=_child_env(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _wait_for(path, needle, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if Path(path).exists() and needle in Path(path).read_text():
            return True
        time.sleep(0.05)
    return False


class TestCrossProcessLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.lock = root / "locks" / "cpu-heavy.lock"
        self.order = root / "order.txt"
        self.procs = []

    def tearDown(self):
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            for pipe in (proc.stdout, proc.stderr):
                if pipe:
                    pipe.close()
        self.tmp.cleanup()

    def test_second_process_waits_not_parallel(self):
        holder = _spawn_holder(self.lock, self.order, 1.2, "holder")
        self.procs.append(holder)
        self.assertTrue(_wait_for(self.order, "holder-in"))
        contender = _spawn_holder(self.lock, self.order, 0.1, "contender")
        self.procs.append(contender)
        time.sleep(0.4)
        # 持有者未释放时，争抢者必须仍在等待、未进入临界区
        self.assertIsNone(contender.poll())
        self.assertNotIn("contender-in", self.order.read_text())
        holder.wait(timeout=10)
        contender.wait(timeout=10)
        self.assertEqual(holder.returncode, 0, holder.stderr.read())
        self.assertEqual(contender.returncode, 0, contender.stderr.read())
        self.assertEqual(self.order.read_text().splitlines(),
                         ["holder-in", "holder-out",
                          "contender-in", "contender-out"])

    def test_killed_holder_releases_lock_waiter_continues(self):
        holder = _spawn_holder(self.lock, self.order, 30, "holder")
        self.procs.append(holder)
        self.assertTrue(_wait_for(self.order, "holder-in"))
        waiter = _spawn_holder(self.lock, self.order, 0.1, "waiter")
        self.procs.append(waiter)
        time.sleep(0.3)
        self.assertIsNone(waiter.poll())
        holder.terminate()
        holder.wait(timeout=10)
        waiter.wait(timeout=10)
        self.assertEqual(waiter.returncode, 0, waiter.stderr.read())
        lines = self.order.read_text().splitlines()
        self.assertIn("waiter-in", lines)
        self.assertNotIn("holder-out", lines)  # 被终止，未正常退出

    def test_nonblocking_busy_when_other_process_holds(self):
        holder = _spawn_holder(self.lock, self.order, 1.0, "holder")
        self.procs.append(holder)
        self.assertTrue(_wait_for(self.order, "holder-in"))
        with self.assertRaises(CpuLockBusy):
            with cpu_heavy_lock(self.lock, blocking=False):
                pass
        holder.wait(timeout=10)
        with cpu_heavy_lock(self.lock, blocking=False):
            pass  # 释放后可立即取得


class TestReentrancyAndRelease(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock = Path(self.tmp.name) / "locks" / "cpu-heavy.lock"

    def tearDown(self):
        self.tmp.cleanup()

    def test_nested_same_process_no_deadlock(self):
        with cpu_heavy_lock(self.lock, timeout=2):
            with cpu_heavy_lock(self.lock, timeout=2):
                with cpu_heavy_lock(self.lock, timeout=2):
                    pass
            # 内层退出后外层仍持有：异线程非阻塞取得应失败
            outcome = []
            def probe():
                try:
                    with cpu_heavy_lock(self.lock, blocking=False):
                        outcome.append("acquired")
                except CpuLockBusy:
                    outcome.append("busy")
            t = threading.Thread(target=probe)
            t.start(); t.join(timeout=5)
            self.assertEqual(outcome, ["busy"])
        with cpu_heavy_lock(self.lock, blocking=False):
            pass

    def test_other_thread_waits_until_release(self):
        order = []
        entered = threading.Event()
        def worker():
            with cpu_heavy_lock(self.lock, timeout=5):
                order.append("worker-in")
                entered.set()
        with cpu_heavy_lock(self.lock):
            t = threading.Thread(target=worker)
            t.start()
            time.sleep(0.3)
            self.assertFalse(entered.is_set())
            order.append("main-out")
        t.join(timeout=5)
        self.assertEqual(order, ["main-out", "worker-in"])

    def test_exception_releases_lock(self):
        with self.assertRaises(RuntimeError):
            with cpu_heavy_lock(self.lock):
                raise RuntimeError("boom")
        with cpu_heavy_lock(self.lock, blocking=False):
            pass

    @unittest.skipUnless(hasattr(os, "fork"), "fork required")
    def test_forked_child_does_not_inherit_hold(self):
        # fork 子进程继承登记表副本，但父进程的锁不是子进程的：
        # 子进程非阻塞取得必须失败，而不是误判重入并行跑。
        with cpu_heavy_lock(self.lock):
            pid = os.fork()
            if pid == 0:  # child
                try:
                    with cpu_heavy_lock(self.lock, blocking=False):
                        os._exit(3)  # 误重入
                except CpuLockBusy:
                    os._exit(0)
                except BaseException:
                    os._exit(4)
            _, status = os.waitpid(pid, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)

    def test_timeout_raises_busy(self):
        outcome = []
        def worker():
            try:
                with cpu_heavy_lock(self.lock, timeout=0.3):
                    outcome.append("acquired")
            except CpuLockBusy:
                outcome.append("busy")
        with cpu_heavy_lock(self.lock):
            t = threading.Thread(target=worker)
            t.start(); t.join(timeout=5)
        self.assertEqual(outcome, ["busy"])


class TestLockPathResolution(unittest.TestCase):
    def test_default_is_engine_data_locks(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ENGINE_CPU_LOCK_PATH", None)
                self.assertIsNone(configured_cpu_lock_path(config_path=cfg))
                self.assertEqual(
                    resolve_cpu_lock_path(config_path=cfg),
                    ENGINE / "data" / "locks" / "cpu-heavy.lock")

    def test_config_and_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(json.dumps(
                {"runtime": {"cpu_lock_path": "data/locks/custom.lock"}}),
                encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ENGINE_CPU_LOCK_PATH", None)
                self.assertEqual(
                    resolve_cpu_lock_path(config_path=cfg),
                    ENGINE / "data" / "locks" / "custom.lock")
            env_lock = Path(td) / "env.lock"
            with patch.dict(os.environ,
                            {"ENGINE_CPU_LOCK_PATH": str(env_lock)}):
                self.assertEqual(
                    resolve_cpu_lock_path(config_path=cfg), env_lock)
            # 显式注入优先于一切（测试指向临时目录靠这个）
            explicit = Path(td) / "explicit.lock"
            with patch.dict(os.environ,
                            {"ENGINE_CPU_LOCK_PATH": str(env_lock)}):
                self.assertEqual(
                    resolve_cpu_lock_path(explicit, config_path=cfg),
                    explicit)


class TestCliLockClassification(unittest.TestCase):
    def test_only_cpu_heavy_commands_lock_at_cli_entry(self):
        import cli
        cases = {
            ("edit", "x.mp4"): True,
            ("rea-deep", "process"): True,
            ("rea-deep", "enqueue"): False,   # 纯 I/O 入队不拿锁
            ("rea-deep", "params"): False,
            ("transcribe", "x.mp4"): False,   # 本地 ASR 入口内部拿锁，
                                              # Groq 网络等待不占锁
            ("fetch", "https://example.com"): False,
            ("health",): False,
            ("guard",): False,
            ("candidates",): False,
            ("benchmark",): False,
            ("remux-audio", "x.mp4", "--meta", "m.json"): False,
            # remux 真重混时 remix_audio 内部拿锁；只改标注不拿
        }
        for argv, expected in cases.items():
            args = cli.build_parser().parse_args(list(argv))
            self.assertEqual(cli._command_needs_cpu_lock(args), expected,
                             argv)

    def test_cli_edit_holds_lock_during_render(self):
        import cli
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "locks" / "cpu-heavy.lock"
            cfg = {"runtime": {"cpu_lock_path": str(lock)},
                   "audio_clean": {}, "packaging": {},
                   "highlight_shadow": {}}
            outcome = []
            def fake_render(spec):
                def probe():
                    try:
                        with cpu_heavy_lock(lock, blocking=False):
                            outcome.append("acquired")
                    except CpuLockBusy:
                        outcome.append("busy")
                t = threading.Thread(target=probe)
                t.start(); t.join(timeout=5)
                return {"clip": str(Path(td) / "clip.mp4")}
            with patch.object(cli, "load_config", return_value=cfg), \
                 patch("editing.pipeline.render_clip", fake_render), \
                 patch("quality.gate.check_clip", return_value={}):
                cli.main(["edit", "x.mp4", "--meta-out",
                          str(Path(td) / "m.json")])
            self.assertEqual(outcome, ["busy"])
            with cpu_heavy_lock(lock, blocking=False):
                pass  # 命令结束已释放


class TestReaProcessLock(unittest.TestCase):
    def test_process_waits_enqueue_does_not(self):
        from benchmark.library import TeardownLibrary
        from benchmark.rea_loop import enqueue_selected, process_queue
        from tests.test_rea_adapter import FIXTURE, META
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            queue = root / "queue.jsonl"
            lib = TeardownLibrary(root / "teardowns.jsonl")
            breakdown = root / "breakdown.json"
            breakdown.write_text(json.dumps(FIXTURE), encoding="utf-8")
            lock = root / "locks" / "cpu-heavy.lock"
            enqueue_selected(META, "/tmp/fake.mp4", queue_path=queue,
                             breakdown_path=breakdown)
            result = {}
            def consume():
                result.update(process_queue(
                    queue_path=queue, library=lib,
                    evidence_dir=root / "evidence",
                    cpu_lock_path=lock))
            with cpu_heavy_lock(lock):
                t = threading.Thread(target=consume)
                t.start()
                time.sleep(0.4)
                self.assertTrue(t.is_alive())  # process 等锁
                jobs = [json.loads(x) for x in
                        queue.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(jobs[0]["status"], "pending")
                # enqueue 是纯 I/O：持锁期间立即返回
                meta2 = {**META, "aweme_id": "999",
                         "source_url": "https://www.douyin.com/video/999"}
                t0 = time.time()
                out = enqueue_selected(meta2, "/tmp/fake2.mp4",
                                       queue_path=queue)
                self.assertTrue(out["enqueued"])
                self.assertLess(time.time() - t0, 2)
            t.join(timeout=10)
            self.assertEqual(result["processed"][0]["status"], "done")
            self.assertEqual(result["pending_left"], 1)


class _FakeSenseVoice:
    captured = {}

    @classmethod
    def from_sense_voice(cls, **kwargs):
        cls.captured.update(kwargs)
        return cls()

    def create_stream(self):
        return SimpleNamespace(
            accept_waveform=lambda sr, audio: None,
            result=SimpleNamespace(text="你好", tokens=["你", "好"],
                                   timestamps=[0.0, 0.3]))

    def decode_stream(self, stream):
        pass


class TestTranscribeThreads(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock = Path(self.tmp.name) / "locks" / "cpu-heavy.lock"

    def tearDown(self):
        self.tmp.cleanup()

    def _sensevoice(self, **kwargs):
        import numpy as np
        from editing import transcribe as tr
        fake = SimpleNamespace(
            OfflineRecognizer=_FakeSenseVoice)
        _FakeSenseVoice.captured = {}
        with patch.dict(sys.modules, {"sherpa_onnx": fake}), \
             patch.object(tr, "_load_audio_16k",
                          return_value=np.zeros(16000, dtype=np.float32)):
            return tr.transcribe_sensevoice(
                "x.mp4", cpu_lock_path=self.lock, **kwargs)

    def test_sensevoice_threads_configurable_not_fixed_4(self):
        self._sensevoice(num_threads=1)
        self.assertEqual(_FakeSenseVoice.captured["num_threads"], 1)

    def test_sensevoice_default_conservative(self):
        # 现 config.json 无线程字段：旧配置不崩，默认不再是 4
        self._sensevoice()
        self.assertIn(_FakeSenseVoice.captured["num_threads"], (1, 2))

    def test_thread_settings_old_config_and_invalid_values(self):
        from editing.transcribe import _resolve_thread_settings
        defaults = _resolve_thread_settings({})
        self.assertEqual(defaults["sensevoice_num_threads"], 2)
        self.assertEqual(defaults["whisper_cpu_threads"], 2)
        self.assertEqual(defaults["whisper_num_workers"], 1)
        custom = _resolve_thread_settings({"transcription": {
            "sensevoice_num_threads": 1, "whisper_cpu_threads": 1,
            "whisper_num_workers": 2}})
        self.assertEqual(custom, {"sensevoice_num_threads": 1,
                                  "whisper_cpu_threads": 1,
                                  "whisper_num_workers": 2})
        bad = _resolve_thread_settings({"transcription": {
            "sensevoice_num_threads": 0, "whisper_cpu_threads": -3,
            "whisper_num_workers": "many"}})
        self.assertEqual(bad, defaults)  # 非法值回保守默认，不崩不放开

    def _whisper(self, **kwargs):
        import numpy as np
        from editing import transcribe as tr
        captured = {}
        class FakeWhisper:
            def __init__(self, *a, **kw):
                captured.update(kw)
            def transcribe(self, *a, **kw):
                return [], SimpleNamespace(language="zh", duration=1.0)
        fake = SimpleNamespace(WhisperModel=FakeWhisper)
        with patch.dict(sys.modules, {"faster_whisper": fake}), \
             patch.object(tr, "_load_audio_16k",
                          return_value=np.zeros(16000, dtype=np.float32)):
            tr._transcribe_local("x.mp4", cpu_lock_path=self.lock, **kwargs)
        return captured

    def test_whisper_explicit_cpu_threads_and_workers(self):
        captured = self._whisper(cpu_threads=1, num_workers=1)
        self.assertEqual(captured["cpu_threads"], 1)
        self.assertEqual(captured["num_workers"], 1)

    def test_whisper_defaults_conservative(self):
        captured = self._whisper()
        self.assertIn(captured["cpu_threads"], (1, 2))
        self.assertEqual(captured["num_workers"], 1)

    def test_groq_network_wait_does_not_hold_cpu_lock(self):
        from editing import transcribe as tr
        outcome = []
        def fake_groq(path, language="zh", prompt=None):
            def probe():
                try:
                    with cpu_heavy_lock(self.lock, blocking=False):
                        outcome.append("acquired")
                except CpuLockBusy:
                    outcome.append("busy")
            t = threading.Thread(target=probe)
            t.start(); t.join(timeout=5)
            return {"segments": [], "words": [], "backend": "groq",
                    "model": "whisper-large-v3"}
        primary = {"segments": [], "words": [], "backend": "sensevoice"}
        with patch.object(tr, "transcribe_sensevoice",
                          return_value=dict(primary)), \
             patch.object(tr, "transcribe_groq", fake_groq):
            tr.transcribe("x.mp4", backend="consensus",
                          cpu_lock_path=self.lock)
        self.assertEqual(outcome, ["acquired"])


class _FakeGtcrnConfig:
    captured = {}

    def __init__(self, **kwargs):
        type(self).captured.update(kwargs)

    def validate(self):
        return True


class TestGtcrnThreadsAndLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.lock = root / "locks" / "cpu-heavy.lock"
        self.model = root / "gtcrn.onnx"
        self.model.write_bytes(b"fake")

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_sherpa(self):
        import numpy as np
        class FakeDenoiser:
            def __init__(self, config):
                pass
            def run(self, samples, sr):
                return SimpleNamespace(samples=np.asarray(samples))
        return SimpleNamespace(
            OfflineSpeechDenoiserConfig=_FakeGtcrnConfig,
            OfflineSpeechDenoiserModelConfig=lambda **kw: kw,
            OfflineSpeechDenoiserGtcrnModelConfig=lambda **kw: kw,
            OfflineSpeechDenoiser=FakeDenoiser)

    def test_gtcrn_threads_configurable_and_default(self):
        import numpy as np
        from editing.audio_clean import gtcrn_denoise
        _FakeGtcrnConfig.captured = {}
        with patch.dict(sys.modules, {"sherpa_onnx": self._fake_sherpa()}):
            gtcrn_denoise(np.zeros(1600, dtype=np.float32),
                          model_path=self.model, num_threads=1,
                          cpu_lock_path=self.lock)
            self.assertEqual(
                _FakeGtcrnConfig.captured["model"]["num_threads"], 1)
            gtcrn_denoise(np.zeros(1600, dtype=np.float32),
                          model_path=self.model, cpu_lock_path=self.lock)
            self.assertIn(
                _FakeGtcrnConfig.captured["model"]["num_threads"], (1, 2))

    def test_gtcrn_thread_settings_old_config(self):
        from editing.audio_clean import _resolve_gtcrn_threads
        self.assertEqual(_resolve_gtcrn_threads({}), 2)
        self.assertEqual(_resolve_gtcrn_threads(
            {"audio_clean": {"num_threads": 1}}), 1)
        self.assertEqual(_resolve_gtcrn_threads(
            {"audio_clean": {"num_threads": 0}}), 2)

    def test_clean_source_audio_passes_threads_and_locks_in_temp(self):
        import numpy as np
        from editing import audio_clean as ac
        captured = {}
        def fake_gtcrn(samples, model_path=None, num_threads=None,
                       cpu_lock_path=None):
            captured["num_threads"] = num_threads
            captured["cpu_lock_path"] = cpu_lock_path
            return samples
        root = Path(self.tmp.name)
        with patch.object(ac, "extract_source_audio",
                          return_value=np.zeros(16000, dtype=np.float32)), \
             patch.object(ac, "gtcrn_denoise", fake_gtcrn):
            wav, evidence = ac.clean_source_audio(
                __file__, 0.0, 1.0, cache_dir=str(root / "cache"),
                num_threads=1)
        self.assertEqual(captured["num_threads"], 1)
        # cache 在临时目录时锁也落临时目录，不碰生产 data/
        self.assertEqual(Path(captured["cpu_lock_path"]),
                         root / "locks" / "cpu-heavy.lock")
        self.assertTrue((root / "locks" / "cpu-heavy.lock").exists())
        self.assertFalse(evidence["cache_hit"])

    def test_remix_audio_holds_lock(self):
        import cli
        outcome = []
        def fake_clean(*a, **kw):
            def probe():
                try:
                    with cpu_heavy_lock(self.lock, blocking=False):
                        outcome.append("acquired")
                except CpuLockBusy:
                    outcome.append("busy")
            t = threading.Thread(target=probe)
            t.start(); t.join(timeout=5)
            return str(Path(self.tmp.name) / "voice.wav"), {"enabled": True}
        meta = {"source": "src.mp4", "start_s": 0.0, "duration_s": 10,
                "subtitle_track": []}
        with patch("editing.audio_clean.clean_source_audio", fake_clean), \
             patch("subprocess.run",
                   return_value=SimpleNamespace(returncode=0, stderr="")):
            cli.remix_audio("clip.mp4", meta,
                            str(Path(self.tmp.name) / "out.mp4"),
                            "bgm.wav", 0.0, 0.2, cpu_lock_path=self.lock)
        self.assertEqual(outcome, ["busy"])


if __name__ == "__main__":
    unittest.main()
