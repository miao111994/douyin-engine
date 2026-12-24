"""P2-1：TMPDIR 落引擎 data/tmp + _extract_audio_mp3 失败不留孤儿。

/tmp 只有 512MB：CLI 入口须在重活前把 TMPDIR 指向引擎
data/tmp（用户已显式设置时不覆盖），且 tempfile.gettempdir()
实际解析到该路径；ffmpeg 提 mp3 失败时临时文件须被清理，
成功时仍由调用方（transcribe_groq 的 finally）负责删除。
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli
from editing.transcribe import _extract_audio_mp3

ENGINE_DIR = Path(__file__).resolve().parent.parent


class TmpdirInitTest(unittest.TestCase):
    def setUp(self):
        self._saved_tmpdir = os.environ.get("TMPDIR")
        self._saved_tempdir = tempfile.tempdir

    def tearDown(self):
        if self._saved_tmpdir is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = self._saved_tmpdir
        tempfile.tempdir = self._saved_tempdir

    def test_default_tmpdir_is_engine_data_tmp(self):
        with tempfile.TemporaryDirectory() as td:
            engine = Path(td) / "engine"
            os.environ.pop("TMPDIR", None)
            tempfile.tempdir = "/tmp"  # 模拟已被缓存的系统临时目录
            resolved = cli._ensure_tmpdir(engine)
            expected = engine / "data" / "tmp"
            self.assertEqual(os.environ["TMPDIR"], str(expected))
            self.assertTrue(expected.is_dir())
            self.assertEqual(tempfile.gettempdir(), str(expected))
            self.assertEqual(resolved, str(expected))

    def test_empty_tmpdir_treated_as_unset(self):
        with tempfile.TemporaryDirectory() as td:
            engine = Path(td) / "engine"
            os.environ["TMPDIR"] = ""
            cli._ensure_tmpdir(engine)
            self.assertEqual(os.environ["TMPDIR"],
                             str(engine / "data" / "tmp"))
            self.assertEqual(tempfile.gettempdir(),
                             str(engine / "data" / "tmp"))

    def test_explicit_tmpdir_not_overridden(self):
        with tempfile.TemporaryDirectory() as td:
            engine = Path(td) / "engine"
            custom = Path(td) / "custom-tmp"  # 尚不存在，初始化应创建
            os.environ["TMPDIR"] = str(custom)
            tempfile.tempdir = "/tmp"
            resolved = cli._ensure_tmpdir(engine)
            self.assertEqual(os.environ["TMPDIR"], str(custom))
            self.assertTrue(custom.is_dir())
            self.assertEqual(tempfile.gettempdir(), str(custom))
            self.assertEqual(resolved, str(custom))
            self.assertFalse((engine / "data" / "tmp").exists())

    def test_subprocess_cli_entry_resolves_engine_data_tmp(self):
        # 子进程走真实默认路径（创建引擎 data/tmp 是本项允许的写入），
        # 断言 gettempdir 落在引擎 data/tmp 而非系统 /tmp。
        env = {k: v for k, v in os.environ.items() if k != "TMPDIR"}
        env["PYTHONPATH"] = ".:candqueue"
        proc = subprocess.run(
            [sys.executable, "-c",
             "import cli, tempfile; cli._ensure_tmpdir(); "
             "print(tempfile.gettempdir())"],
            cwd=ENGINE_DIR, env=env, capture_output=True, text=True,
            timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(),
                         str(ENGINE_DIR / "data" / "tmp"))
        self.assertTrue((ENGINE_DIR / "data" / "tmp").is_dir())


class ExtractAudioMp3CleanupTest(unittest.TestCase):
    def setUp(self):
        self._saved_tmpdir = os.environ.get("TMPDIR")
        self._saved_tempdir = tempfile.tempdir
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        os.environ["TMPDIR"] = str(self.tmp)
        tempfile.tempdir = None

    def tearDown(self):
        if self._saved_tmpdir is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = self._saved_tmpdir
        tempfile.tempdir = self._saved_tempdir
        self._td.cleanup()

    def _orphan_mp3s(self):
        return sorted(p.name for p in self.tmp.glob("*.mp3"))

    def test_ffmpeg_failure_leaves_no_orphan_mp3(self):
        failures = [
            subprocess.CalledProcessError(1, "ffmpeg"),
            subprocess.TimeoutExpired("ffmpeg", 300),
            FileNotFoundError("ffmpeg"),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                seen = {}

                def fake_run(cmd, **kwargs):
                    seen["mp3"] = cmd[-1]
                    self.assertTrue(Path(cmd[-1]).exists())
                    Path(cmd[-1]).write_bytes(b"partial")
                    raise failure

                with patch("subprocess.run", side_effect=fake_run):
                    with self.assertRaises(type(failure)):
                        _extract_audio_mp3("source.mp4")
                self.assertFalse(Path(seen["mp3"]).exists())
                self.assertEqual(self._orphan_mp3s(), [])

    def test_success_returns_existing_file_for_caller_to_delete(self):
        def fake_run(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"mp3-bytes")
            return subprocess.CompletedProcess(cmd, 0)

        with patch("subprocess.run", side_effect=fake_run):
            mp3_path = _extract_audio_mp3("source.mp4")
        try:
            # 成功路径不自删：transcribe_groq 的 finally 负责删除，
            # 这里模拟调用方生命周期，确认文件交付时仍在。
            self.assertEqual(Path(mp3_path).parent, self.tmp)
            self.assertEqual(Path(mp3_path).read_bytes(), b"mp3-bytes")
        finally:
            Path(mp3_path).unlink(missing_ok=True)
        self.assertEqual(self._orphan_mp3s(), [])


if __name__ == "__main__":
    unittest.main()


class TestTmpdirEdge(unittest.TestCase):
    def test_readonly_explicit_tmpdir_raises(self):
        import cli, os, tempfile
        from pathlib import Path
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            ro = Path(d) / "ro"; ro.mkdir(); ro.chmod(0o555)
            try:
                with mock.patch.dict(os.environ, {"TMPDIR": str(ro)}):
                    with self.assertRaises(OSError):
                        cli._ensure_tmpdir()
            finally:
                ro.chmod(0o755)
                tempfile.tempdir = None
