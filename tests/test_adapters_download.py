"""Headless/Huya 下载暂存校验单测（P1）：假响应/monkeypatch，不发外网。

约定：下载先落同目录 <stem>.part.mp4，校验非空、Content-Length（有则
核对）、可 probe、时长合理、完整解码，全部通过才 os.replace 到正式
路径；失败清理暂存且保留已有好文件。截断但可 probe 不得成功。
"""
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
import sourcing.adapters as adapters
from sourcing.adapters import HeadlessAdapter, HuyaMaterialAdapter

OLD = b"OLD-GOOD-FILE"
HEADLESS_URL = "https://www.douyin.com/video/1234567890123"
HEADLESS_DEST = "douyin_1234567890123.mp4"
HUYA_URL = "https://www.huya.com/material/play/987654"
HUYA_DEST = "huya_987654.mp4"


class FakeResp(io.BytesIO):
    """假 HTTP 响应：可设 Content-Length、可中途抛错、可回调断言。"""

    def __init__(self, body, content_length="auto", fail_after=None,
                 on_read=None):
        super().__init__(body)
        self.headers = {}
        if content_length == "auto":
            self.headers["Content-Length"] = str(len(body))
        elif content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self._fail_after = fail_after
        self._on_read = on_read
        self._served = 0

    def read(self, n=-1):
        if self._on_read:
            self._on_read()
            self._on_read = None
        if self._fail_after is not None and self._served >= self._fail_after:
            raise ConnectionResetError("connection reset mid-download")
        chunk = super().read(n)
        self._served += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                     "need ffmpeg/ffprobe to build fixture")
class AdapterDownloadBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._fix_tmp = tempfile.TemporaryDirectory()
        full = Path(cls._fix_tmp.name) / "full.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=15",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-movflags", "+faststart", "-shortest", str(full)],
            check=True, capture_output=True)
        cls.body = full.read_bytes()
        # faststart 截断：moov 在头部，仍可 probe 且时长报满，只有完整
        # 解码 / Content-Length 能拦
        cls.truncated = cls.body[:int(len(cls.body) * 0.55)]

    @classmethod
    def tearDownClass(cls):
        cls._fix_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def part_of(self, dest_name):
        return self.dir / (Path(dest_name).stem + ".part.mp4")

    def assert_failed_clean(self, result, dest_name, old=OLD):
        self.assertFalse(result.success, result)
        dest = self.dir / dest_name
        if old is None:
            self.assertFalse(dest.exists())
        else:
            self.assertEqual(dest.read_bytes(), old)
        self.assertFalse(self.part_of(dest_name).exists(),
                         ".part.mp4 must be cleaned on failure")

    def assert_succeeded(self, result, dest_name):
        self.assertTrue(result.success, result)
        dest = self.dir / dest_name
        self.assertEqual(dest.read_bytes(), self.body)
        self.assertEqual(result.file_path, str(dest))
        self.assertEqual(result.resolution, "320x240")
        self.assertGreater(result.duration_s, 0)
        self.assertFalse(self.part_of(dest_name).exists(),
                         ".part.mp4 must not remain after success")


class TestHeadlessDownload(AdapterDownloadBase):
    def _fetch(self, resp, media_url="https://cdn.example/v.mp4"):
        adapter = HeadlessAdapter()
        adapter.python = sys.executable
        real_run = subprocess.run

        def fake_run(cmd, **kw):
            if cmd and cmd[0] == sys.executable:  # headless_extract 子进程
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps({"media_urls": [media_url]}),
                    stderr="")
            return real_run(cmd, **kw)  # probe / 完整解码走真 ffmpeg

        with mock.patch.object(adapters.fwd_proxy, "ensure_running",
                               lambda *a, **k: None), \
                mock.patch.object(subprocess, "run", fake_run), \
                mock.patch("urllib.request.urlopen",
                           lambda req, timeout=None: resp):
            return adapter.fetch(HEADLESS_URL, str(self.dir))

    def test_complete_download_replaces_old(self):
        (self.dir / HEADLESS_DEST).write_bytes(OLD)
        seen = {}

        def mid_download():
            # 下载进行中正式文件仍是旧内容，不得已被覆盖
            seen["dest"] = (self.dir / HEADLESS_DEST).read_bytes()

        r = self._fetch(FakeResp(self.body, on_read=mid_download))
        self.assertEqual(seen["dest"], OLD)
        self.assert_succeeded(r, HEADLESS_DEST)

    def test_midstream_error_preserves_old_and_cleans_part(self):
        (self.dir / HEADLESS_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(self.body, fail_after=1024))
        self.assert_failed_clean(r, HEADLESS_DEST)

    def test_content_length_mismatch_truncated_probeable(self):
        (self.dir / HEADLESS_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(self.truncated,
                                 content_length=len(self.body)))
        self.assert_failed_clean(r, HEADLESS_DEST)

    def test_body_longer_than_content_length_rejected(self):
        (self.dir / HEADLESS_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(self.body,
                                 content_length=len(self.body) - 10))
        self.assert_failed_clean(r, HEADLESS_DEST)

    def test_truncated_without_content_length_fails_decode(self):
        r = self._fetch(FakeResp(self.truncated, content_length=None))
        self.assert_failed_clean(r, HEADLESS_DEST, old=None)

    def test_empty_body_rejected(self):
        (self.dir / HEADLESS_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(b""))
        self.assert_failed_clean(r, HEADLESS_DEST)

    def test_garbage_body_rejected(self):
        (self.dir / HEADLESS_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(b"not a video" * 100))
        self.assert_failed_clean(r, HEADLESS_DEST)


class TestHuyaMp4Download(AdapterDownloadBase):
    def _fetch(self, resp):
        adapter = HuyaMaterialAdapter()
        adapter._get_html = lambda url, timeout_s=30: (
            '<html><video src="https://cdn.example/source.mp4"></video>'
            "</html>")
        with mock.patch("urllib.request.urlopen",
                        lambda req, timeout=None: resp):
            return adapter.fetch(HUYA_URL, str(self.dir))

    def test_complete_download_replaces_old(self):
        (self.dir / HUYA_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(self.body))
        self.assert_succeeded(r, HUYA_DEST)

    def test_midstream_error_preserves_old_and_cleans_part(self):
        (self.dir / HUYA_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(self.body, fail_after=1024))
        self.assert_failed_clean(r, HUYA_DEST)

    def test_content_length_mismatch_truncated_probeable(self):
        (self.dir / HUYA_DEST).write_bytes(OLD)
        r = self._fetch(FakeResp(self.truncated,
                                 content_length=len(self.body)))
        self.assert_failed_clean(r, HUYA_DEST)

    def test_truncated_without_content_length_fails_decode(self):
        r = self._fetch(FakeResp(self.truncated, content_length=None))
        self.assert_failed_clean(r, HUYA_DEST, old=None)


class TestHuyaM3u8Download(AdapterDownloadBase):
    def _fetch(self, ffmpeg_rc, ffmpeg_writes):
        """ffmpeg_writes: bytes 写入输出路径 / None 不写文件。"""
        adapter = HuyaMaterialAdapter()
        adapter._get_html = lambda url, timeout_s=30: (
            '<html><video src="https://cdn.example/live.m3u8"></video>'
            "</html>")
        real_run = subprocess.run
        captured = {}

        def fake_run(cmd, **kw):
            if cmd and cmd[0] == "ffmpeg" and any(
                    ".m3u8" in str(c) for c in cmd):
                captured["out"] = cmd[-1]
                if ffmpeg_writes is not None:
                    Path(cmd[-1]).write_bytes(ffmpeg_writes)
                return subprocess.CompletedProcess(
                    cmd, ffmpeg_rc, stdout="",
                    stderr="boom" if ffmpeg_rc else "")
            return real_run(cmd, **kw)  # probe / 完整解码走真 ffmpeg

        with mock.patch.object(subprocess, "run", fake_run):
            result = adapter.fetch(HUYA_URL, str(self.dir))
        return result, captured

    def test_m3u8_success_via_part_file(self):
        (self.dir / HUYA_DEST).write_bytes(OLD)
        r, captured = self._fetch(0, self.body)
        # ffmpeg 必须输出到暂存 .part.mp4，不得直写正式路径
        self.assertTrue(captured["out"].endswith(".part.mp4"),
                        captured["out"])
        self.assert_succeeded(r, HUYA_DEST)

    def test_m3u8_ffmpeg_failure_preserves_old_and_cleans_part(self):
        (self.dir / HUYA_DEST).write_bytes(OLD)
        r, _ = self._fetch(1, self.truncated)
        self.assert_failed_clean(r, HUYA_DEST)

    def test_m3u8_truncated_probeable_output_rejected(self):
        (self.dir / HUYA_DEST).write_bytes(OLD)
        r, _ = self._fetch(0, self.truncated)
        self.assert_failed_clean(r, HUYA_DEST)

    def test_m3u8_empty_output_rejected(self):
        r, _ = self._fetch(0, b"")
        self.assert_failed_clean(r, HUYA_DEST, old=None)

    def test_m3u8_no_output_rejected(self):
        r, _ = self._fetch(0, None)
        self.assert_failed_clean(r, HUYA_DEST, old=None)


if __name__ == "__main__":
    unittest.main()
