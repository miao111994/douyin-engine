"""媒体下载截断修复单测（2026-12-22）：本地假响应，不发网络请求。"""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from sourcing.douyin_standalone import _download, selected_tier_size, tier_data_sizes


class FakeResp(io.BytesIO):
    def __init__(self, body, content_length=None, status=200):
        super().__init__(body)
        self.status = status
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class TestDownloadIntegrity(unittest.TestCase):
    def test_complete_download(self):
        body = b"x" * 1000
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.mp4"
            _download(["https://cdn.example/a"], dest, "ua",
                      expected_size=1000,
                      opener=lambda req: FakeResp(body, 1000))
            self.assertEqual(dest.read_bytes(), body)
            self.assertFalse(Path(str(dest) + ".part").exists())

    def test_truncated_then_range_resume(self):
        body = b"y" * 1000
        calls = []

        def opener(req):
            calls.append(req.headers.get("Range"))
            if len(calls) == 1:  # 首段只给 60%，Content-Length 报全量
                return FakeResp(body[:600], 1000)
            return FakeResp(body[600:], 400, status=206)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.mp4"
            _download(["https://cdn.example/a"], dest, "ua",
                      expected_size=1000, opener=opener)
            self.assertEqual(dest.read_bytes(), body)
            self.assertEqual(calls[1], "bytes=600-")

    def test_persistent_truncation_raises_no_dest(self):
        def opener(req):
            return FakeResp(b"z" * 600, 1000)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.mp4"
            with self.assertRaises(RuntimeError):
                _download(["https://cdn.example/a"], dest, "ua",
                          expected_size=1000, opener=opener, max_resume=1)
            self.assertFalse(dest.exists())

    def test_size_mismatch_without_content_length_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.mp4"
            with self.assertRaises(RuntimeError):
                _download(["https://cdn.example/a"], dest, "ua",
                          expected_size=1000,
                          opener=lambda req: FakeResp(b"z" * 600),
                          max_resume=0)
            self.assertFalse(dest.exists())

    def test_fallback_to_second_url(self):
        body = b"w" * 500
        seq = [FakeResp(b"w" * 100, 500), FakeResp(body, 500)]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.mp4"
            _download(["https://a.example/x", "https://b.example/x"],
                      dest, "ua", expected_size=500,
                      opener=lambda req: seq.pop(0), max_resume=0)
            self.assertEqual(dest.read_bytes(), body)

    def test_tier_sizes(self):
        video = {"bit_rate": [
            {"gear_name": "normal_1080_0",
             "play_addr": {"data_size": 12345}}],
            "play_addr": {"data_size": 999}}
        self.assertEqual(tier_data_sizes(video), {12345, 999})
        self.assertEqual(selected_tier_size(video, "normal_1080_0"), 12345)


class TestCacheValidation(unittest.TestCase):
    """截断残片不得缓存命中：guard 拒绝时应报 guard 而非 success。"""

    def _run(self, tmp, size, with_detail=True):
        from sourcing.adapters import DouyinStandaloneAdapter
        from sourcing.guard import GuardDenied

        class DenyGuard:
            def acquire(self, *a, **k):
                raise GuardDenied("backoff")

            def request_scope(self, *a, **k):
                raise GuardDenied("backoff")

        dest = Path(tmp) / "douyin_7718551997725822601.mp4"
        dest.write_bytes(b"\0" * size)
        if with_detail:
            (Path(tmp) / "douyin_7718551997725822601.detail.json").write_text(
                json.dumps({"aweme_detail": {
                    "duration": 128000,
                    "video": {"bit_rate": [{
                        "gear_name": "normal_1080_0",
                        "play_addr": {"data_size": 12280000}}]}}}))
        a = DouyinStandaloneAdapter(guard=DenyGuard())
        a.DTK_PYTHON = sys.executable
        return a.fetch(
            "https://www.douyin.com/video/7718551997725822601", tmp)

    def test_truncated_cache_not_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self._run(tmp, 7430000)  # 实测截断体积
            self.assertFalse(r.success)
            self.assertTrue(r.error.startswith("guard:"))

    def test_cache_without_detail_not_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self._run(tmp, 12280000, with_detail=False)
            self.assertFalse(r.success)


if __name__ == "__main__":
    unittest.main()
