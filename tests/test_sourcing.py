import tempfile
import unittest
from pathlib import Path

from sourcing.adapters import DTKAdapter, ManualAdapter
from sourcing.base import Adapter, FetchResult, canonical_id
from sourcing.router import SourcingRouter


class FakeAdapter(Adapter):
    def __init__(self, name, success):
        self.name = name
        self._success = success

    def fetch(self, url, dest_dir, timeout_s=240):
        if self._success:
            p = Path(dest_dir) / "fake.mp4"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fake")
            return FetchResult(True, self.name, url, file_path=str(p),
                               resolution="720x1280", latency_s=0.1)
        return FetchResult(False, self.name, url, error="boom", latency_s=0.1)


class TestSourcing(unittest.TestCase):
    def test_canonical_ids(self):
        self.assertEqual(
            canonical_id("https://www.bilibili.com/video/BV1RKsW6XE1m/?spm=1"),
            "bilibili:BV1RKsW6XE1m")
        self.assertEqual(
            canonical_id("https://www.douyin.com/video/7409401330432757031"),
            "douyin:7409401330432757031")
        self.assertEqual(
            canonical_id("https://www.huya.com/video/play/1133042328.html"),
            "huya:1133042328")

    def test_router_fallback_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = SourcingRouter(
                [FakeAdapter("dtk", False), FakeAdapter("yt_dlp", True),
                 FakeAdapter("manual", True)],
                Path(tmp) / "src", Path(tmp) / "reg.jsonl")
            r = router.fetch("https://www.douyin.com/video/123")
            self.assertTrue(r.success)
            self.assertEqual(r.path_used, "yt_dlp")
            self.assertEqual([a["path"] for a in r.attempts], ["dtk", "yt_dlp"])

    def test_router_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = SourcingRouter([FakeAdapter("yt_dlp", True)],
                                    Path(tmp) / "src", Path(tmp) / "reg.jsonl")
            url = "https://www.bilibili.com/video/BV1RKsW6XE1m"
            first = router.fetch(url)
            second = router.fetch(url + "/?spm_id_from=333")
            self.assertTrue(first.success and second.success)
            self.assertEqual(second.attempts[0]["path"], "dedup")
            self.assertEqual(second.latency_s, 0.0)

    def test_router_all_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = SourcingRouter([FakeAdapter("a", False),
                                     FakeAdapter("b", False)],
                                    Path(tmp), Path(tmp) / "reg.jsonl")
            r = router.fetch("https://example.com/v/1")
            self.assertFalse(r.success)
            self.assertEqual(len(r.attempts), 2)

    def test_dtk_down_reports_cleanly(self):
        # Nothing listens on this port; adapter must not raise.
        r = DTKAdapter("http://127.0.0.1:59999").fetch(
            "https://www.douyin.com/video/123", "/tmp")
        self.assertFalse(r.success)
        self.assertIn("down", r.error)

    def test_manual_local_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "clip.mp4"
            src.write_bytes(b"x")
            r = ManualAdapter().fetch(str(src), Path(tmp) / "out")
            self.assertTrue(r.success)
            self.assertTrue(Path(r.file_path).exists())


if __name__ == "__main__":
    unittest.main()


class TestHuyaMaterial(unittest.TestCase):
    def test_extract_media_mp4_preferred(self):
        from sourcing.adapters import extract_huya_material_media
        html = ('<a href="http://cdn.example.com/rec/x.m3u8">a</a>'
                '<video src="http://cdn.example.com/leaf/1/source.mp4"></video>'
                '<video src="http://cdn.example.com/leaf/1/source.mp4"></video>')
        self.assertEqual(extract_huya_material_media(html),
                         ["http://cdn.example.com/leaf/1/source.mp4",
                          "http://cdn.example.com/rec/x.m3u8"])
        self.assertEqual(extract_huya_material_media("<p>none</p>"), [])

    def test_related_ids(self):
        from sourcing.adapters import extract_related_material_ids
        html = ('huya.com/material/play/111 huya.com/material/play/222 '
                'huya.com/material/play/111')
        self.assertEqual(extract_related_material_ids(html, exclude="111"),
                         ["222"])

    def test_search_url_and_title(self):
        from sourcing.adapters import (extract_material_title,
                                      huya_material_search_url)
        url = huya_material_search_url("志龙798")
        self.assertIn("/material/search?w=", url)
        self.assertNotIn("志龙", url)  # 已 URL 编码
        html = "<title>12.14 志龙798直播名场面_户外杂谈_虎牙素材库</title>"
        self.assertEqual(extract_material_title(html),
                         "12.14 志龙798直播名场面")
        self.assertEqual(extract_material_title("<p>x</p>"), "")

    def test_adapter_skips_non_material(self):
        from sourcing.adapters import HuyaMaterialAdapter
        r = HuyaMaterialAdapter().fetch(
            "https://www.douyin.com/video/123", "/tmp")
        self.assertFalse(r.success)
        self.assertIn("not a huya material", r.error)


class TestDouyinStandalone(unittest.TestCase):
    def test_parse_aweme_id(self):
        from sourcing.douyin_standalone import parse_aweme_id
        self.assertEqual(
            parse_aweme_id("https://www.douyin.com/video/7409401330432757031"),
            "7409401330432757031")
        self.assertIsNone(parse_aweme_id("https://www.huya.com/material/play/1"))

    def test_select_best_tier_prefers_resolution(self):
        from sourcing.douyin_standalone import select_best_tier
        video = {"bit_rate": [
            {"gear_name": "normal_540_0", "bit_rate": 900000,
             "play_addr": {"width": 576, "height": 1024, "url_list": ["a"]}},
            {"gear_name": "normal_1080_0", "bit_rate": 700000,
             "play_addr": {"width": 1080, "height": 1920, "url_list": ["b"]}}]}
        urls, gear, w, h = select_best_tier(video)
        self.assertEqual((gear, w, h), ("normal_1080_0", 1080, 1920))
