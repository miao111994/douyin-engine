"""HyperFrames 包装层单测：composition 生成、环境硬边界、装入核查。

渲染本身慢（约 6 倍实时），不进单测；渲染验证见
hidden_files/rea-hyperframes-audit/install-hyperframes.md 的实测记录。
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperpack.hyperframes_wrap import (  # noqa: E402
    ENCODE_CRF,
    ENCODE_PRESET,
    PINNED_VERSION,
    build_composition_html,
    build_env,
    check_install,
    encode_video_args,
    predict_capped,
    size_budget_bytes,
)

SUBS = [
    {"start": 0.3, "end": 2.0, "text": "我都不好意思了", "keywords": ["不好意思"]},
    {"start": 2.1, "end": 3.9, "text": "你才是必杀技", "keywords": ["必杀技"]},
]


class TestComposition(unittest.TestCase):
    def html(self, **kw):
        args = dict(title="她等的人来了", title_accent="来了", subtitles=SUBS, duration=6.0)
        args.update(kw)
        return build_composition_html(**args)

    def test_no_cdn_no_external(self):
        h = self.html()
        self.assertNotIn("http://", h)
        self.assertNotIn("https://", h)
        self.assertIn('src="gsap.min.js"', h)

    def test_title_accent_and_keyword(self):
        h = self.html()
        self.assertIn('<span class="accent">来了</span>', h)
        self.assertIn('<span class="kw">不好意思</span>', h)

    def test_subtitle_timing_tracks(self):
        h = self.html()
        self.assertIn('data-start="0.300"', h)
        self.assertIn('data-duration="1.700"', h)
        self.assertIn('data-width="1080"', h)
        self.assertIn('data-height="1920"', h)

    def test_escape_html(self):
        h = self.html(title="<script>alert(1)</script>", title_accent=None,
                      subtitles=[{"start": 0, "end": 1, "text": "<b>x</b>"}])
        self.assertNotIn("<script>alert", h)
        self.assertIn("&lt;b&gt;", h)

    def test_accent_missing_not_faked(self):
        h = self.html(title_accent="不存在的词")
        self.assertNotIn('class="accent"', h)

    def test_highlight_tween(self):
        self.assertIn("yoyo:true", self.html(highlight_at=4.0))
        self.assertNotIn("yoyo:true", self.html())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.html(style="matrix")
        with self.assertRaises(ValueError):
            self.html(subtitles=[{"start": 5, "end": 4, "text": "x"}])
        with self.assertRaises(ValueError):
            self.html(subtitles=[{"start": 5, "end": 7, "text": "x"}])  # 超片长

    def test_styles(self):
        for style in ("highlight", "editorial", "kinetic"):
            self.assertIn('id="title"', self.html(style=style))


class TestEnvHardBoundary(unittest.TestCase):
    def test_telemetry_off_and_no_heygen(self):
        os.environ["HEYGEN_API_KEY"] = "should-be-stripped"
        try:
            env = build_env()
        finally:
            del os.environ["HEYGEN_API_KEY"]
        self.assertEqual(env["HYPERFRAMES_NO_TELEMETRY"], "1")
        self.assertEqual(env["DO_NOT_TRACK"], "1")
        self.assertEqual(env["HYPERFRAMES_NO_UPDATE_CHECK"], "1")
        self.assertFalse(any(k.startswith("HEYGEN_") for k in env))
        # 临时/缓存/浏览器都在工作区磁盘，不在 /tmp
        self.assertNotIn("/tmp/", env["TMPDIR"])
        self.assertNotIn("/tmp/", env["HYPERFRAMES_BROWSER_PATH"])
        self.assertIn("hyperpack/browser", env["HYPERFRAMES_BROWSER_PATH"])


class TestInstall(unittest.TestCase):
    def test_pinned_install_ok(self):
        result = check_install()
        self.assertTrue(result["cli_exists"], result)
        self.assertTrue(result["browser_exists"], result)
        self.assertTrue(result["gsap_exists"], result)
        self.assertEqual(result["cli_version"], PINNED_VERSION)
        self.assertTrue(result["ok"], result)


class TestSizeEncode(unittest.TestCase):
    """体积默认：veryfast CRF22，预算 10MB/15s，超预算兜底 cap5M（2026-12-22 实验）。"""

    def test_default_encode_args(self):
        args = encode_video_args()
        self.assertEqual(ENCODE_PRESET, "veryfast")
        self.assertEqual(ENCODE_CRF, 22)
        self.assertIn("libx264", args)
        self.assertNotIn("-maxrate", args)

    def test_capped_fallback_args(self):
        args = encode_video_args(capped=True)
        self.assertIn("-maxrate", args)
        self.assertIn("5M", args)

    def test_predict_capped_from_base_bitrate(self):
        # 实测样本：底片0.815MB/s未触发兜底，1.77MB/s触发
        self.assertFalse(predict_capped(20_061_475, 24.6))
        self.assertTrue(predict_capped(43_628_014, 24.7))
        self.assertFalse(predict_capped(10**9, 0))

    def test_budget_15s_is_10mb(self):
        self.assertEqual(size_budget_bytes(15), 10_000_000)
        self.assertEqual(size_budget_bytes(30), 20_000_000)


if __name__ == "__main__":
    unittest.main()
