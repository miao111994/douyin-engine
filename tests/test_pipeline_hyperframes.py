"""HyperFrames 包装层接 pipeline（默认启用）测试。"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from editing.pipeline import EditSpec, build_filter, packaging_subtitles, render_clip
from quality.gate import check_clip

ENGINE = Path(__file__).resolve().parent.parent
WRAPPED = (ENGINE.parent / "hidden_files/rea-hyperframes-audit"
           / "install-validation/wrapped-916.mp4")


def _synthetic_src(td, seconds=16):
    src = Path(td) / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
         "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(src)], check=True)
    return src


def _spec(src, out, **kw):
    return EditSpec(
        source=str(src), template="humor", duration_s=15,
        title="她等的人来了", title_accent="来了",
        subtitles=[{"start": 0.3, "end": 2.0, "text": "我都**不好意思**了"},
                   {"start": 2.5, "end": 4.0, "text": "做兄弟在心中",
                    "keywords": ["兄弟"]}],
        highlight_at_s=3.0, highlight_text="就是这句",
        # 测试隔离：本文件测包装层，关影子避免污染生产日志
        # data/highlight_shadow.jsonl（影子本身在 test_highlight_shadow 测）
        highlight_shadow_enabled=False,
        output=str(out), **kw)


class TestPackagingWiring(unittest.TestCase):
    def test_default_enabled(self):
        self.assertTrue(EditSpec(source=__file__).use_hyperframes)

    def test_packaging_subtitles_keywords(self):
        track = packaging_subtitles(_spec("x", "y"))
        self.assertEqual(track[0]["text"], "我都不好意思了")
        self.assertEqual(track[0]["keywords"], ["不好意思"])
        self.assertEqual(track[1]["keywords"], ["兄弟"])

    def test_caption_fallback_track(self):
        spec = EditSpec(source=__file__, template="romantic", duration_s=20,
                        caption="命题句文案")
        track = packaging_subtitles(spec)
        self.assertEqual(len(track), 1)
        self.assertEqual(track[0]["text"], "命题句文案")

    def test_clean_base_filter_burns_no_text(self):
        spec = _spec("x", "y")
        fc, _ = build_filter(spec, 1080, 1920, ass_path="/tmp/x.ass",
                             burn_text=False)
        self.assertNotIn("drawtext", fc)
        self.assertNotIn("subtitles=", fc)
        fc2, _ = build_filter(spec, 1080, 1920, ass_path="/tmp/x.ass")
        self.assertIn("drawtext", fc2)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class TestRenderWithPackaging(unittest.TestCase):
    def test_render_defaults_to_hyperframes(self):
        with tempfile.TemporaryDirectory() as td:
            src = _synthetic_src(td)
            out = Path(td) / "clip.mp4"
            seen = {}

            def fake_wrap(base, output, **kw):
                seen.update(base=str(base), **kw)
                shutil.copy2(base, output)
                return {"output": str(output), "width": 1080, "height": 1920,
                        "duration_s": 15.0, "size_bytes": Path(output).stat().st_size,
                        "has_audio": True, "render_s": 1.0,
                        "cli_version": "0.10.58", "style": kw["style"],
                        "workdir": None}

            with mock.patch("hyperpack.hyperframes_wrap.wrap_video", fake_wrap):
                result = render_clip(_spec(src, out))
            self.assertTrue(out.exists())
            self.assertTrue(Path(result["base_clip"]).exists())  # 底片保留
            self.assertEqual(result["packaging"], "hyperframes")
            self.assertTrue(result["packaging_no_black_box"])
            self.assertEqual(seen["title_accent"], "来了")
            self.assertEqual(seen["highlight_at"], 3.0)
            self.assertEqual(len(result["subtitle_track"]), 2)

    def test_wrap_failure_keeps_base_and_raises(self):
        with tempfile.TemporaryDirectory() as td:
            src = _synthetic_src(td)
            out = Path(td) / "clip.mp4"
            with mock.patch("hyperpack.hyperframes_wrap.wrap_video",
                            side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError) as ctx:
                    render_clip(_spec(src, out))
            self.assertIn("不静默降级", str(ctx.exception))
            self.assertTrue((Path(td) / "clip.base.mp4").exists())
            self.assertFalse(out.exists())  # 不冒充包装成片

    def test_switch_off_old_path(self):
        with tempfile.TemporaryDirectory() as td:
            src = _synthetic_src(td)
            out = Path(td) / "clip.mp4"
            result = render_clip(_spec(src, out, use_hyperframes=False))
            self.assertTrue(out.exists())
            self.assertEqual(result["packaging"], "ffmpeg")
            self.assertFalse((Path(td) / "clip.base.mp4").exists())


@unittest.skipUnless(WRAPPED.exists(), "wrapped validation clip required")
class TestQcPackagingChecks(unittest.TestCase):
    def _meta(self, **over):
        meta = {"packaging": "hyperframes", "packaging_enabled": True,
                "hyperframes": {"cli_version": "0.10.58", "width": 1080,
                                "height": 1920, "render_s": 30.9},
                "base_clip": "base.mp4", "packaging_no_black_box": True,
                "title": "她等的人来了", "title_accent": "来了",
                "subtitle_track": [{"start": 0.3, "end": 2.0, "text": "一句话"}]}
        meta.update(over)
        return meta

    def test_packaging_checks_pass(self):
        checks = check_clip(str(WRAPPED), "humor", meta=self._meta())["checks"]
        for name in ("packaging_hyperframes", "packaging_no_black_box",
                     "packaging_title_present", "packaging_subtitle_track"):
            self.assertTrue(checks[name]["pass"], (name, checks[name]))

    def test_no_evidence_fails(self):
        checks = check_clip(str(WRAPPED), "humor", meta={})["checks"]
        self.assertFalse(checks["packaging_hyperframes"]["pass"])

    def test_bad_track_fails(self):
        meta = self._meta(subtitle_track=[{"start": 5.0, "end": 4.0, "text": "x"}])
        checks = check_clip(str(WRAPPED), "humor", meta=meta)["checks"]
        self.assertFalse(checks["packaging_subtitle_track"]["pass"])

    def test_disabled_warns_not_fails(self):
        meta = {"packaging": "ffmpeg", "packaging_enabled": False}
        result = check_clip(str(WRAPPED), "humor", meta=meta)
        self.assertTrue(result["checks"]["packaging_hyperframes"]["pass"])
        self.assertIn("packaging_hyperframes", result["warnings"])


if __name__ == "__main__":
    unittest.main()
