import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from editing.pipeline import (EditSpec, build_ass, build_filter, source_framing_ok,
                              clip_subtitles, render_clip)
from publish.package import build_package
from quality.gate import check_clip


def valid_preflight():
    """构造 validate_preflight 能过的完整前置门 schema（QC P0）。"""
    return {
        "verdict": "pass", "pass": True,
        "source_gate": {
            "verdict": "pass", "pass": True,
            "acceptable_for_edit": True, "failed": [], "warnings": [],
            "checks": {}, "metrics": {"width": 1080, "height": 1920},
            "remediation": []},
        "burned_prescreen": {
            "tier": "no_signal", "score": 0.1, "frames": 12,
            "metrics": {}, "detail": "未检出文字信号（合成测试）"},
        "bgm_fit": {
            "status": "ran", "selected": "测试曲",
            "selected_track": {"name": "测试曲", "title": "测试曲",
                               "gate_pass": True},
            "tracks": [{"name": "测试曲", "gate_pass": True}]},
    }


class TestEditSpec(unittest.TestCase):
    def test_template_duration_bounds(self):
        with self.assertRaises(ValueError):
            EditSpec(source=__file__, template="romantic",
                     duration_s=45).validate()
        with self.assertRaises(ValueError):
            EditSpec(source=__file__, template="humor",
                     duration_s=10).validate()

    def test_filter_modes(self):
        spec = EditSpec(source=__file__, title="志龙遗忘录")
        fc, mode = build_filter(spec, 1080, 1920)
        self.assertEqual(mode, "crop_9_16")
        self.assertIn("drawtext", fc)
        fc, mode = build_filter(spec, 1920, 1080)
        # 用户2026-12-21驳回反馈覆盖决策12降级:横屏也真9:16主体裁切
        self.assertEqual(mode, "crop_9_16_landscape")
        self.assertNotIn("gblur", fc)
        self.assertIn("1080:1920", fc)
        self.assertNotIn("drawbox", fc)  # 用户2026-12-21:顶部黄边/色条禁止
        self.assertNotIn("fade=t=in", fc)  # no black fade-in (decision 12)

    def test_crop_bottom_burned_subtitle_band(self):
        spec = EditSpec(source=__file__, template="humor", duration_s=22,
                        crop_bottom_ratio=0.10)
        fc, _ = build_filter(spec, 1920, 1080)
        self.assertIn("crop=iw:'floor(ih*0.900/2)*2':0:0", fc)

    def test_subtitles_ass_and_window(self):
        segs = [{"start": 8.0, "end": 12.0, "text": "窗外"},
                {"start": 12.0, "end": 15.5, "text": "我真的不是很能吃辣"},
                {"start": 58.0, "end": 65.0, "text": "尾巴裁剪"}]
        subs = clip_subtitles(segs, start_s=10.0, duration_s=50.0)
        self.assertEqual([s["text"] for s in subs],
                         ["窗外", "我真的不是很能吃辣", "尾巴裁剪"])
        self.assertEqual(subs[0]["start"], 0.0)
        self.assertEqual(subs[-1]["end"], 50.0)
        ass = build_ass(subs)
        self.assertIn("Dialogue: 0,0:00:02.00,0:00:05.50", ass)
        spec = EditSpec(source=__file__, template="humor", duration_s=50,
                        subtitles=subs)
        fc, _ = build_filter(spec, 1280, 720, ass_path="/tmp/x.ass")
        self.assertIn("subtitles='/tmp/x.ass'", fc)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class TestRenderQualityPackage(unittest.TestCase):
    def test_end_to_end_synthetic(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "src.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error",
                 "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
                 "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                 "-t", "20", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-shortest", str(src)], check=True)
            bgm = td / "bgm.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                 "-i", "sine=frequency=660:sample_rate=44100", "-t", "16",
                 str(bgm)], check=True)
            result = render_clip(EditSpec(
                source=str(src), template="romantic", duration_s=16,
                title="测试标题", caption="命题句文案",
                hook_type="命题标题常驻", bgm_path=str(bgm),
                bgm_title="测试曲", bgm_beat_s=11.2,
                highlight_at_s=11.2, highlight_text="就是这里",
                source_identifier_checked=True, subtitle_sync_checked=True,
                bgm_mood_match="浪漫抒情垫底（合成测试判定）",
                decorative_border_checked=True,
                bgm_single_track_checked=True, internal_iterations=3,
                ai_watermark_checked=True, tags=["浪漫"],
                title_variants=["测试标题", "她笑了？", "嘴上说不热"],
                title_variant_styles=["白字描边", "白橙悬念", "青蓝反差"],
                allow_lowres_source=True, output=str(td / "clip.mp4"),
                # 测试隔离：关影子避免污染生产日志 data/highlight_shadow.jsonl
                highlight_shadow_enabled=False,
                use_hyperframes=False))  # 旧烧录路径;包装默认开另测
            # QC P0：无preflight前置门必FAIL，注入合法preflight+观感证据后才过
            self.assertFalse(check_clip(result["clip"], "romantic",
                                        meta=result)
                             ["checks"]["preflight_gates"]["pass"])
            result = dict(result, preflight=valid_preflight(),
                          look_checked=True,
                          look_check_detail="抽帧目检清晰细腻（合成测试）",
                          look_checked_by="test", look_frames=6)
            quality = check_clip(result["clip"], "romantic", meta=result)
            self.assertTrue(quality["checks"]["preflight_gates"]["pass"],
                            quality["checks"]["preflight_gates"])
            self.assertTrue(quality["look_check"].startswith("passed:"))
            # 无meta证据不得绕过硬项
            self.assertFalse(check_clip(result["clip"], "romantic")["pass"])
            no_evidence = dict(result, source_identifier_checked=False,
                               subtitle_sync_checked=False, bgm_mood_match="",
                               decorative_border_checked=False,
                               bgm_single_track_checked=False,
                               internal_iterations=0,
                               kicker="志龙798 × 闪闪", subtitles=3)
            nc = check_clip(result["clip"], "romantic",
                            meta=no_evidence)["checks"]
            self.assertFalse(nc["no_source_identifier"]["pass"])
            self.assertFalse(nc["subtitle_sync"]["pass"])
            self.assertFalse(nc["bgm_mood_match"]["pass"])
            self.assertFalse(nc["internal_iterations_3"]["pass"])
            bad = dict(result, bgm_beat_s=5.0)
            self.assertFalse(
                check_clip(result["clip"], "romantic", meta=bad)
                ["checks"]["bgm_beat_aligned"]["pass"])
            self.assertTrue(quality["pass"], quality)
            # QC P0：warnings未处置拒绝打包，全覆盖处置后才打包
            self.assertEqual(quality["warnings_undisposed"],
                             quality["warnings"])
            if quality["warnings"]:
                with self.assertRaises(ValueError):
                    build_package(result, quality, title="测试标题",
                                  caption="文案", tags=["浪漫"],
                                  out_dir=str(td / "packages"),
                                  date="2026-12-21")
            disposition = {w: "合成测试已逐条处置，可接受"
                           for w in quality["warnings"]}
            pkg = build_package(result, quality, title="测试标题",
                                caption="文案", tags=["浪漫"],
                                out_dir=str(td / "packages"),
                                date="2026-12-21",
                                warnings_disposition=disposition)
            self.assertEqual(pkg["status"], "awaiting_user_approval")
            self.assertEqual(pkg["preflight"], valid_preflight())
            self.assertEqual(pkg["warnings_disposition"], disposition)
            self.assertTrue(Path(pkg["package_md"]).exists())

    def test_package_refuses_failed_quality(self):
        with self.assertRaises(ValueError):
            build_package({"clip": "x.mp4"}, {"pass": False},
                          title="t", caption="c", tags=[])


if __name__ == "__main__":
    unittest.main()


class TestSelectHighlight(unittest.TestCase):
    def _segs(self):
        return [
            {"start": 0, "end": 5, "text": "开场白平平无奇的一句话啊"},
            {"start": 20, "end": 28, "text": "我跟你说真的！这件事太好笑了哈哈"},
            {"start": 28, "end": 36, "text": "你知道吗？他当场就愣住了真的"},
            {"start": 36, "end": 44, "text": "记住啊兄弟们这就是反差！"},
            {"start": 44, "end": 52, "text": "最后收个尾大家都笑疯了哈哈哈"},
            {"start": 90, "end": 95, "text": "尾声"},
        ]

    def test_picks_dense_punchy_window(self):
        from editing.transcribe import select_highlight
        best = select_highlight(self._segs(), min_s=30, max_s=60)
        self.assertIsNotNone(best)
        self.assertEqual(best["start_s"], 20)
        self.assertTrue(30 <= best["duration_s"] <= 60)

    def test_sparse_returns_none(self):
        from editing.transcribe import select_highlight
        self.assertIsNone(select_highlight(
            [{"start": 0, "end": 3, "text": "短"}], min_s=30, max_s=60))


class TestSourceFramingGate(unittest.TestCase):
    def test_720p_landscape_rejected(self):
        self.assertFalse(source_framing_ok(1280, 720)[0])

    def test_1080p_landscape_ok(self):
        self.assertTrue(source_framing_ok(1920, 1080)[0])

    def test_vertical_ok(self):
        self.assertTrue(source_framing_ok(1080, 1920)[0])
        self.assertFalse(source_framing_ok(540, 960)[0])


class TestSameSourceTightening(unittest.TestCase):
    """2026-12-21 同源对比+监工收紧回归。"""
    def test_humor_min_15(self):
        from editing.pipeline import TEMPLATES
        self.assertEqual(TEMPLATES["humor"]["min_s"], 15)

    def test_bgm_title_only_fails(self):
        import tempfile, os
        from quality.gate import check_clip
        # 用同源成片实测:只有曲名无文件 -> bgm_present 不过
        clip = "../hidden_files/same-source-test/our-cut.mp4"
        if not os.path.exists(clip):
            self.skipTest("no clip")
        meta = {"reframe": "crop_9_16_landscape", "title": "t",
                "hook_type": "悬念画面+疑问句", "bgm_title": "只有曲名",
                "bgm_beat_s": 9.8, "highlight_at_s": 9.8,
                "highlight_text": "??", "subtitles": 7}
        r = check_clip(clip, template="humor", meta=meta)
        self.assertFalse(r["checks"]["bgm_present"]["pass"])
        meta["bgm_path"] = "../hidden_files/run-2026-12-21-1405/bgm-original-loop.wav"
        r2 = check_clip(clip, template="humor", meta=meta)
        self.assertTrue(r2["checks"]["bgm_present"]["pass"])
        self.assertTrue(r2["checks"]["duration_template"]["pass"])  # 19.5s现过
