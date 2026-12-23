import unittest

from editing.highlight import (laughter_pause_signal, position_factor,
                               score_highlights, transcript_signal)
from editing.pipeline import TEMPLATES, build_ass, build_filter, EditSpec


SEGS = [
    {"start": 0, "end": 4, "text": "开场铺垫平平无奇"},
    {"start": 10, "end": 14, "text": "他没有小数点吗？真的假的！"},
    {"start": 16, "end": 19, "text": "哈哈哈哈笑死我了"},
    {"start": 24, "end": 28, "text": "走走走走走开车开车"},
]


class TestFiveSignals(unittest.TestCase):
    def test_transcript_punch_and_chant(self):
        pts = dict(transcript_signal(SEGS))
        self.assertTrue(any(10 <= t <= 14 for t in pts))   # 疑问/感叹
        self.assertTrue(any(24 <= t <= 28 for t in pts))   # chant重复

    def test_laughter_and_pause(self):
        pts = laughter_pause_signal(SEGS)
        self.assertTrue(any(16 <= t <= 19 for t, _ in pts))

    def test_fusion_picks_mid_late_peak_with_breakdown(self):
        r = score_highlights(
            40, segments=SEGS,
            audio_rms=[(2, 100), (17.5, 900), (26, 500)],
            frame_diff=[(2, 0.1), (17.5, 0.8)],
            danmaku=[(17.5, 50), (26, 20)])
        self.assertEqual(r["confidence"], "high")
        self.assertEqual(len(r["signals_present"]), 5)
        top = r["candidates"][0]
        self.assertTrue(14 <= top["at_s"] <= 20, top)
        self.assertIn("transcript", top["signals"])

    def test_missing_signals_not_faked(self):
        r = score_highlights(40, segments=SEGS)
        self.assertEqual(r["confidence"], "medium")  # 转写+笑声停顿两路
        self.assertIn("danmaku", r["signals_missing"])
        r0 = score_highlights(40)
        self.assertEqual(r0["candidates"], [])
        self.assertEqual(r0["confidence"], "none")

    def test_position_factor(self):
        self.assertEqual(position_factor(24, 40), 1.0)      # 60%
        self.assertLess(position_factor(1, 40), 0.5)        # 前3秒钩子区
        self.assertLess(position_factor(39, 40), 1.0)       # 尾部衰减


class TestTemplateParamsFromTeardown(unittest.TestCase):
    def test_params_present(self):
        self.assertEqual(TEMPLATES["romantic"]["title_style"], "proposition")
        self.assertEqual(TEMPLATES["humor"]["subtitle_font_px"], 96)
        self.assertIn("悬念画面+疑问句", TEMPLATES["humor"]["hook_types"])

    def test_title_styles_render(self):
        spec = EditSpec(source=__file__, template="romantic",
                        title="我妈二婚嫁给了爱情", duration_s=20)
        fc, _ = build_filter(spec, 1080, 1920)
        self.assertIn("0xFFD400", fc)  # 黄字命题标题，非简单白字
        spec2 = EditSpec(source=__file__, template="humor", duration_s=40,
                         title="他没有小数点吗？")
        fc2, _ = build_filter(spec2, 1280, 720)
        self.assertIn("0xE63946", fc2)  # 贴纸底衬
        self.assertNotIn("gblur", fc2)

    def test_subtitle_size_and_keyword(self):
        ass = build_ass([{"start": 0, "end": 2, "text": "没有**小数点**吗"}],
                        font_px=96)
        self.assertIn(",96,", ass)
        self.assertIn("00F7FF", ass)  # 关键词强调色


if __name__ == "__main__":
    unittest.main()
