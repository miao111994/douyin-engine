import unittest

import numpy as np

from quality.aesthetic import black_border_ratio, segment_clarity
from quality.gate import title_variants_check


class TitleVariantsQcTest(unittest.TestCase):
    def test_three_variants_two_styles_pass(self):
        ok, _ = title_variants_check({
            "title_variants": ["不给他们看——傲娇本娇", "嘴上说不热，手却很诚实",
                               "老婆都不好意思，他却护得紧紧的"],
            "title_variant_styles": ["无色底·白字黑描边+关键词黄字",
                                     "无色底·粗黑描边白字",
                                     "无色底·衬线白字黑描边"]})
        self.assertTrue(ok)

    def test_missing_or_single_style_fails(self):
        self.assertFalse(title_variants_check({})[0])
        self.assertFalse(title_variants_check({
            "title_variants": ["一", "二", "三"],
            "title_variant_styles": ["黄字", "黄字", "黄字"]})[0])
        self.assertFalse(title_variants_check({
            "title_variants": ["同题", "同题", "同题"],
            "title_variant_styles": ["a", "b", "c"]})[0])

    def test_sensitive_variant_blocks(self):
        ok, detail = title_variants_check({
            "title_variants": ["老婆不好意思脱？", "嘴上说不热", "护得紧紧的"],
            "title_variant_styles": ["a", "b"]})
        self.assertFalse(ok)
        self.assertIn("脱", detail)


class FullFrameQcTest(unittest.TestCase):
    def test_bottom_black_bar_detected_dark_texture_not(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(60, 200, (640, 360, 3)).astype(float)
        self.assertLess(max(black_border_ratio([frame]).values()), 0.85)
        barred = frame.copy()
        barred[-80:] = 0  # 下方黑边
        self.assertGreater(black_border_ratio([barred])["bottom"], 0.85)
        dark = rng.integers(0, 40, (640, 360, 3)).astype(float)  # 暗场景有纹理
        self.assertLess(max(black_border_ratio([dark]).values()), 0.85)

    def test_segment_clarity_flags_blur_segment(self):
        rng = np.random.default_rng(1)
        sharp = rng.integers(0, 255, (640, 360, 3)).astype(float)
        flat = np.full((640, 360, 3), 120.0)
        segs = segment_clarity([flat] * 3 + [sharp] * 6)
        self.assertLess(segs[0], 60)
        self.assertGreater(segs[2], 60)


if __name__ == "__main__":
    unittest.main()
