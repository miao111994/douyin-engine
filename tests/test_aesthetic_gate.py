import tempfile
import unittest
from pathlib import Path

import numpy as np

from quality.aesthetic import (ass_checks, clarity, color_cast,
                               wcag_contrast, yellow_bar_ratio)

ASS_TMPL = """[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: {name},Sans,72,{primary},&H00FFFFFF,{outline},&H66000000,-1,0,0,0,100,100,1,0,{border},4,2,2,64,64,340,1
"""


def write_ass(tmp, **kw):
    p = Path(tmp) / "x.ass"
    p.write_text(ASS_TMPL.format(**kw), encoding="utf-8")
    return p


class AestheticTest(unittest.TestCase):
    def test_wcag_black_white_is_21(self):
        self.assertAlmostEqual(wcag_contrast((0, 0, 0), (255, 255, 255)),
                               21.0, places=1)
        self.assertLess(wcag_contrast((255, 255, 255), (200, 200, 200)), 4.5)

    def test_color_cast_warm_yellow(self):
        frame = np.zeros((64, 36, 3))
        frame[:] = (220, 180, 90)  # 暖黄
        du, dv = color_cast([frame])
        self.assertGreater(max(abs(du), abs(dv)), 8)
        gray = np.full((64, 36, 3), 128.0)
        du, dv = color_cast([gray])
        self.assertLess(max(abs(du), abs(dv)), 1)

    def test_yellow_bar_detected(self):
        frame = np.full((200, 100, 3), 100.0)
        frame[:6] = (255, 212, 0)  # 顶部黄条
        bars = yellow_bar_ratio([frame])
        self.assertGreater(bars["top"], 0.25)
        clean = np.full((200, 100, 3), 100.0)
        self.assertEqual(max(yellow_bar_ratio([clean]).values()), 0.0)

    def test_clarity_sharp_beats_blur(self):
        rng = np.random.default_rng(0)
        sharp = rng.integers(0, 255, (128, 72, 3)).astype(float)
        flat = np.full((128, 72, 3), 128.0)
        self.assertGreater(clarity([sharp]), clarity([flat]) + 60)

    def test_ass_borderstyle3_banned(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_ass(tmp, name="Sub", primary="&H00FFFFFF",
                          outline="&HCC1A1A1A", border=3)
            banned, worst, _ = ass_checks(p)
            self.assertEqual(banned, ["Sub"])
            self.assertGreaterEqual(worst, 4.5)  # 白字深描边对比度合格

    def test_ass_low_contrast_fails_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 白字 + 浅灰描边（&H00C8C8C8 BGR 同值）对比度不足
            p = write_ass(tmp, name="Sub", primary="&H00FFFFFF",
                          outline="&H00C8C8C8", border=1)
            banned, worst, _ = ass_checks(p)
            self.assertEqual(banned, [])
            self.assertLess(worst, 4.5)


if __name__ == "__main__":
    unittest.main()
