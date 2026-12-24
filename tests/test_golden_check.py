"""金标质检测试：正样本过、负样本逐项拦、起音对齐、基线退步。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quality.golden_check import (
    build_baseline, check_subtitle_onset, check_title_pixels,
    compare_to_baseline, golden_checks, load_baseline, title_metrics,
    voice_onsets_from_rms, voice_onsets_from_segments,
)

FIX = Path(__file__).parent / "fixtures" / "golden"
# 金标 JPG 为二进制样本，不随公开仓分发；缺样本时跳过相关测试不报错
HAS_GOLDEN = all((FIX / n).exists() for n in (
    "pos_v6_t2.jpg", "pos_v6_t12.jpg", "pos_render_bold.jpg",
    "neg_torn.jpg", "neg_color_block.jpg", "neg_black_box.jpg",
    "neg_yellow_edge.jpg"))
BOX = (0, 0, 1080, 180)   # fixture 本身即标题带裁切


def load(name):
    return np.asarray(Image.open(FIX / name).convert("RGB"))


FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"


def render_title(size, bg, text="第一眼就是妖娆型？"):
    """真粗体白字 2px 黑描边无色底，对齐 hyperpack 标题 CSS。"""
    img = Image.new("RGB", (1080, 180), bg)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, size)
    bb = d.textbbox((0, 0), text, font=f, stroke_width=2)
    d.text(((1080 - (bb[2] - bb[0])) // 2 - bb[0],
            (180 - (bb[3] - bb[1])) // 2 - bb[1]),
           text, font=f, fill=(255, 255, 255),
           stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(img)


@unittest.skipUnless(HAS_GOLDEN, "缺金标样本 fixtures/golden/*.jpg")
class GoldenSamplesTest(unittest.TestCase):
    def test_positives_pass(self):
        for name in ("pos_v6_t2.jpg", "pos_v6_t12.jpg", "pos_render_bold.jpg"):
            r = check_title_pixels(load(name), BOX)
            self.assertTrue(r["pass"], f"{name}: {r['detail']}")

    def test_torn_blocked_by_glyph_metrics(self):
        r = check_title_pixels(load("neg_torn.jpg"), BOX)
        self.assertFalse(r["pass"])
        # 撕裂碎片 p90 字高低，surv2/stroke 降警告，frag 硬拦兜底
        self.assertIn("frag", " ".join(r["reasons"]))
        self.assertIn("surv2", " ".join(r["warns"]))
        self.assertLess(r["metrics"]["surv2"], 0.1)
        self.assertGreater(r["metrics"]["frag_ratio"], 0.3)
        self.assertGreater(r["metrics"]["stroke_ratio"], 1.5)

    def test_color_block_blocked(self):
        r = check_title_pixels(load("neg_color_block.jpg"), BOX)
        self.assertFalse(r["pass"])
        self.assertIn("黄色整行", " ".join(r["reasons"]))

    def test_black_box_blocked(self):
        r = check_title_pixels(load("neg_black_box.jpg"), BOX)
        self.assertFalse(r["pass"])
        joined = " ".join(r["reasons"])
        self.assertIn("黑整行", joined)

    def test_yellow_edge_blocked(self):
        r = check_title_pixels(load("neg_yellow_edge.jpg"), BOX)
        self.assertFalse(r["pass"])
        self.assertIn("黄色整行", " ".join(r["reasons"]))

    def test_separation_margin(self):
        """正负 surv2 分离带：正样本最低仍高于撕裂 10 倍量级。"""
        pos = min(title_metrics(load(n), BOX)["surv2"] for n in
                  ("pos_v6_t2.jpg", "pos_v6_t12.jpg", "pos_render_bold.jpg"))
        torn = title_metrics(load("neg_torn.jpg"), BOX)["surv2"]
        self.assertGreater(pos, 0.4)
        self.assertLess(torn, 0.05)

    def test_downscaled_frame_still_judged(self):
        """540 宽（半尺寸）正样本仍过、撕裂仍拦（侵蚀步数按宽比缩放）。"""
        for name, expect in (("pos_v6_t2.jpg", True), ("neg_torn.jpg", False)):
            small = np.asarray(Image.open(FIX / name).convert("RGB")
                               .resize((540, 90)))
            r = check_title_pixels(small, (0, 0, 540, 90))
            self.assertEqual(r["pass"], expect, f"{name}: {r['detail']}")

    def test_default_title_box_on_full_frame(self):
        """整帧输入走默认标题带：把正样本贴回 1080x1920 顶部。"""
        frame = np.full((1920, 1080, 3), 60, dtype=np.uint8)
        frame[90:270] = load("pos_v6_t2.jpg")
        r = check_title_pixels(frame)
        self.assertTrue(r["pass"], r["detail"])
        self.assertEqual(r["metrics"]["title_box"], [0, 90, 1080, 360])

    def test_path_input(self):
        r = check_title_pixels(str(FIX / "pos_v6_t2.jpg"), BOX)
        self.assertTrue(r["pass"], r["detail"])


@unittest.skipUnless(Path(FONT).exists(), "缺 NotoSerifCJK-Bold 字体")
class UniformBgAndSmallTitleTest(unittest.TestCase):
    """监工 FAIL 修复：dom 硬拦误拦均匀背景；46px surv2/stroke 误拦。"""

    def test_uniform_backgrounds_pass_dom_warn_only(self):
        for bg in ((30, 60, 140),      # 纯色蓝
                   (235, 235, 232),    # 白墙
                   (20, 20, 90),       # LED 墙深蓝
                   (180, 30, 40)):     # 纯色红
            r = check_title_pixels(render_title(92, bg), BOX)
            self.assertGreater(r["metrics"]["dom_all"], 0.45, bg)
            self.assertTrue(r["pass"], f"{bg}: {r['detail']}")
            self.assertEqual(r["reasons"], [])
            self.assertTrue(r["warn"])   # dom 只警告
            self.assertIn("主导色", " ".join(r["warns"]))

    def test_half_size_title_not_hard_blocked(self):
        for bg in ((30, 60, 140), (235, 235, 232)):
            r = check_title_pixels(render_title(46, bg), BOX)
            # 原始指标确实越线（修复前硬拦），现只警告
            self.assertLess(r["metrics"]["surv2"], 0.2, r["detail"])
            self.assertTrue(r["pass"], f"{bg}: {r['detail']}")
            self.assertEqual(r["reasons"], [])
            self.assertIn("小字号只警告", " ".join(r["warns"]))

    @unittest.skipUnless(HAS_GOLDEN, "缺金标样本 fixtures/golden/*.jpg")
    def test_negatives_still_blocked_without_dom(self):
        """dom 降警告后，色块/黑底/黄边/撕裂仍被整行/frag 指标拦，
        且拦截理由里不再出现主导色。"""
        expect = {"neg_torn.jpg": "frag",
                  "neg_color_block.jpg": "黄色整行",
                  "neg_black_box.jpg": "黑整行",
                  "neg_yellow_edge.jpg": "黄色整行"}
        for name, kw in expect.items():
            r = check_title_pixels(load(name), BOX)
            self.assertFalse(r["pass"], name)
            joined = " ".join(r["reasons"])
            self.assertIn(kw, joined, name)
            self.assertNotIn("主导色", joined, name)


class SubtitleOnsetTest(unittest.TestCase):
    def test_aligned_passes(self):
        subs = [{"start": 0.5}, {"start": 2.0}, {"start": 3.6}]
        onsets = [0.55, 1.95, 3.7]
        r = check_subtitle_onset(subs, onsets)
        self.assertTrue(r["pass"], r["detail"])
        self.assertLessEqual(r["stats"]["median_abs_s"], 0.25)

    def test_shifted_subtitles_fail(self):
        subs = [1.1, 2.6, 4.2]          # 整体晚 0.6s
        onsets = [0.5, 2.0, 3.6]
        r = check_subtitle_onset(subs, onsets)
        self.assertFalse(r["pass"])
        self.assertAlmostEqual(r["stats"]["median_delta_s"], 0.6, places=2)

    def test_no_onset_data_warns_not_blocks(self):
        r = check_subtitle_onset([0.5, 2.0], [])
        self.assertTrue(r["pass"])
        self.assertTrue(r["warn"])

    def test_laugh_onset_tuple_format(self):
        # extra_laugh_onsets = [(t, score), ...] 直接可用
        r = check_subtitle_onset([0.5], [(0.52, 0.9), (3.0, 0.7)])
        self.assertTrue(r["pass"], r["detail"])

    def test_onsets_from_segments_and_words(self):
        segs = [{"start": 0.5, "end": 1.8}, {"start": 2.0, "end": 3.4}]
        self.assertEqual(voice_onsets_from_segments(segs), [0.5, 2.0])
        words = [{"start": 0.52}, {"start": 0.9}]
        self.assertEqual(voice_onsets_from_segments(segs, words), [0.52, 0.9])

    def test_onsets_from_rms_rising_edge(self):
        rms = [[0.0, 0.01], [0.5, 0.01], [1.0, 0.08], [1.5, 0.07],
               [2.0, 0.01], [2.5, 0.09], [3.0, 0.08]]
        onsets = voice_onsets_from_rms(rms)
        self.assertEqual(onsets, [1.0, 2.5])


class BaselineTest(unittest.TestCase):
    def test_build_and_compare_no_regression(self):
        base = build_baseline(
            [{"clarity": 800, "surv2": 0.55, "glyph_ratio": 0.15},
             {"clarity": 900, "surv2": 0.60, "glyph_ratio": 0.16}],
            source="golden")
        self.assertEqual(base["metrics"]["clarity"], 850)
        alarms = compare_to_baseline(
            {"clarity": 820, "surv2": 0.58, "glyph_ratio": 0.15,
             "ssim": 0.92, "contrast": 12.0}, base)
        self.assertEqual(alarms, [])

    def test_regression_alarms(self):
        base = {"version": 1, "metrics": {"clarity": 850, "surv2": 0.58,
                                          "glyph_ratio": 0.15,
                                          "contrast": 12.0}}
        alarms = compare_to_baseline(
            {"clarity": 500, "surv2": 0.30, "glyph_ratio": 0.08,
             "ssim": 0.70, "contrast": 4.0}, base)
        joined = " ".join(alarms)
        for kw in ("清晰度", "surv2", "字芯占比", "SSIM", "对比度"):
            self.assertIn(kw, joined)

    def test_baseline_file_roundtrip(self):
        base = build_baseline([{"clarity": 800}], source="t")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "baseline.json"
            p.write_text(json.dumps(base), encoding="utf-8")
            self.assertEqual(load_baseline(p)["metrics"]["clarity"], 800)
            bad = Path(td) / "bad.json"
            bad.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_baseline(bad)


@unittest.skipUnless(HAS_GOLDEN, "缺金标样本 fixtures/golden/*.jpg")
class GoldenChecksAggregateTest(unittest.TestCase):
    def test_gate_compatible_format(self):
        checks = golden_checks(
            load("pos_v6_t2.jpg"), BOX,
            subtitles=[0.5, 2.0], voice_onsets=[0.52, 2.05],
            baseline=build_baseline([{"surv2": 0.6, "glyph_ratio": 0.16}]),
            current_metrics={"clarity": 800, "ssim": 0.95})
        self.assertEqual(set(checks), {"title_glyph_pixels",
                                       "subtitle_onset_align",
                                       "golden_regression"})
        for v in checks.values():
            self.assertEqual(set(v), {"pass", "warn", "detail"})
            self.assertTrue(v["pass"], v["detail"])


if __name__ == "__main__":
    unittest.main()
