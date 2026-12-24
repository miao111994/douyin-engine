"""E轨：BGM 门分模板阈值校准（2026-12-24 实测落码）。

校准样本：本地池 9 首有标签 loop。humor_contrast 正例 margin
0.041-0.050 / 负例最高 0.013，阈值 0.03；romance 正负重叠、
sassy/stage_game 无正例，均不硬校准保持 CLAP2 默认 0.08。
"""
import unittest

from editing.bgm_fit import (TEMPLATE_CALIBRATION, TEMPLATE_MARGIN_MIN,
                             Clap2Onnx, make_profile, margin_min_for,
                             profile_from_dict)


class TemplateGateTest(unittest.TestCase):
    def test_humor_calibrated_threshold(self):
        prof = make_profile("humor_contrast", scene_en="funny")
        self.assertEqual(prof.template, "humor_contrast")
        self.assertEqual(margin_min_for(prof, Clap2Onnx.__new__(Clap2Onnx)),
                         0.03)

    def test_uncalibrated_templates_keep_default(self):
        clap = Clap2Onnx.__new__(Clap2Onnx)
        for tmpl in ("romance", "sassy_teasing", "stage_game"):
            prof = make_profile(tmpl, scene_en="s")
            self.assertEqual(margin_min_for(prof, clap), 0.08, tmpl)
            self.assertNotIn(tmpl, TEMPLATE_MARGIN_MIN)

    def test_no_template_profile_default(self):
        prof = profile_from_dict({"scene_en": "s", "transcript_en": "t",
                                  "emotion_en": [], "positive_prompts": ["a"],
                                  "negative_prompts": ["b"]})
        self.assertIsNone(prof.template)
        self.assertEqual(margin_min_for(prof, None), 0.08)

    def test_profile_from_dict_template(self):
        prof = profile_from_dict({"template": "humor_contrast",
                                  "scene_en": "funny scene"})
        self.assertEqual(prof.template, "humor_contrast")
        self.assertEqual(margin_min_for(prof, None), 0.03)

    def test_calibration_evidence_recorded(self):
        self.assertEqual(TEMPLATE_CALIBRATION["humor_contrast"]["pos_pass"],
                         "3/3")
        self.assertEqual(TEMPLATE_CALIBRATION["stage_game"]["pos_n"], 0)
        self.assertIsNone(TEMPLATE_CALIBRATION["romance"]["threshold"])


if __name__ == "__main__":
    unittest.main()
