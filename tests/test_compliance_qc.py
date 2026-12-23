import unittest

import numpy as np

from quality.aesthetic import ai_watermark_text_hits, title_black_block_ratio
from quality.compliance import check_package_texts, check_text


class ComplianceQcTest(unittest.TestCase):
    def test_sensitive_replace_blocks(self):
        r = check_package_texts(title="老婆不好意思脱？他：不给他们看！",
                                caption="浪漫日常", tags=["798"])
        self.assertFalse(r["pass"])
        self.assertEqual(r["blocking"][0]["word"], "脱")
        self.assertIn("tuo", r["blocking"][0]["replacements"])

    def test_homophone_and_whitelist_pass(self):
        self.assertTrue(check_package_texts(
            title="老婆不好意思tuo？", caption="脱口秀现场", tags=["脱单"])["pass"])

    def test_fail_and_normalized_evasion_block(self):
        self.assertFalse(check_package_texts(title="加 微 信 聊")["pass"])
        self.assertFalse(check_package_texts(caption="包涨粉")["pass"])

    def test_warn_not_block_and_all_fields(self):
        r = check_package_texts(title="傲娇本娇", caption="笑死我了", tags=["798"])
        self.assertTrue(r["pass"])
        self.assertTrue(r["warnings"])
        self.assertFalse(check_package_texts(
            title="好", subtitle_text="直接两个巴子")["pass"])

    def test_no_text_evidence_fails(self):
        self.assertFalse(check_package_texts()["pass"])

    def test_title_black_block_detected(self):
        frame = np.full((640, 360, 3), 120.0)
        frame[40:160, 20:340] = 5  # 标题黑底块
        self.assertGreater(title_black_block_ratio([frame]), 0.25)
        clean = np.full((640, 360, 3), 120.0)
        self.assertEqual(title_black_block_ratio([clean]), 0.0)

    def test_ai_watermark_text_hits(self):
        self.assertTrue(ai_watermark_text_hits({"caption": "AI生成内容"}))
        self.assertEqual(ai_watermark_text_hits({"caption": "浪漫日常"}), [])


if __name__ == "__main__":
    unittest.main()
