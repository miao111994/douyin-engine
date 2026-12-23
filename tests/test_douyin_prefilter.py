"""抖音源预筛离线测试：选档/成片风险/截断判定/播放量排名。
最终源门判定见 quality/source_gate.py（裁切放大+bpp+清晰度）。"""
import unittest

from sourcing.douyin_standalone import select_best_tier
from sourcing.source_gate import (duration_matches, finished_risk,
                                  rank_by_playcount)


class TestSelectBestTier(unittest.TestCase):
    def test_1080_bucket_beats_low_bitrate_1440_adapt(self):
        video = {"bit_rate": [
            {"gear_name": "adapt_lowest_1440_1", "bit_rate": 874362,
             "play_addr": {"width": 1440, "height": 2560,
                           "url_list": ["a"]}},
            {"gear_name": "normal_1080_0", "bit_rate": 1215732,
             "play_addr": {"width": 1080, "height": 1920,
                           "url_list": ["b"]}},
            {"gear_name": "normal_720_0", "bit_rate": 924268,
             "play_addr": {"width": 720, "height": 1280,
                           "url_list": ["c"]}}]}
        urls, gear, w, h = select_best_tier(video)
        self.assertEqual((gear, w, h), ("normal_1080_0", 1080, 1920))

    def test_within_1080_bucket_highest_bitrate(self):
        video = {"bit_rate": [
            {"gear_name": "1080_1_1", "bit_rate": 900000,
             "play_addr": {"width": 1080, "height": 1920,
                           "url_list": ["a"]}},
            {"gear_name": "normal_1080_0", "bit_rate": 2900000,
             "play_addr": {"width": 1920, "height": 1080,
                           "url_list": ["b"]}}]}
        self.assertEqual(select_best_tier(video)[1], "normal_1080_0")


class TestFinishedRisk(unittest.TestCase):
    def test_vertical_short_clip_high_risk(self):
        self.assertEqual(
            finished_risk("名场面合集 #童锦程", 1080, 1920, 15)["level"],
            "high")

    def test_horizontal_long_low_risk(self):
        self.assertEqual(
            finished_risk("饭局随拍", 1920, 1080, 158)["level"], "low")


class TestTruncationAndRank(unittest.TestCase):
    def test_truncation_detected(self):
        self.assertFalse(duration_matches(12.5, 60000))
        self.assertTrue(duration_matches(59.8, 60000))
        self.assertIsNone(duration_matches(59.8, None))

    def test_playcount_rank_missing_last_not_zero(self):
        rows = rank_by_playcount([
            {"aweme_id": "1", "play_count": 100},
            {"aweme_id": "2", "play_count": None},
            {"aweme_id": "3", "play_count": 999}])
        self.assertEqual([r["aweme_id"] for r in rows], ["3", "1", "2"])
        self.assertIsNone(rows[-1]["rank"])


if __name__ == "__main__":
    unittest.main()
