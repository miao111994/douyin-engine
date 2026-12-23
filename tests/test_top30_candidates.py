import unittest
from candqueue.candidates import score_entry, build_candidates

ENTRY = {"creator": "易拉爆", "tier": "waist", "route_tags": ["娱乐", "幽默"],
         "work_title": "第二关你能憋住", "source_url": "https://www.douyin.com/video/7625948087110365819",
         "followers": 500000,
         "stats_snapshot": {"views": 65431493, "likes": 2945207, "saves": 210000,
                            "like_view_ratio": 0.045}}

class TestTop30StatsFallback(unittest.TestCase):
    def test_library_stats_score_without_snapshot(self):
        score, parts = score_entry(ENTRY)
        self.assertGreater(parts["play_scale"], 0)
        self.assertGreater(parts["engage_scale"], 0)
        self.assertEqual(parts["conversion"], 0.3)  # 赞播4.5%≥4%
    def test_snapshot_overrides_library(self):
        _, parts = score_entry(ENTRY, latest_stats={"views": 10000, "likes": 100, "saves": 0})
        self.assertEqual(parts["conversion"], 0.0)
    def test_queue_carries_play_count(self):
        q = build_candidates([ENTRY])["queue"]
        self.assertEqual(q[0]["play_count"], 65431493)

if __name__ == "__main__":
    unittest.main()
