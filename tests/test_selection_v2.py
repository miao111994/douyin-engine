import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from candqueue.selection_v2 import rank_candidates

def entry(title, views, likes, vel=None, verdict="pass", burned=False):
    e = {"creator": "c", "work_title": title, "source_url": "https://x",
         "route_tags": ["幽默", "反差"], "duration_s": 25,
         "aspect_ratio": "9:16",
         "stats_snapshot": {"views": views, "likes": likes, "saves": likes//5,
                            "shares": likes//10, "comments": likes//20},
         "source_quality": {"verdict": verdict, "burned_subtitles": burned}}
    if vel:
        e["velocity_per_hour"] = vel
    return e

class SelectionV2(unittest.TestCase):
    def test_velocity_beats_cumulative(self):
        big_stale = entry("big", 100_000_000, 3_000_000,
                          {"views": 100, "likes": 3, "saves": 1, "shares": 0, "comments": 0})
        small_hot = entry("hot", 2_000_000, 120_000,
                          {"views": 200_000, "likes": 12_000, "saves": 3_000,
                           "shares": 2_000, "comments": 900})
        ranked = rank_candidates([big_stale, small_hot])
        self.assertEqual(ranked[0]["work_title"], "hot")

    def test_no_velocity_capped_observe(self):
        ranked = rank_candidates([entry("a", 50_000_000, 2_000_000)])
        self.assertEqual(ranked[0]["lane"], "observe")
        self.assertLessEqual(ranked[0]["score"], 59.0)
        self.assertIn("无双快照增速证据", ranked[0]["evidence_gaps"])

    def test_burned_and_reject_excluded(self):
        ranked = rank_candidates([
            entry("burned", 9_000_000, 500_000,
                  {"views": 9e5, "likes": 5e4}, burned=True),
            entry("reject", 9_000_000, 500_000,
                  {"views": 9e5, "likes": 5e4}, verdict="reject")])
        self.assertTrue(all(r["lane"] == "excluded" for r in ranked))

    def test_conditional_without_waiver_observe(self):
        ranked = rank_candidates([entry(
            "cond", 5_000_000, 300_000,
            {"views": 5e5, "likes": 3e4, "saves": 5e3, "shares": 4e3,
             "comments": 1e3}, verdict="conditional")])
        self.assertEqual(ranked[0]["lane"], "observe")

if __name__ == "__main__":
    unittest.main()
