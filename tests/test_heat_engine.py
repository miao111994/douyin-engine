import unittest
from heat_engine import rank

def snap(wid, ts, views, likes=0, comments=0, shares=0, saves=0, title="", topic=""):
    return {"work_id": wid, "topic": topic, "title": title, "author": "a", "ts": ts,
            "views": views, "likes": likes, "comments": comments,
            "shares": shares, "saves": saves}

class TestHeatEngine(unittest.TestCase):
    def test_fast_rising_beats_big_but_flat(self):
        # 大体量但最近一小时几乎不动 vs 小体量正在爆
        data = [
            snap("big", 0, 1_000_000, likes=50000),
            snap("big", 3600, 1_001_000, likes=50050),
            snap("hot", 0, 2000, likes=100, comments=10, shares=5),
            snap("hot", 3600, 20000, likes=1500, comments=300, shares=400),
        ]
        q, _ = rank(data)
        self.assertEqual(q[0]["work_id"], "hot")

    def test_acceleration_boosts(self):
        base = [snap("steady", 0, 0), snap("steady", 3600, 10000), snap("steady", 7200, 20000)]
        accel = [snap("accel", 0, 0), snap("accel", 3600, 2000), snap("accel", 7200, 20000)]
        q, _ = rank(base + accel)
        self.assertEqual(q[0]["work_id"], "accel")
        self.assertGreater(q[0]["acceleration"]["views"], 1)

    def test_missing_metric_not_zero(self):
        data = [snap("x", 0, None, likes=10), snap("x", 3600, None, likes=110)]
        q, _ = rank(data)
        self.assertIsNone(q[0]["velocity_per_hour"]["views"])
        self.assertEqual(q[0]["velocity_per_hour"]["likes"], 100.0)

    def test_single_snapshot_skipped_with_reason(self):
        q, skipped = rank([snap("only", 0, 100)])
        self.assertEqual(q, [])
        self.assertEqual(len(skipped), 1)

    def test_route_tag_boost(self):
        plain = [snap("p", 0, 0, title="普通视频"), snap("p", 3600, 10000, title="普通视频")]
        route = [snap("r", 0, 0, title="相爱却错过的故事"), snap("r", 3600, 10000, title="相爱却错过的故事")]
        q, _ = rank(plain + route)
        self.assertEqual(q[0]["work_id"], "r")
        self.assertIn("浪漫", q[0]["route_tags"])

if __name__ == "__main__":
    unittest.main()
