import unittest
from pathlib import Path
SAMPLE = str(Path(__file__).parent / "sample_published.jsonl")
from feedback import calibrate, load_published, BASE_WEIGHTS

class TestFeedback(unittest.TestCase):
    def test_sample_calibrates_toward_shares_and_romance(self):
        rows, skipped = load_published(SAMPLE)
        self.assertEqual(skipped, [])
        out = calibrate(rows)
        self.assertTrue(out["report"]["calibrated"])
        # 浪漫/转发重的作品涨粉效率最高 -> shares 权重和浪漫加成应上调
        self.assertGreater(out["weights"]["shares"], BASE_WEIGHTS["shares"])
        self.assertGreater(out["route_boost"]["浪漫"], 1.0)
        # 点赞重的娱乐/幽默效率最低 -> likes 权重应下调
        self.assertLess(out["weights"]["likes"], BASE_WEIGHTS["likes"])

    def test_too_few_samples_no_calibration(self):
        rows, _ = load_published(SAMPLE)
        out = calibrate(rows[:3])
        self.assertFalse(out["report"]["calibrated"])
        self.assertEqual(out["weights"], BASE_WEIGHTS)

    def test_single_viral_capped(self):
        rows, _ = load_published(SAMPLE)
        rows[0]["efficiency"] *= 100
        out = calibrate(rows)
        for m, w in out["weights"].items():
            self.assertLessEqual(w, BASE_WEIGHTS[m] * 1.4 + 1e-9)
            self.assertGreaterEqual(w, BASE_WEIGHTS[m] * 0.7 - 1e-9)

if __name__ == "__main__":
    unittest.main()
