import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "candqueue"))
import publish_log as pl  # noqa: E402
import feedback  # noqa: E402

REG = {
    "work_id": "7000000000000000001", "published_at": "2026-12-21T19:30:00+08:00",
    "route_tags": ["幽默", "反差"], "template": "humor",
    "score_parts": {"tier": 1.0, "route_match": 0.6},
    "velocity_parts": {"views": 0.5, "likes": 0.3, "comments": 0.2},
    "followers_before": 3,
}


class PublishLogTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.reg = f"{self.dir}/registry.jsonl"
        self.snap = f"{self.dir}/snapshots.jsonl"

    def test_register_schedule_and_dedupe(self):
        row = pl.register_publish(self.reg, dict(REG))
        self.assertEqual([c["checkpoint_h"] for c in row["schedule"]],
                         [1, 3, 6, 24])
        self.assertEqual(row["schedule"][0]["scheduled_at"],
                         "2026-12-21T20:30:00+08:00")
        self.assertEqual(row["schedule"][3]["scheduled_at"],
                         "2026-12-22T19:30:00+08:00")
        with self.assertRaises(ValueError):
            pl.register_publish(self.reg, dict(REG))
        bad = dict(REG, work_id="7000000000000000002"); del bad["followers_before"]
        with self.assertRaises(ValueError):
            pl.register_publish(self.reg, bad)

    def test_snapshot_dedupe_anomaly_retry_and_gained(self):
        pl.register_publish(self.reg, dict(REG))
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": "7000000000000000001", "checkpoint_h": 1,
                            "anomaly": "network_error", "views": None})
        row = pl.record_snapshot(self.reg, self.snap,
                                 {"work_id": "7000000000000000001", "checkpoint_h": 1,
                                  "views": 100, "likes": 5,
                                  "followers_total": 10})
        self.assertEqual(row["followers_gained"], 7)
        with self.assertRaises(ValueError):  # 成功快照不许覆盖
            pl.record_snapshot(self.reg, self.snap,
                               {"work_id": "7000000000000000001", "checkpoint_h": 1,
                                "views": 200})
        with self.assertRaises(ValueError):  # 未登记作品
            pl.record_snapshot(self.reg, self.snap,
                               {"work_id": "nope", "checkpoint_h": 1})

    def test_due_checkpoints(self):
        pl.register_publish(self.reg, dict(REG))
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": "7000000000000000001", "checkpoint_h": 1, "views": 1})
        due = pl.due_checkpoints(self.reg, self.snap,
                                 now="2026-12-22T02:00:00+08:00")
        self.assertEqual([d["checkpoint_h"] for d in due], [3, 6])
        self.assertGreater(due[0]["late_s"], 0)

    def test_calibration_rows_null_not_zero(self):
        pl.register_publish(self.reg, dict(REG))
        pl.register_publish(self.reg, dict(REG, work_id="7000000000000000002"))
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": "7000000000000000001", "checkpoint_h": 24,
                            "views": 12000, "followers_total": 21})
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": "7000000000000000002", "checkpoint_h": 24,
                            "views": None, "followers_total": 9})
        rows, skipped = pl.build_calibration_rows(self.reg, self.snap)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["followers_gained"], 18)
        self.assertEqual(rows[0]["score_parts"],
                         {"views": 0.5, "likes": 0.3, "comments": 0.2})
        self.assertEqual(len(skipped), 1)
        self.assertIn("null 不填 0", skipped[0]["reason"])
        # 与 feedback.calibrate 契约兼容：样本<5 不校准但不报错
        self.assertAlmostEqual(rows[0]["efficiency"], 1.5)
        out = feedback.calibrate(rows)
        self.assertFalse(out["report"]["calibrated"])

    def test_calibration_without_velocity_parts(self):
        reg = dict(REG); del reg["velocity_parts"]
        pl.register_publish(self.reg, reg)
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": "7000000000000000001", "checkpoint_h": 24,
                            "views": 5000, "followers_gained": 4})
        rows, _ = pl.build_calibration_rows(self.reg, self.snap)
        self.assertEqual(rows[0]["score_parts"], {})
        self.assertIn("仅路线加成", rows[0]["score_parts_note"])


if __name__ == "__main__":
    unittest.main()


class PublishLogHardeningTest(unittest.TestCase):
    """2026-12-21 审计清单回归：键名/口径/冲突不静默。"""
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.reg = f"{self.dir}/r.jsonl"; self.snap = f"{self.dir}/s.jsonl"

    def test_register_validation(self):
        for bad in (dict(REG, work_id=123), dict(REG, route_tags=["搞笑"]),
                    dict(REG, followers_before=-1),
                    dict(REG, velocity_parts={"tier": 1.0})):
            with self.assertRaises(ValueError):
                pl.register_publish(self.reg, bad)

    def test_supplement_missing_views_then_calibration(self):
        # 20:45 干跑坑：24h views 缺失后补记被拒、due 不再提示
        pl.register_publish(self.reg, dict(REG))
        pl.record_snapshot(self.reg, self.snap,
                           {"work_id": REG["work_id"], "checkpoint_h": 24,
                            "views": None, "likes": 40,
                            "followers_total": 21})
        due = pl.due_checkpoints(self.reg, self.snap,
                                 now="2026-12-23T00:00:00+08:00")
        item24 = [d for d in due if d["checkpoint_h"] == 24]
        self.assertEqual(len(item24), 1)
        self.assertTrue(item24[0]["supplement_needed"])
        rows, skipped = pl.build_calibration_rows(self.reg, self.snap)
        self.assertEqual((len(rows), len(skipped)), (0, 1))
        merged = pl.record_snapshot(self.reg, self.snap,
                                    {"work_id": REG["work_id"],
                                     "checkpoint_h": 24, "views": 9000})
        self.assertTrue(merged["supplement"])
        self.assertEqual(merged["supplement_fields"], ["views"])
        self.assertEqual(merged["likes"], 40)  # 原采字段保留
        self.assertEqual(merged["followers_gained"], 18)
        rows, skipped = pl.build_calibration_rows(self.reg, self.snap)
        self.assertEqual((len(rows), len(skipped)), (1, 0))
        self.assertEqual(rows[0]["views"], 9000)
        due = pl.due_checkpoints(self.reg, self.snap,
                                 now="2026-12-23T00:00:00+08:00")
        self.assertNotIn(24, [d["checkpoint_h"] for d in due])
        with self.assertRaises(ValueError):  # 补齐后仍不许覆盖/改数
            pl.record_snapshot(self.reg, self.snap,
                               {"work_id": REG["work_id"],
                                "checkpoint_h": 24, "views": 1})

    def test_views_zero_and_followers_conflict_and_late(self):
        pl.register_publish(self.reg, dict(REG))
        row = pl.record_snapshot(
            self.reg, self.snap,
            {"work_id": REG["work_id"], "checkpoint_h": 24, "views": 0,
             "followers_total": 21,
             "captured_at": "2026-12-23T01:30:00+08:00"})
        self.assertIsNone(row["views"]); self.assertTrue(row["late"])
        with self.assertRaises(ValueError):
            pl.record_snapshot(
                self.reg, self.snap,
                {"work_id": REG["work_id"], "checkpoint_h": 6,
                 "followers_total": 21, "followers_gained": 99})
