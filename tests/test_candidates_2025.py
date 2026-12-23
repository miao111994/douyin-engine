#!/usr/bin/env python3
"""2026-12-21 20:25 轮候选队列 bug 回归：评分误计/冷却漏检/
已打通误判 blocker/本地缓存不认账。"""
import unittest
from datetime import datetime, timezone

from candqueue.candidates import (build_candidates, ip_family,
                                  normalize_creator, pick_daily, score_entry)

NOW = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)  # 明日(北京上午)


def entry(creator, url, title="标题", tags=("幽默", "反差")):
    return {"creator": creator, "tier": "head", "route_tags": list(tags),
            "work_title": title, "source_url": url, "followers": 1000000,
            "hook_type": "命题", "duration_structure": "短段",
            "title_formula": "命题", "cover_layout": None,
            "music_beat_points": None, "comment_triggers": None}


class TestCandidates2025(unittest.TestCase):
    def test_route_boost_applied_not_summed(self):
        e = entry("甲", "https://www.douyin.com/video/111")
        score, parts = score_entry(e)
        self.assertEqual(parts["route_boost_applied"], 1.0)
        self.assertAlmostEqual(
            score, sum(v for k, v in parts.items()
                       if k != "route_boost_applied"), places=3)
        boosted, _ = score_entry(e, route_boost={"幽默": 2.0, "反差": 2.0})
        # boost 只经 route_match(0.3*2) 放大一倍，不再额外 +boost 本身
        self.assertAlmostEqual(boosted - score, 0.6, places=3)

    def test_creator_variants_cooldown_and_dedup(self):
        rows = [
            entry("童︍锦︍程︍︉︍︍",
                  "https://www.douyin.com/video/7324588800850627849",
                  tags=("浪漫",)),
            entry("︍︉︍︍童锦程", "https://www.douyin.com/video/7168482872033070368",
                  tags=("浪漫",)),
            entry("JF江峰", "https://www.douyin.com/video/7451669135638940955"),
        ]
        history = [{"creator": "童锦程798",
                    "source_url": "https://www.huya.com/material/play/1136916740",
                    "used_at": "2026-12-21", "outcome": "rejected"},
                   {"creator": "童锦程",
                    "source_url": "https://www.douyin.com/video/7324588800850627849",
                    "used_at": "2026-12-21",
                    "outcome": "confirmation_pending_v3"}]
        out = build_candidates(rows, history=history, now=NOW)
        self.assertEqual([c["creator"] for c in out["queue"]], ["JF江峰"])
        reasons = {c["canonical_id"]: c["exclude_reason"]
                   for c in out["excluded"]}
        self.assertIn("源只剪一次",
                      reasons["douyin:7324588800850627849"])
        self.assertIn("冷却", reasons["douyin:7168482872033070368"])
        self.assertEqual(normalize_creator("童︍锦程798"), "童锦程")
        self.assertEqual(ip_family(rows[1]), "798")

    def test_unblocked_note_is_not_blocker(self):
        rows = [entry("甲", "https://www.douyin.com/video/111"),
                entry("乙", "https://www.bilibili.com/video/BV1xx")]
        out = build_candidates(rows, now=NOW, known_blockers={
            "douyin": "已打通(2026-12-21):主路径签名模块",
            "bilibili": "WAF拦代理出口IP，HTTP 412"})
        by_creator = {c["creator"]: c for c in out["queue"]}
        self.assertIsNone(by_creator["甲"]["fetch_blocker"])
        self.assertIn("已打通", by_creator["甲"]["fetch_note"])
        self.assertTrue(by_creator["甲"]["actionable"])
        self.assertFalse(by_creator["乙"]["actionable"])

    def test_local_cache_counts_as_fetched(self):
        rows = [entry("甲", "https://www.douyin.com/video/111")]
        out = build_candidates(rows, now=NOW,
                               local_source_ids={"douyin:111"})
        cand = out["queue"][0]
        self.assertEqual(cand["next_action"], "edit_from_fetched_source")
        self.assertTrue(cand["local_source_cached"])
        self.assertTrue(cand["actionable"])
        daily = pick_daily(out["queue"])
        self.assertEqual(daily["primary"]["creator"], "甲")


if __name__ == "__main__":
    unittest.main()
