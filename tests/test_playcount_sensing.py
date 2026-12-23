"""播放量嗅探接入测试（离线，不发真实请求）：amemv aid=392139 快照、
播放增速/转化比、候选播放量级排名、护栏预算/串行/退避。"""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from candqueue.candidates import build_candidates, canonical_id
from candqueue.heat_engine import rank
from sourcing.douyin_guest import (DouyinGuestClient,
                                  parse_amemv_detail_payload)
from sourcing.guard import DouyinGuard, GuardDenied
from test_douyin_guest import ITEM, FakeClock, make_guard

NOW = datetime(2026, 12, 21, 17, 0, tzinfo=timezone.utc)


def amemv_body(play=22865438, likes=230113):
    item = dict(ITEM, aweme_id="7721259820380402358",
                statistics={"play_count": play, "digg_count": likes,
                            "comment_count": 4432, "share_count": 13913,
                            "collect_count": 7454})
    return json.dumps({"status_code": 0, "aweme_detail": item})


class TestAmemvSnapshot(unittest.TestCase):
    def test_parse_real_play_and_zero_is_null(self):
        d = parse_amemv_detail_payload(json.loads(amemv_body()))
        self.assertEqual(d["statistics"]["play_count"], 22865438)
        self.assertEqual(d["via"], "amemv_detail")
        d0 = parse_amemv_detail_payload(json.loads(amemv_body(play=0)))
        self.assertIsNone(d0["statistics"]["play_count"])  # 图集/恒0不当0
        self.assertIsNone(parse_amemv_detail_payload({"status_code": 0}))
        self.assertIsNone(parse_amemv_detail_payload(None))

    def test_snapshot_views_cached_and_guard_accounting(self):
        clock, calls = FakeClock(), []
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, clock)
            client = DouyinGuestClient(
                guard, opener=lambda u: calls.append(u) or (200, amemv_body()))
            snap = client.snapshot("7721259820380402358")
            again = client.snapshot("7721259820380402358")
            self.assertEqual(snap["views"], 22865438)
            self.assertEqual(snap["saves"], 7454)
            self.assertEqual(snap["canonical_id"],
                             "douyin:7721259820380402358")
            self.assertTrue(again["cached"])
            self.assertEqual(len(calls), 1)  # 15分钟缓存零请求
            self.assertIn("aid=392139", calls[0])
            self.assertEqual(guard.status()["count_today"], 1)
            log = json.loads((Path(tmp) / "guard.json").read_text())
            self.assertEqual(log["log"][-1]["path"], "amemv_detail")

    def test_budget_serial_and_anomaly_backoff_no_share_fallback(self):
        clock, calls = FakeClock(), []
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, clock, daily_budget=1)
            client = DouyinGuestClient(
                guard, opener=lambda u: calls.append(u) or (200, amemv_body()))
            client.snapshot("111")
            with self.assertRaises(GuardDenied):  # 预算耗尽不发请求
                client.amemv_detail("222")
            self.assertEqual(len(calls), 1)
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, clock)
            client = DouyinGuestClient(
                guard, opener=lambda u: (429, b"too many"))
            with self.assertRaises(GuardDenied):
                client.snapshot("333")
            self.assertIn("amemv_detail", guard.status()["backoff_until"])
            self.assertNotIn("share", guard.status()["backoff_until"])


    def test_network_error_backoff_not_traceback(self):
        import urllib.error
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, clock)
            def boom(url):
                raise urllib.error.URLError("handshake timeout")
            client = DouyinGuestClient(guard, opener=boom)
            with self.assertRaises(GuardDenied):
                client.snapshot("444")
            self.assertIn("amemv_detail", guard.status()["backoff_until"])


def snap(wid, ts, views, likes=0, comments=0, shares=0, saves=0):
    return {"work_id": wid, "topic": "", "title": "", "author": "a",
            "ts": ts, "views": views, "likes": likes, "comments": comments,
            "shares": shares, "saves": saves}


class TestViewsVelocity(unittest.TestCase):
    def test_views_velocity_and_engagement_ratios(self):
        data = [snap("v", 0, 100000, likes=1000, shares=100, saves=50),
                snap("v", 3600, 300000, likes=3000, shares=500, saves=250)]
        q, _ = rank(data)
        self.assertEqual(q[0]["velocity_per_hour"]["views"], 200000.0)
        self.assertGreater(q[0]["score_parts"]["views"], 0)
        ratios = q[0]["engagement_ratio_of_new_views"]
        self.assertEqual(ratios["likes"], 0.01)    # 赞播比(新增)
        self.assertEqual(ratios["saves"], 0.001)   # 藏播比(新增)
        self.assertEqual(q[0]["share_ratio_of_new_views"], 0.002)
        self.assertEqual(q[0]["cumulative_views"], 300000)

    def test_views_missing_ratios_null_not_zero(self):
        data = [snap("v", 0, None, likes=10), snap("v", 3600, None, likes=110)]
        q, _ = rank(data)
        self.assertIsNone(q[0]["velocity_per_hour"]["views"])
        self.assertTrue(all(v is None for v in
                            q[0]["engagement_ratio_of_new_views"].values()))


def entry(creator, url):
    return {"creator": creator, "tier": "waist", "route_tags": ["浪漫"],
            "work_title": "相爱故事", "source_url": url, "followers": None,
            "hook_type": "钩子", "duration_structure": None,
            "title_formula": None, "cover_layout": None,
            "music_beat_points": None, "comment_triggers": None,
            "teardown_notes": ""}


class TestCandidatePlayRanking(unittest.TestCase):
    def test_raw_id_snapshot_matches_and_play_scale_ranks(self):
        big = entry("甲", "https://www.douyin.com/video/7721259820380402358")
        small = entry("乙", "https://www.douyin.com/video/7409401330432757031")
        # 快照 work_id 为 raw id（snapshot() 落盘格式），候选 cid 带前缀
        snaps = [snap("7721259820380402358", 0, 20000000, likes=200000,
                      saves=7000),
                 snap("7721259820380402358", 3600, 22865438, likes=230113,
                      saves=7454),
                 snap("7409401330432757031", 0, 700000, likes=4000, saves=500),
                 snap("7409401330432757031", 3600, 766657, likes=4628,
                      saves=510)]
        out = build_candidates([small, big], snapshots=snaps, now=NOW)
        top = out["queue"][0]
        self.assertEqual(top["creator"], "甲")
        self.assertEqual(top["play_count"], 22865438)
        self.assertEqual(top["velocity_status"], "verified")
        self.assertGreater(top["score_parts"]["play_scale"], 0.8)
        self.assertLessEqual(top["score_parts"]["play_scale"], 0.9)  # 封顶
        self.assertIsNotNone(
            top["velocity"]["engagement_ratio_of_new_views"]["likes"])

    def test_single_snapshot_min_base_observation(self):
        e = entry("甲", "https://www.douyin.com/video/123")
        out = build_candidates([e], snapshots=[snap("123", 0, 500)], now=NOW)
        self.assertEqual(len(out["observation"]), 1)  # 基数门槛不需增速
        out = build_candidates([e], snapshots=[snap("123", 0, None)], now=NOW)
        self.assertEqual(len(out["queue"]), 1)  # 播放未知不误杀
        self.assertIsNone(out["queue"][0]["play_count"])


if __name__ == "__main__":
    unittest.main()
