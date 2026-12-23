import unittest
from datetime import datetime, timezone

from candqueue.candidates import (build_candidates, canonical_id, pick_daily,
                              source_kind, suggest_template)

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)


def entry(creator="甲", tier="waist", tags=("浪漫",), url=None, **kw):
    e = {"creator": creator, "tier": tier, "route_tags": list(tags),
         "work_title": kw.pop("work_title", "相爱故事"),
         "source_url": url or "https://www.douyin.com/video/1234567890",
         "followers": kw.pop("followers", None),
         "hook_type": kw.pop("hook_type", "遗憾钩子"),
         "duration_structure": None, "title_formula": None,
         "cover_layout": None, "music_beat_points": None,
         "comment_triggers": None, "teardown_notes": ""}
    e.update(kw)
    return e


def snaps(wid, views):
    base = {"work_id": wid, "topic": "", "title": "", "author": ""}
    return [dict(base, ts=0, views=views[0], likes=10, comments=1,
                 shares=1, saves=1),
            dict(base, ts=1800, views=views[1], likes=100, comments=20,
                 shares=30, saves=10),
            dict(base, ts=3600, views=views[2], likes=400, comments=90,
                 shares=150, saves=50)]


class TestCandidates(unittest.TestCase):
    def test_reference_only_not_fetchable(self):
        e = entry(url="https://www.36kr.com/p/123")
        self.assertEqual(source_kind(e["source_url"]), "reference_only")
        out = build_candidates([e], now=NOW)
        self.assertEqual(out["queue"][0]["next_action"],
                         "find_material_from_reference")
        self.assertEqual(out["queue"][0]["velocity_status"], "unverified")
        self.assertFalse(out["queue"][0]["actionable"])
        self.assertEqual(pick_daily(out["queue"])["status"],
                         "no_actionable_candidate")

    def test_video_url_fetch_and_registry_ready(self):
        e = entry(url="https://www.huya.com/video/play/1133042328.html")
        out = build_candidates([e], now=NOW)
        self.assertEqual(out["queue"][0]["next_action"], "fetch_source")
        out = build_candidates(
            [e], registry=[{"canonical_id": "huya:1133042328",
                            "success": True}], now=NOW)
        self.assertEqual(out["queue"][0]["next_action"],
                         "edit_from_fetched_source")

    def test_used_source_and_cooldown_excluded(self):
        e = entry()
        out = build_candidates(
            [e], history=[{"source_url": e["source_url"],
                           "published_at": "2026-12-01"}], now=NOW)
        self.assertEqual(len(out["excluded"]), 1)
        self.assertIn("一个源只剪一次", out["excluded"][0]["exclude_reason"])
        out = build_candidates(
            [entry(url="https://www.douyin.com/video/999")],
            history=[{"creator": "甲", "published_at": "2026-12-20"}],
            now=NOW)
        self.assertIn("冷却", out["excluded"][0]["exclude_reason"])

    def test_velocity_verified_and_min_base_observation(self):
        e = entry()
        cid = canonical_id(e["source_url"])
        out = build_candidates([e], snapshots=snaps(cid, (5000, 9000, 20000)),
                               now=NOW)
        cand = out["queue"][0]
        self.assertEqual(cand["velocity_status"], "verified")
        self.assertGreater(cand["score_parts"]["velocity"], 0)
        self.assertLessEqual(cand["score_parts"]["velocity"], 1.5)  # 封顶
        out = build_candidates([e], snapshots=snaps(cid, (100, 300, 800)),
                               now=NOW)
        self.assertEqual(len(out["observation"]), 1)
        self.assertEqual(len(out["queue"]), 0)

    def test_template_mapping(self):
        self.assertEqual(suggest_template(entry(tags=("浪漫", "反差"))),
                         "romantic")
        self.assertEqual(suggest_template(
            entry(tags=("幽默", "反差"), work_title="笑死名场面")), "humor")
        self.assertEqual(suggest_template(entry(
            tags=("娱乐", "幽默", "浪漫"), work_title="搞笑日常",
            hook_type="日常整活")), "humor")

    def test_pick_daily_diversifies(self):
        rows = [entry(creator="甲", tags=("浪漫",),
                      url="https://www.douyin.com/video/111"),
                entry(creator="甲", tags=("浪漫",),
                      url="https://www.douyin.com/video/222"),
                entry(creator="乙", tier="head", tags=("幽默", "反差"),
                      work_title="反转", url="https://www.douyin.com/video/333")]
        daily = pick_daily(build_candidates(rows, now=NOW)["queue"])
        self.assertNotEqual(daily["primary"]["creator"],
                            daily["backup"]["creator"])
        self.assertNotEqual(daily["primary"]["template"],
                            daily["backup"]["template"])


if __name__ == "__main__":
    unittest.main()


class TestDiversityWarning(unittest.TestCase):
    def test_same_ip_backup_warns(self):
        rows=[entry(creator="童锦程798",url="https://www.huya.com/material/play/1"),
              entry(creator="童锦程798",url="https://www.huya.com/material/play/2")]
        # registry-less: both fetch_source actionable? huya no blocker
        daily=pick_daily(build_candidates(rows,now=NOW)["queue"])
        self.assertIsNotNone(daily["diversity_warning"])
