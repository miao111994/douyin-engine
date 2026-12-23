"""抖音访客取源/发现层/护栏离线测试（不发真实请求，保护出口 IP）。"""
import json
import tempfile
import unittest
from pathlib import Path

from sourcing.douyin_guest import (DouyinGuestClient, parse_challenge_payload,
                                  parse_feed_payload, parse_hot_payload,
                                  parse_share_html, route_tags_for)
from sourcing.guard import DouyinGuard, GuardDenied, classify_anomaly
from sourcing.router import default_adapters

ITEM = {
    "aweme_id": "7409401330432757031",
    "desc": "志龙和闪闪的故事#志龙798 @志龙798",
    "create_time": 1725135768,
    "author": {"nickname": "点点", "unique_id": "AlmightY_Yi",
               "sec_uid": "MS4wLjABAAAAx", "aweme_count": 29},
    "music": {"mid": "7409401527426616091", "title": "鸽子-宋冬野",
              "author": "点点", "duration": 251},
    "statistics": {"digg_count": 4627, "comment_count": 259,
                   "share_count": 482, "collect_count": 510,
                   "play_count": 0},
    "text_extra": [
        {"type": 1, "hashtag_name": "志龙798",
         "hashtag_id": 1766076947672075},
        {"type": 0, "user_id": "MS4wLjABAAAAy", "hashtag_id": 0}],
    "cha_list": None,
    "video": {"play_addr": {"uri": "v0300fg10000cr9nl0vog65graf9i0k0"},
              "width": 2160, "height": 3840, "duration": 251100},
}


def share_html(item=ITEM):
    data = {"loaderData": {"video_(id)/page": {
        "videoInfoRes": {"item_list": [item], "status_code": 0}}}}
    return ("<html><script>window._ROUTER_DATA = "
            + json.dumps(data, ensure_ascii=False) + "</script></html>")


class FakeClock:
    def __init__(self):
        self.now = 1797830000.0
        self.slept = []

    def time(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def make_guard(tmp, clock, **kw):
    kw.setdefault("min_interval_s", 3)
    kw.setdefault("max_interval_s", 3)
    return DouyinGuard(Path(tmp) / "guard.json", clock=clock.time,
                       sleeper=clock.sleep, **kw)


class TestParsers(unittest.TestCase):
    def test_parse_share_html_full(self):
        d = parse_share_html(share_html())
        self.assertEqual(d["aweme_id"], "7409401330432757031")
        self.assertEqual(d["video"]["uri"], "v0300fg10000cr9nl0vog65graf9i0k0")
        self.assertEqual(d["statistics"]["digg_count"], 4627)
        self.assertIsNone(d["statistics"]["play_count"])  # 恒0不当播放量
        self.assertEqual(d["hashtags"],
                         [{"hashtag_id": "1766076947672075", "name": "志龙798"}])
        self.assertEqual(d["music"]["title"], "鸽子-宋冬野")
        self.assertIn("娱乐", d["route_tags"])

    def test_parse_share_html_garbage(self):
        self.assertIsNone(parse_share_html("<html>no data</html>"))
        self.assertIsNone(parse_share_html(""))

    def test_parse_discovery_payloads(self):
        ch = parse_challenge_payload({"aweme_list": [ITEM], "status_code": 0})
        self.assertEqual(ch[0]["via"], "challenge")
        feed = parse_feed_payload({"aweme_list": [ITEM]})
        self.assertEqual(feed[0]["via"], "feed")
        hot = parse_hot_payload({"word_list": [
            {"word": "浪漫雪景", "hot_value": 123, "label": 1}]})
        self.assertEqual(hot[0]["route_tags"], ["浪漫"])

    def test_route_tags(self):
        self.assertIn("幽默", route_tags_for("吃辣嘴硬名场面"))
        self.assertEqual(route_tags_for("天气预报"), [])


class TestGuard(unittest.TestCase):
    def test_budget_and_spacing_and_backoff(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            g = make_guard(tmp, clock, daily_budget=2)
            g.acquire("share", "detail", aweme_id="1")
            g.acquire("share", "detail", aweme_id="2")
            self.assertTrue(clock.slept)  # 第二次请求被随机间隔拖住
            with self.assertRaises(GuardDenied):
                g.acquire("share", "detail", aweme_id="3")
            self.assertEqual(g.status()["count_today"], 2)

    def test_budget_user_override_unlimited_serial_backoff_kept(self):
        # 用户2026-12-21:基本目标前不考虑自设预算;串行间隔/异常退避保留
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            g = make_guard(tmp, clock, daily_budget=None)
            for i in range(5):
                g.acquire("challenge", "discover", aweme_id=str(i))
            self.assertEqual(g.status()["count_today"], 5)
            self.assertIsNone(g.status()["daily_budget"])
            self.assertIsNone(g.status()["remaining_today"])
            self.assertTrue(g.status()["budget_user_override"])
            self.assertTrue(clock.slept)  # 串行随机间隔仍生效
            g.report_anomaly("challenge", "http_429")
            with self.assertRaises(GuardDenied):  # 异常退避仍生效
                g.acquire("challenge", "discover")

    def test_anomaly_backoff_blocks_path(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            g = make_guard(tmp, clock)
            g.report_anomaly("share", "http_429")
            with self.assertRaises(GuardDenied) as ctx:
                g.acquire("share", "detail")
            self.assertIn("退避", ctx.exception.reason)
            g.acquire("challenge", "discover")  # 其他路径不受影响

    def test_snapshot_interval_returns_cache(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            g = make_guard(tmp, clock)
            g.record_snapshot("42", {"work_id": "42", "likes": 10})
            with self.assertRaises(GuardDenied) as ctx:
                g.acquire("share", "snapshot", aweme_id="42", snapshot=True)
            self.assertEqual(ctx.exception.cached["likes"], 10)
            clock.now += 901
            g.acquire("share", "snapshot", aweme_id="42", snapshot=True)

    def test_classify_anomaly(self):
        self.assertEqual(classify_anomaly(403, 100, False), "http_403")
        self.assertEqual(classify_anomaly(429, 100, False), "http_429")
        self.assertEqual(classify_anomaly(200, 0, False), "empty_body")
        self.assertIsNone(classify_anomaly(200, 71000, True))
        # 正常分享页含 captcha SDK 字样但解析成功，不误退避
        self.assertIsNone(classify_anomaly(200, 71000, True))


class TestClientOffline(unittest.TestCase):
    def test_snapshot_cached_no_second_request(self):
        clock = FakeClock()
        calls = []

        def opener(url):
            calls.append(url)
            item = dict(ITEM, statistics=dict(ITEM["statistics"],
                                              play_count=766657))
            return 200, json.dumps({"status_code": 0,
                                    "aweme_detail": item})

        with tempfile.TemporaryDirectory() as tmp:
            client = DouyinGuestClient(make_guard(tmp, clock), opener=opener)
            first = client.snapshot("7409401330432757031")
            second = client.snapshot("7409401330432757031")
            self.assertEqual(len(calls), 1)  # 15分钟内不重复请求
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertEqual(first["likes"], 4627)
            self.assertEqual(first["views"], 766657)  # aid=392139真实播放
            self.assertIn("api.amemv.com", calls[0])
            self.assertIn("aid=392139", calls[0])
            self.assertEqual(first["via"], "amemv_detail")

    def test_anomaly_response_triggers_backoff(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, clock)
            client = DouyinGuestClient(
                guard, opener=lambda url: (429, b"too many"))
            with self.assertRaises(GuardDenied):
                client.share_detail("123")
            self.assertIn("share", guard.status()["backoff_until"])

    def test_router_standalone_main_share_emergency_only(self):
        # 用户定版:DTK签名主路径,分享页备份能不用尽量不用,不自动回退
        names = [a.name for a in default_adapters({})]
        self.assertEqual(names[0], "douyin_standalone")
        self.assertNotIn("douyin_share", names)
        names2 = [a.name for a in
                  default_adapters({}, allow_share_emergency=True)]
        self.assertEqual(names2[:2], ["douyin_standalone", "douyin_share"])
        self.assertGreater(names.index("dtk"), names.index("huya_material"))


class TestStandaloneGuardAccounting(unittest.TestCase):
    """主路径取源必须过护栏记账（2026-12-21 账本缺陷修复）。"""

    def _adapter(self, guard):
        import sys
        from sourcing.adapters import DouyinStandaloneAdapter
        a = DouyinStandaloneAdapter(guard=guard)
        a.DTK_PYTHON = sys.executable
        return a

    def test_fetch_acquires_guard_and_denial_blocks(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, clock, daily_budget=1)
            a = self._adapter(guard)
            a._run_once = lambda *args: (1, {"error": "boom"}, "")
            r = a.fetch("https://www.douyin.com/video/7710625818661440640", tmp)
            self.assertFalse(r.success)
            self.assertEqual(guard.status()["count_today"], 1)
            # 预算用完：第二次在发请求前被护栏拒绝，_run_once 不再被调用
            calls = []
            a._run_once = lambda *args: calls.append(1) or (0, {"ok": True}, "")
            r2 = a.fetch("https://www.douyin.com/video/7710625818661440641", tmp)
            self.assertTrue(r2.error.startswith("guard:"))
            self.assertEqual(calls, [])

    def test_record_external_backfills_without_request(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            guard = make_guard(tmp, clock)
            self.assertEqual(guard.record_external(
                "douyin_standalone", "fetch_manual_record",
                aweme_id="7713636533311425827", reason="补记"), 1)
            self.assertEqual(guard.status()["count_today"], 1)
            self.assertIsNone(guard.status()["last_request_at"])


class TestTeardownSchemaExpansion(unittest.TestCase):
    def test_new_fields_accepted(self):
        from benchmark.library import validate_entry
        entry = {
            "creator": "x", "tier": "waist", "route_tags": ["浪漫"],
            "work_title": "t", "source_url": "https://www.douyin.com/video/1",
            "bgm_title": "鸽子", "bgm_beat_s": 12.5,
            "title_design": "强调色条+kicker", "subtitle_style": "底衬描边",
            "highlight_effect": "强调章", "hook_first3s": "前甜钩子",
            "aspect_ratio": "9:16",
        }
        self.assertEqual(validate_entry(entry), [])


if __name__ == "__main__":
    unittest.main()
