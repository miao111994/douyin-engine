import tempfile
import unittest
from pathlib import Path

from benchmark.library import TeardownLibrary, validate_entry

GOOD = {
    "creator": "示例博主", "tier": "waist", "followers": 250000,
    "followers_source": "https://example.com/profile",
    "route_tags": ["浪漫", "反差"], "work_title": "示例作品",
    "source_url": "https://www.douyin.com/video/123",
    "hook_type": "前甜后无奈",
}


class TestBenchmark(unittest.TestCase):
    def test_valid_entry(self):
        self.assertEqual(validate_entry(GOOD), [])

    def test_unknown_followers_allowed(self):
        e = dict(GOOD, followers=None, followers_source=None)
        self.assertEqual(validate_entry(e), [])

    def test_followers_without_source_rejected(self):
        e = dict(GOOD, followers_source=None)
        self.assertTrue(any("followers_source" in x for x in validate_entry(e)))

    def test_bad_tier_and_tags_rejected(self):
        e = dict(GOOD, tier="mega", route_tags=["美食"])
        errors = validate_entry(e)
        self.assertEqual(len(errors), 2)

    def test_add_query_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = TeardownLibrary(Path(tmp) / "t.jsonl")
            lib.add(GOOD)
            with self.assertRaises(ValueError):
                lib.add(GOOD)
            self.assertEqual(len(lib.query(tier="waist")), 1)
            self.assertEqual(len(lib.query(route_tag="浪漫")), 1)
            self.assertEqual(len(lib.query(tier="head")), 0)
            creators = lib.creators()
            self.assertEqual(creators[0]["works"], 1)


if __name__ == "__main__":
    unittest.main()
