import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.library import TeardownLibrary
from benchmark.rea_loop import (enqueue_selected, learning_params,
                                process_queue)
from tests.test_rea_adapter import FIXTURE, META


class TestReaBenchmarkLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.queue = root / "queue.jsonl"
        self.lib = TeardownLibrary(root / "teardowns.jsonl")
        self.evidence = root / "evidence"
        self.breakdown = root / "breakdown.json"
        self.breakdown.write_text(json.dumps(FIXTURE), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _enqueue(self):
        return enqueue_selected(META, "/tmp/fake.mp4",
                                queue_path=self.queue,
                                breakdown_path=self.breakdown)

    def test_enqueue_dedup_and_process_ingest(self):
        self.assertTrue(self._enqueue()["enqueued"])
        self.assertFalse(self._enqueue()["enqueued"])  # 不重复入队
        out = process_queue(queue_path=self.queue, library=self.lib,
                            evidence_dir=self.evidence,
                            runner=lambda *a: self.fail("干跑不应真跑"))
        self.assertEqual(out["processed"][0]["status"], "done")
        self.assertEqual(out["pending_left"], 0)
        entries = self.lib.load()
        self.assertEqual(len(entries), 1)
        deep = entries[0]["rea_deep"]
        self.assertEqual(deep["shot_count"], 2)
        self.assertEqual(deep["bgm_tempo_bpm"], 136.0)
        self.assertEqual(entries[0]["pacing_cuts"], [1.667])
        self.assertAlmostEqual(entries[0]["bgm_beat_s"], 60 / 136, places=3)

    def test_judgment_never_in_library_or_params(self):
        self._enqueue()
        process_queue(queue_path=self.queue, library=self.lib,
                      evidence_dir=self.evidence)
        blob = json.dumps(self.lib.load(), ensure_ascii=False)
        self.assertNotIn("ai_video", blob)
        self.assertNotIn("judgment", blob)
        params = learning_params(self.lib, route_tag="幽默")
        self.assertNotIn("ai_video", json.dumps(params))
        # 判定只在证据文件待确认
        ev = json.loads((self.evidence /
                         f"{META['aweme_id']}.json").read_text(
                             encoding="utf-8"))
        self.assertIn("待确认", ev["evidence"]
                      ["judgment_pending_confirmation"]["status"])

    def test_learning_params_aggregate(self):
        self._enqueue()
        process_queue(queue_path=self.queue, library=self.lib,
                      evidence_dir=self.evidence)
        params = learning_params(self.lib)
        self.assertEqual(params["n_deep"], 1)
        self.assertEqual(params["bgm_tempo_bpm_median"], 136.0)
        self.assertEqual(params["per_work"][0]["cuts_s"], [1.667])
        self.assertEqual(learning_params(self.lib, "浪漫")["n_deep"], 0)

    def test_upsert_merges_without_erasing(self):
        self.lib.add({**META, "hook_type": "命题句", "followers": 100,
                      "followers_source": "https://example.com"})
        self._enqueue()
        process_queue(queue_path=self.queue, library=self.lib,
                      evidence_dir=self.evidence)
        entries = self.lib.load()
        self.assertEqual(len(entries), 1)  # 合并不重复
        self.assertEqual(entries[0]["hook_type"], "命题句")  # 旧事实不被抹
        self.assertIsNotNone(entries[0]["rea_deep"])

    def test_process_limit_and_failure_recorded(self):
        meta2 = {**META, "aweme_id": "999", "work_title": "另一条",
                 "source_url": "https://www.douyin.com/video/999"}
        self._enqueue()
        enqueue_selected(meta2, "/tmp/fake2.mp4", queue_path=self.queue)
        def boom(*a):
            raise RuntimeError("decompose boom")
        out = process_queue(queue_path=self.queue, library=self.lib,
                            evidence_dir=self.evidence, limit=1, runner=boom)
        self.assertEqual(len(out["processed"]), 1)  # 抽查限量
        self.assertEqual(out["pending_left"], 1)
        out2 = process_queue(queue_path=self.queue, library=self.lib,
                             evidence_dir=self.evidence, limit=1, runner=boom)
        self.assertEqual(out2["processed"][0]["status"], "failed")
        self.assertIn("boom", out2["processed"][0]["error"])
        self.assertEqual(len(self.lib.load()), 1)  # 失败不写半成品


if __name__ == "__main__":
    unittest.main()
