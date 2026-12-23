import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from editing.bgm_fit import ContentProfile, TrackScore, rank_candidates  # noqa: E402


def _profile():
    return ContentProfile(
        scene_en="s", transcript_en="t", emotion_en=["sassy"],
        positive_prompts=["funny comedic music"],
        negative_prompts=["romantic piano ballad"],
        bpm_range=(110.0, 150.0))


class BgmFitGateTest(unittest.TestCase):
    def test_gate_pass_ranked_before_fail(self):
        ok = TrackScore(name="ok", path="a", gate_pass=True, rank_score=0.5)
        bad = TrackScore(name="bad", path="b", gate_pass=False, rank_score=9.9)
        with patch("editing.bgm_fit.score_track",
                   side_effect=lambda c, p, n, path: ok if n == "ok" else bad):
            ranked = rank_candidates(_profile(), {"bad": "b", "ok": "a"}, clap=object())
        self.assertEqual([s.name for s in ranked], ["ok", "bad"])

    def test_thresholds_exist(self):
        from editing import bgm_fit
        self.assertGreater(bgm_fit.SEMANTIC_MARGIN_MIN, 0)
        self.assertGreater(bgm_fit.SEMANTIC_POS_MIN, 0)

    def test_clap2_scene_prompts_and_gate(self):
        from editing.bgm_fit import Clap2Onnx
        c = Clap2Onnx.__new__(Clap2Onnx)  # 不载模型只验提示构造
        pos, neg = c.prompts_for(_profile())
        self.assertIn("fits this scene: s", pos[0])
        self.assertIn("sassy", pos[1])
        self.assertEqual(neg, ["This is romantic piano ballad."])
        self.assertEqual(Clap2Onnx.margin_min, 0.08)

    def test_beat_this_missing_model_fallback(self):
        from editing import bgm_fit
        with patch.object(bgm_fit, "BEAT_DIR", "/nonexistent"):
            bgm_fit._BEAT_CACHE.pop("x.wav", None)
            self.assertIsNone(bgm_fit.beat_this_downbeats("x.wav"))


if __name__ == "__main__":
    unittest.main()
