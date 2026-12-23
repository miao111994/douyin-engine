import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.library import validate_entry
from teardown.rea_adapter import ReaInstallBlocked, map_breakdown, run_rea_decompose

FIXTURE = {
    "source": {"duration": 42.6, "aspect_ratio": "9:16"},
    "summary": {"duration": 42.6, "avg_shot_s": 10.64,
                "verdict": "ai_video", "confidence": 0.3},
    "shots": [
        {"index": 1, "start": 0.0, "end": 1.667, "transition_in": "start"},
        {"index": 2, "start": 1.667, "end": 42.6, "transition_in": "jump"},
    ],
    "packaging": {"text_cues": [
        {"kind": "subtitle", "t0": 0.0, "t1": 1.7, "text": "做兄弟在心中",
         "conf": 0.99, "line_h": 0.027, "band": "middle",
         "style": {"fill_name": "白"}, "style_zh": "白字、字高 2.7%"},
        {"kind": "huazi", "t0": 1.5, "t1": 1.7, "text": "19:37"},
    ]},
    "audio": {"tempo_bpm": 136.0, "cuts_on_beat_ratio": 0.5,
              "music": {"present": True, "tempo_bpm": 136.0}},
    "stems": {"ok": True, "model": "UVR", "vocals": "vocals.wav",
              "music": "music.wav", "effects": "effects.wav"},
    "moments": {"hints": []},
}
META = {"creator": "童锦程798", "tier": "head", "route_tags": ["幽默"],
        "work_title": "做兄弟在心中",
        "source_url": "https://www.douyin.com/video/7280136873870249255",
        "aweme_id": "7280136873870249255"}


class TestReaAdapter(unittest.TestCase):
    def test_map_to_schema_valid(self):
        out = map_breakdown(FIXTURE, META)
        self.assertEqual(validate_entry(out["entry"]), [])
        self.assertIn("白字", out["entry"]["subtitle_style"])
        self.assertEqual(out["entry"]["pacing_cuts"], [1.667])
        self.assertEqual(out["entry"]["template_params"]["rea_bgm_tempo_bpm"], 136.0)

    def test_judgment_only_pending_not_in_entry(self):
        out = map_breakdown(FIXTURE, META)
        self.assertNotIn("ai_video", str(out["entry"]))
        pending = out["evidence"]["judgment_pending_confirmation"]
        self.assertIn("待确认", pending["status"])
        self.assertEqual(len(out["evidence"]["overlay_pending_confirmation"]), 1)

    def test_run_missing_video_raises(self):
        # 用户 2026-12-22 已批准执行 vendor；CLI 已装时缺文件应报错不静默
        with self.assertRaises((ReaInstallBlocked, FileNotFoundError)):
            run_rea_decompose("/nonexistent/x.mp4", "/tmp/out")

    def test_real_trial_breakdown_if_present(self):
        p = (Path(__file__).resolve().parents[2] / "hidden_files" /
             "rea-hyperframes-audit/rea-trial/out/rank24-ocr/breakdown.json")
        if not p.exists():
            self.skipTest("trial breakdown not present")
        from teardown.rea_adapter import map_breakdown_file
        out = map_breakdown_file(p, META)
        self.assertEqual(validate_entry(out["entry"]), [])
        self.assertGreaterEqual(len(out["evidence"]["subtitle_timeline"]), 20)
        self.assertEqual(len(out["evidence"]["shots"]), 4)


if __name__ == "__main__":
    unittest.main()
