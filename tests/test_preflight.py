"""quality.preflight 前置三门串联单测：全注入 fake，零付费零网络。"""
import json
import unittest
from types import SimpleNamespace

from quality.preflight import (format_preflight_line, run_preflight,
                               validate_preflight)

PROFILE = {
    "scene_en": "sassy girl teasing",
    "transcript_en": "playful banter",
    "emotion_en": ["sassy", "playful"],
    "positive_prompts": ["funny comedic music"],
    "negative_prompts": ["romantic piano ballad"],
    "bpm_range": [110, 150],
}
CANDIDATES = {"好曲": "/tmp/good.mp3", "差曲": "/tmp/bad.mp3"}


def make_checker(verdict="pass", tier="no_signal", score=0.1,
                 calls=None):
    def checker(path, start_s=0.0, duration_s=None, focus_x=0.5,
                crop_bottom_ratio=0.0, measure_clarity=True,
                burned_prescreen=False):
        if calls is not None:
            calls.append({"path": path, "start_s": start_s,
                          "duration_s": duration_s, "focus_x": focus_x,
                          "crop_bottom_ratio": crop_bottom_ratio,
                          "burned_prescreen": burned_prescreen})
        result = {
            "source": path, "verdict": verdict,
            "failed": ["bitrate_bpp"] if verdict == "reject" else [],
            "warnings": ["crop_resolution"]
                        if verdict == "conditional" else [],
            "metrics": {"crop_w": 608},
            "remediation": ["换高码率源"] if verdict == "reject" else [],
        }
        if tier is not None:
            result["burned_prescreen"] = {
                "tier": tier, "score": score,
                "detail": f"tier={tier} 说明"}
        return result
    return checker


def make_ranker(scores, calls=None):
    def ranker(profile, candidates):
        if calls is not None:
            calls.append({"profile": profile, "candidates": candidates})
        return scores
    return ranker


def track(name, gate_pass, margin=0.12, bpm=128.0):
    return SimpleNamespace(
        name=name, path=f"/tmp/{name}.mp3", gate_pass=gate_pass,
        semantic_margin=margin, semantic_pos=0.21, semantic_neg=0.09,
        bpm=bpm, peak_sec_in_clip=10.0, segment_start_sec=3.0,
        best_window_sec=3.0, rank_score=0.9, vocal_band_ratio=0.2,
        arc_corr=0.8, downbeat_dist_sec=0.05, loops_needed=0,
        reasons=["语义过门"] if gate_pass else ["语义未过门"])


GOOD_SCORES = [track("差曲", False, margin=0.01),
               track("好曲", True)]


def run(verdict="pass", tier="no_signal", scores=GOOD_SCORES,
        profile=PROFILE, candidates=CANDIDATES, **kw):
    return run_preflight(
        "/tmp/source.mp4", start_s=5.0, duration_s=18.5,
        source_checker=make_checker(verdict, tier, **kw),
        bgm_profile=profile, bgm_candidates=candidates,
        bgm_ranker=make_ranker(scores))


class TestRunPreflight(unittest.TestCase):
    def test_pass_full_schema_and_checker_kwargs(self):
        checker_calls, ranker_calls = [], []
        pf = run_preflight(
            "/tmp/source.mp4", start_s=5.0, duration_s=18.5,
            focus_x=0.4, crop_bottom_ratio=0.1,
            source_checker=make_checker(calls=checker_calls),
            bgm_profile=PROFILE, bgm_candidates=CANDIDATES,
            bgm_ranker=make_ranker(
                [track("好曲", True),
                 {"name": "字典曲", "path": "/tmp/d.mp3",
                  "gate_pass": False, "semantic_margin": 0.0,
                  "bpm": 90.0, "reasons": ["未过门"]}],
                calls=ranker_calls))
        self.assertEqual(pf["verdict"], "pass")
        self.assertTrue(pf["acceptable_for_edit"])
        self.assertEqual(pf["obligations"], [])
        self.assertEqual(pf["source"], "/tmp/source.mp4")
        self.assertIn("T", pf["ran_at"])
        # source_checker 关键字调用且必传 burned_prescreen=True
        self.assertEqual(checker_calls, [{
            "path": "/tmp/source.mp4", "start_s": 5.0,
            "duration_s": 18.5, "focus_x": 0.4,
            "crop_bottom_ratio": 0.1, "burned_prescreen": True}])
        # dict profile 转 ContentProfile，bpm_range 转 tuple
        profile = ranker_calls[0]["profile"]
        self.assertEqual(profile.scene_en, "sassy girl teasing")
        self.assertEqual(profile.bpm_range, (110, 150))
        self.assertEqual(ranker_calls[0]["candidates"], CANDIDATES)
        # schema 各块
        self.assertEqual(pf["source_gate"]["verdict"], "pass")
        self.assertEqual(pf["source_gate"]["metrics"], {"crop_w": 608})
        self.assertEqual(pf["burned_prescreen"]["tier"], "no_signal")
        bgm = pf["bgm_fit"]
        self.assertEqual(bgm["status"], "ran")
        self.assertEqual(bgm["selected"], "好曲")
        self.assertIs(bgm["selected_track"]["gate_pass"], True)
        self.assertEqual(bgm["selected_track"]["semantic_margin"], 0.12)
        self.assertEqual(len(bgm["tracks"]), 2)
        self.assertEqual(bgm["tracks"][1]["name"], "字典曲")
        self.assertIn("margin_min", bgm["thresholds"])
        json.dumps(pf, ensure_ascii=False)  # 确认包可序列化
        ok, problems = validate_preflight(pf)
        self.assertTrue(ok, problems)

    def test_selected_is_first_gate_pass(self):
        pf = run(scores=[track("差曲", False), track("好曲", True),
                         track("次曲", True)])
        self.assertEqual(pf["bgm_fit"]["selected"], "好曲")

    def test_conditional_source_requires_visual_check(self):
        pf = run(verdict="conditional")
        self.assertEqual(pf["verdict"], "conditional")
        self.assertTrue(pf["acceptable_for_edit"])
        self.assertTrue(any("抽帧目检" in o
                            for o in pf["obligations"]))

    def test_burned_tier_signal_forces_conditional(self):
        for tier in ("watch", "suspect", "unmeasurable"):
            with self.subTest(tier=tier):
                pf = run(tier=tier, score=0.9)
                self.assertEqual(pf["verdict"], "conditional")
                self.assertTrue(pf["acceptable_for_edit"])
                self.assertTrue(any("抽帧目检" in o
                                    for o in pf["obligations"]))
                self.assertEqual(pf["burned_prescreen"]["tier"], tier)

    def test_source_reject_skips_bgm_and_reject_wins(self):
        ranker_calls = []
        pf = run_preflight(
            "/tmp/source.mp4",
            source_checker=make_checker("reject"),
            bgm_profile=PROFILE, bgm_candidates=CANDIDATES,
            bgm_ranker=make_ranker(GOOD_SCORES, calls=ranker_calls))
        self.assertEqual(pf["verdict"], "reject")
        self.assertFalse(pf["acceptable_for_edit"])
        self.assertEqual(pf["bgm_fit"]["status"], "not_run")
        self.assertIsNone(pf["bgm_fit"]["selected"])
        self.assertEqual(ranker_calls, [])  # reject 不跑 BGM 省时
        self.assertEqual(pf["source_gate"]["failed"], ["bitrate_bpp"])

    def test_bgm_no_selected_reject(self):
        pf = run(scores=[track("差曲", False), track("更差", False)])
        self.assertEqual(pf["verdict"], "reject")
        self.assertFalse(pf["acceptable_for_edit"])
        self.assertEqual(pf["bgm_fit"]["status"], "ran")
        self.assertIsNone(pf["bgm_fit"]["selected"])
        self.assertIsNone(pf["bgm_fit"]["selected_track"])
        self.assertTrue(any("bgm-fit" in o
                            for o in pf["obligations"]))

    def test_bgm_not_run_incomplete(self):
        for profile, candidates in ((None, None), (PROFILE, None),
                                    (None, CANDIDATES), (PROFILE, {})):
            with self.subTest(profile=bool(profile),
                              candidates=bool(candidates)):
                pf = run(profile=profile, candidates=candidates)
                self.assertEqual(pf["verdict"], "incomplete")
                self.assertFalse(pf["acceptable_for_edit"])
                self.assertEqual(pf["bgm_fit"]["status"], "not_run")
                self.assertTrue(any("须跑bgm-fit" in o
                                    for o in pf["obligations"]))

    def test_incomplete_keeps_visual_obligation(self):
        pf = run(verdict="conditional", profile=None, candidates=None)
        self.assertEqual(pf["verdict"], "incomplete")
        self.assertTrue(any("须跑bgm-fit" in o
                            for o in pf["obligations"]))
        self.assertTrue(any("抽帧目检" in o
                            for o in pf["obligations"]))

    def test_burned_missing_incomplete(self):
        pf = run(tier=None)
        self.assertEqual(pf["verdict"], "incomplete")
        self.assertFalse(pf["acceptable_for_edit"])
        self.assertIsNone(pf["burned_prescreen"])
        self.assertTrue(any("burned-prescreen" in o
                            for o in pf["obligations"]))


class TestValidatePreflight(unittest.TestCase):
    def valid_pf(self):
        return run()

    def test_valid_pass_and_conditional(self):
        for pf in (self.valid_pf(), run(verdict="conditional")):
            ok, problems = validate_preflight(pf)
            self.assertTrue(ok, problems)
            self.assertEqual(problems, [])

    def test_empty_and_non_dict(self):
        for pf in (None, {}, [], "pass", 0):
            with self.subTest(pf=repr(pf)):
                ok, problems = validate_preflight(pf)
                self.assertFalse(ok)
                self.assertTrue(problems)

    def test_bad_verdict(self):
        for verdict in ("reject", "incomplete", None, "unknown"):
            pf = self.valid_pf()
            pf["verdict"] = verdict
            ok, problems = validate_preflight(pf)
            self.assertFalse(ok)
            self.assertTrue(any("verdict" in p for p in problems))

    def test_burned_missing(self):
        for burned in (None, {}, {"score": 0.1}):
            pf = self.valid_pf()
            pf["burned_prescreen"] = burned
            ok, problems = validate_preflight(pf)
            self.assertFalse(ok)
            self.assertTrue(any("burned_prescreen" in p
                                for p in problems))
        pf = self.valid_pf()
        del pf["burned_prescreen"]
        ok, problems = validate_preflight(pf)
        self.assertFalse(ok)

    def test_bgm_not_ran(self):
        pf = run(profile=None, candidates=None)
        ok, problems = validate_preflight(pf)
        self.assertFalse(ok)
        self.assertTrue(any("bgm_fit.status" in p for p in problems))

    def test_selected_empty(self):
        pf = self.valid_pf()
        pf["bgm_fit"]["selected"] = None
        ok, problems = validate_preflight(pf)
        self.assertFalse(ok)
        self.assertTrue(any("selected为空" in p for p in problems))

    def test_selected_track_not_gate_pass(self):
        for selected_track in (None, {}, {"gate_pass": False},
                               {"gate_pass": 1}, {"name": "好曲"}):
            pf = self.valid_pf()
            pf["bgm_fit"]["selected_track"] = selected_track
            ok, problems = validate_preflight(pf)
            self.assertFalse(ok, selected_track)
            self.assertTrue(any("gate_pass" in p for p in problems))


class TestFormatPreflightLine(unittest.TestCase):
    def test_line_contains_source_burned_bgm(self):
        line = format_preflight_line(run(verdict="conditional",
                                         tier="watch", score=0.456))
        self.assertNotIn("\n", line)
        self.assertIn("conditional", line)
        self.assertIn("源门conditional", line)
        self.assertIn("烧录watch", line)
        self.assertIn("好曲", line)
        self.assertIn("margin=0.120", line)
        self.assertIn("bpm=128.0", line)

    def test_empty_pf_not_run_hint(self):
        for pf in (None, {}, []):
            line = format_preflight_line(pf)
            self.assertIn("未跑", line)
            self.assertNotIn("\n", line)

    def test_incomplete_line_shows_bgm_not_run(self):
        line = format_preflight_line(run(profile=None, candidates=None))
        self.assertIn("incomplete", line)
        self.assertIn("BGM未跑", line)


if __name__ == "__main__":
    unittest.main()
