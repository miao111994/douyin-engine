"""preflight BGM 门修复单测：缓存/模板/阈值0.08/无BGM跳过。"""
import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from editing import bgm_fit  # noqa: E402
from quality.preflight import (format_preflight_line, run_preflight,  # noqa: E402
                               validate_preflight)


def checker(verdict="pass", tier="no_signal"):
    def fn(path, start_s=0.0, duration_s=None, focus_x=0.5,
           crop_bottom_ratio=0.0, burned_prescreen=False):
        return {"verdict": verdict, "failed": [], "warnings": [],
                "metrics": {}, "remediation": [],
                "burned_prescreen": {"tier": tier, "score": 0.1,
                                     "detail": "x"}}
    return fn


class TestTemplates(unittest.TestCase):
    def test_template_fills_weak_profile(self):
        p = bgm_fit.make_profile("humor_contrast", scene_en="game show")
        self.assertTrue(p.positive_prompts and p.negative_prompts)
        self.assertTrue(p.emotion_en)
        self.assertEqual(p.bpm_range, (110.0, 150.0))
        self.assertEqual(p.scene_en, "game show")

    def test_profile_from_dict_template_override(self):
        p = bgm_fit.profile_from_dict(
            {"template": "romance", "scene_en": "confession",
             "bpm_range": [70, 90]})
        self.assertEqual(p.bpm_range, (70, 90))
        self.assertIn("romantic", p.emotion_en)

    def test_unknown_template_raises(self):
        with self.assertRaises(ValueError):
            bgm_fit.make_profile("nope")


class TestThresholdDisplay(unittest.TestCase):
    def test_gate_report_default_008(self):
        p = bgm_fit.make_profile("humor_contrast")
        rep = bgm_fit.gate_report(p, [])
        self.assertEqual(rep["thresholds"]["margin_min"], 0.08)

    def test_gate_report_from_track(self):
        ts = bgm_fit.TrackScore(name="x", path="y", margin_min=0.08)
        rep = bgm_fit.gate_report(bgm_fit.make_profile(), [ts])
        self.assertEqual(rep["thresholds"]["margin_min"], 0.08)


class TestNoBgmSkip(unittest.TestCase):
    def test_no_bgm_skips_ranker_and_validates(self):
        calls = []
        pf = run_preflight(
            "/tmp/s.mp4", source_checker=checker(), no_bgm=True,
            bgm_ranker=lambda p, c: calls.append(1) or [])
        self.assertEqual(pf["verdict"], "pass")
        self.assertTrue(pf["acceptable_for_edit"])
        self.assertEqual(pf["bgm_fit"]["status"], "skipped_no_bgm")
        self.assertEqual(pf["bgm_fit"]["thresholds"]["margin_min"], 0.08)
        self.assertEqual(calls, [])
        ok, problems = validate_preflight(pf)
        self.assertTrue(ok, problems)
        self.assertIn("跳过语义门", format_preflight_line(pf))

    def test_voice_dense_template_skips(self):
        pf = run_preflight(
            "/tmp/s.mp4", source_checker=checker(verdict="conditional"),
            bgm_profile={"template": "voice_dense_no_bgm"})
        self.assertEqual(pf["verdict"], "conditional")
        self.assertEqual(pf["bgm_fit"]["status"], "skipped_no_bgm")

    def test_skipped_without_reason_rejected(self):
        pf = run_preflight("/tmp/s.mp4", source_checker=checker(),
                           no_bgm=True)
        pf["bgm_fit"]["reason"] = ""
        ok, _ = validate_preflight(pf)
        self.assertFalse(ok)


class TestClapCache(unittest.TestCase):
    def test_audio_and_text_cache_roundtrip(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            audio = os.path.join(td, "a.wav")
            with open(audio, "wb") as fh:
                fh.write(b"fake")
            with patch.object(bgm_fit, "CACHE_DIR", td):
                key = {"model": "clap2", "step": 2.0,
                       "file": bgm_fit._file_key(audio)}
                bgm_fit._cache_save("audio", key,
                                    {"starts": np.array([0.0, 2.0]),
                                     "emb": np.ones((2, 4))})
                hit = bgm_fit._cache_load("audio", key)
                self.assertEqual(hit["emb"].shape, (2, 4))
                # 文件变更 -> 键变化 -> 未命中
                time.sleep(0.01)
                with open(audio, "ab") as fh:
                    fh.write(b"more")
                key2 = {"model": "clap2", "step": 2.0,
                        "file": bgm_fit._file_key(audio)}
                self.assertIsNone(bgm_fit._cache_load("audio", key2))
                # 损坏缓存当未命中
                path = bgm_fit._cache_file("audio", key)
                with open(path, "wb") as fh:
                    fh.write(b"broken")
                self.assertIsNone(bgm_fit._cache_load("audio", key))

    def test_clap2_audio_cache_hit_skips_model(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            audio = os.path.join(td, "a.wav")
            with open(audio, "wb") as fh:
                fh.write(b"fake")
            c = bgm_fit.Clap2Onnx.__new__(bgm_fit.Clap2Onnx)
            c._audio_sess = None
            c._text_sess = None
            c._text_cache = {}
            with patch.object(bgm_fit, "CACHE_DIR", td):
                key = {"model": "clap2", "step": 2.0,
                       "file": bgm_fit._file_key(audio)}
                bgm_fit._cache_save("audio", key,
                                    {"starts": np.array([0.0]),
                                     "emb": np.ones((1, 4))})
                starts, emb = c.audio_embed_windows(audio)
            self.assertTrue(c.last_cache_hit)
            self.assertEqual(starts, [0.0])
            self.assertEqual(emb.shape, (1, 4))
            self.assertIsNone(c._audio_sess)  # 未载模型


if __name__ == "__main__":
    unittest.main()
