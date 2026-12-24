"""3调色/4质检/5音频集成测试（2026-12-24 集成轨）。

覆盖：开关关闭逐字一致、正常片旧配方、偏色自适应+复测、
加强轮/verdict fail 进 gate、测量失败回退、音频参数透传与
meta、金标标题 v6 过/v5a 拦、字幕起音 warn 分级、降噪
clarity 口径、CLI 参数组装。
"""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from editing import color_grade as cg
from editing.pipeline import (EditSpec, build_filter, render_clip,
                             resolve_color_grade)

OLD_GRADE = "eq=saturation=1.05:contrast=1.03:brightness=0.01,unsharp=5:5:0.4"
ENGINE = Path(__file__).resolve().parent.parent


def _spec(**kw):
    base = dict(source=str(ENGINE / "config.json"), template="humor",
                duration_s=20.0, title="测试标题？")
    base.update(kw)
    return EditSpec(**base)


def _frames(rgb, n=6, h=360, w=640, noise=0.0, seed=7):
    # 随机色块+亮度梯度：饱和代理/动态范围在正常带，接近真实画面
    rng = np.random.default_rng(seed)
    blocks = rng.uniform(0.75, 1.25, (h // 40 + 1, w // 40 + 1, 3))
    mult = np.repeat(np.repeat(blocks, 40, 0), 40, 1)[:h, :w]
    _, xx = np.mgrid[0:h, 0:w]
    lum = 0.5 + 0.85 * (xx / w)
    out = []
    for _ in range(n):
        f = np.ones((h, w, 3)) * np.array(rgb, dtype=np.float64) \
            * lum[..., None] * mult
        f[:40, :] = 45    # 暗部/亮部拉开动态范围（真实画面口径）
        f[-40:, :] = 215
        if noise:
            f = f + rng.normal(0, noise, f.shape)
        out.append(np.clip(f, 0, 255))
    return out


class BuildFilterGradeTest(unittest.TestCase):
    def test_disabled_verbatim_all_branches(self):
        for (w, h) in [(1080, 1920), (1920, 1080)]:
            spec = _spec(color_grade_enabled=False,
                         color_grade_result={"filter": "eq=brightness=0.5"})
            fc, _ = build_filter(spec, w, h, burn_text=False)
            self.assertIn(OLD_GRADE, fc)
            self.assertNotIn("brightness=0.5", fc)

    def test_adaptive_filter_consumed(self):
        spec = _spec(color_grade_result={"filter": "eq=brightness=0.03,unsharp=5:5:0.4"})
        fc, _ = build_filter(spec, 1920, 1080, burn_text=False)
        self.assertIn("eq=brightness=0.03", fc)
        self.assertNotIn(OLD_GRADE, fc)

    def test_manual_priority(self):
        spec = _spec(color_grade_manual="eq=saturation=0.9",
                     color_grade_result={"filter": "eq=brightness=0.03"})
        fc, _ = build_filter(spec, 1920, 1080, burn_text=False)
        self.assertIn("eq=saturation=0.9", fc)

    def test_normal_clip_base_filter_verbatim(self):
        self.assertEqual(cg.BASE_FILTER, OLD_GRADE)


class ResolveColorGradeTest(unittest.TestCase):
    def _resolve(self, frames, **kw):
        spec = _spec(**kw)
        with patch.object(cg, "sample_segment_frames",
                          return_value=frames):
            meta = resolve_color_grade(spec, spec.source, 1920, 1080)
        return spec, meta

    def test_disabled(self):
        spec, meta = self._resolve(_frames((150, 130, 100)),
                                   color_grade_enabled=False)
        self.assertFalse(meta["enabled"])
        self.assertEqual(meta["reason"], "disabled")
        self.assertEqual(spec.color_grade_result, {})

    def test_normal_clip_legacy(self):
        spec, meta = self._resolve(_frames((128, 128, 128)))
        self.assertEqual(meta["verdict"], "pass")
        self.assertEqual(meta["filter"], OLD_GRADE)
        self.assertIn("window", meta)
        self.assertIsNotNone(meta["measured"])

    def test_warm_cast_adaptive_and_verify(self):
        # 暖黄偏色：R 高 B 低
        spec, meta = self._resolve(_frames((170, 140, 110)))
        self.assertEqual(meta["mode"], "adaptive")
        self.assertIn("colorchannelmixer", meta["filter"])
        self.assertEqual(meta["verdict"], "pass", meta["verify_detail"])
        self.assertGreaterEqual(meta["rounds"], 1)

    def test_extreme_dark_strengthen_then_fail(self):
        spec, meta = self._resolve(_frames((18, 18, 18)))
        self.assertEqual(meta["rounds"], 2)
        self.assertEqual(meta["verdict"], "fail")

    def test_measure_failure_fallback(self):
        spec = _spec()
        with patch.object(cg, "sample_segment_frames", return_value=[]):
            meta = resolve_color_grade(spec, spec.source, 1920, 1080)
        self.assertEqual(meta["mode"], "legacy_fallback")
        self.assertIn("measure_error", meta["reason"])
        fc, _ = build_filter(spec, 1920, 1080, burn_text=False)
        self.assertIn(OLD_GRADE, fc)

    def test_split_window_measured(self):
        spec = _spec()
        spec.face_track_result = {
            "mode": "split", "trajectory": [{"cx": 0.3}],
            "tracks": [[{"cx": 0.25}], [{"cx": 0.75}]]}
        with patch.object(cg, "sample_segment_frames",
                          return_value=_frames((170, 140, 110))):
            meta = resolve_color_grade(spec, spec.source, 1920, 1080)
        self.assertTrue(meta["window"].startswith("split_"))


class GateColorGoldenTest(unittest.TestCase):
    def test_verdict_fail_blocks(self):
        from quality.gate import _color_grade_check
        c = _color_grade_check({"color_grade": {
            "enabled": True, "verdict": "fail", "rounds": 2,
            "verify_detail": "mean=30", "mode": "adaptive",
            "params": {}}})
        self.assertFalse(c["pass"])

    def test_disabled_warn_pass(self):
        from quality.gate import _color_grade_check
        c = _color_grade_check({"color_grade": {"enabled": False}})
        self.assertTrue(c["pass"] and c["warn"])

    def test_no_evidence_warn_not_pass_claim(self):
        from quality.gate import _color_grade_check
        c = _color_grade_check({})
        self.assertTrue(c["pass"] and c["warn"])
        self.assertIn("未测", c["detail"])

    def test_denoise_clarity_recalibrated(self):
        from quality.gate import _apply_denoise_clarity
        checks = {"clarity": {"pass": False, "warn": False,
                              "detail": "拉普拉斯方差中位=45（<60 判糊）"},
                  "segment_clarity_uniform": {
                      "pass": False, "warn": False,
                      "detail": "三段清晰度=80/45/90"}}
        meta = {"color_grade": {"params": {"hqdn3d": [2, 1, 3, 2]}}}
        out = _apply_denoise_clarity(dict(checks), meta)
        self.assertTrue(out["clarity"]["pass"] and out["clarity"]["warn"])
        # 真糊 <30 仍 FAIL
        checks["clarity"] = {"pass": False, "warn": False,
                             "detail": "拉普拉斯方差中位=12（<60 判糊）"}
        out = _apply_denoise_clarity(dict(checks), meta)
        self.assertFalse(out["clarity"]["pass"])
        # 未降噪不改口径
        out = _apply_denoise_clarity(dict(checks), {"color_grade": {}})
        self.assertFalse(out["segment_clarity_uniform"]["pass"])

    def test_golden_disabled_warn(self):
        from quality.gate import _golden_checks_gate
        checks = _golden_checks_gate("x.mp4", 20, {
            "quality_golden": {"enabled": False}, "title": "t"})
        self.assertTrue(all(c["pass"] and c["warn"]
                            for c in checks.values()))

    def test_subtitle_onset_warn_not_fail(self):
        from quality.gate import _golden_checks_gate
        meta = {"title": "", "subtitle_track": [{"start": 5.0}],
                "voice_onsets": [1.0]}
        checks = _golden_checks_gate("x.mp4", 20, meta)
        c = checks["subtitle_onset_align"]
        self.assertTrue(c["pass"] and c["warn"])

    def test_golden_v6_pass_v5a_fail(self):
        from quality.gate import _golden_checks_gate
        v6 = ENGINE / "data/clips/798-primary-1136503564-v6.mp4"
        v5a = ENGINE / "data/clips/798-primary-1136503564-v5a.mp4"
        if not (v6.exists() and v5a.exists()):
            self.skipTest("金标成片不在本地")
        meta = {"title": "第一眼就是妖娆型？"}
        c6 = _golden_checks_gate(v6, 24.7, meta)["title_glyph_pixels"]
        self.assertTrue(c6["pass"], c6["detail"])
        c5 = _golden_checks_gate(v5a, 24.7, meta)["title_glyph_pixels"]
        self.assertFalse(c5["pass"], c5["detail"])


class CliWiringTest(unittest.TestCase):
    def _args(self, argv):
        import cli
        return cli.build_parser().parse_args(argv)

    def test_edit_args_defaults(self):
        import cli
        args = self._args(["edit", "src.mp4"])
        spec = cli.edit_spec_from_args(args, {}, [])
        self.assertIsNone(spec.audio_mix_ratio)  # 纯清理默认
        self.assertTrue(spec.audio_laugh_protect)
        self.assertTrue(spec.color_grade_enabled)
        self.assertTrue(spec.quality_golden_enabled)

    def test_edit_args_switches(self):
        import cli
        args = self._args(["edit", "src.mp4", "--audio-mix-ratio", "0.75",
                           "--no-laugh-protect", "--no-color-grade",
                           "--no-golden-check", "--grade", "eq=brightness=0.02"])
        spec = cli.edit_spec_from_args(args, {}, [],
                                       voice_onsets=[1.0, 2.0])
        self.assertEqual(spec.audio_mix_ratio, 0.75)
        self.assertFalse(spec.audio_laugh_protect)
        self.assertFalse(spec.color_grade_enabled)
        self.assertFalse(spec.quality_golden_enabled)
        self.assertEqual(spec.color_grade_manual, "eq=brightness=0.02")
        self.assertEqual(spec.voice_onsets, [1.0, 2.0])

    def test_config_switches(self):
        import cli
        args = self._args(["edit", "src.mp4"])
        cfg = {"color_grade": {"enabled": False},
               "quality_golden": {"enabled": False},
               "audio_clean": {"laugh_protect": False}}
        spec = cli.edit_spec_from_args(args, cfg, [])
        self.assertFalse(spec.color_grade_enabled)
        self.assertFalse(spec.quality_golden_enabled)
        self.assertFalse(spec.audio_laugh_protect)


class RenderMetaTest(unittest.TestCase):
    """真渲染小样本：音频参数透传 + meta 四件套。"""

    def test_render_meta_and_audio_passthrough(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "src.mp4"
            bgm = td / "bgm.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error",
                 "-f", "lavfi", "-i",
                 "testsrc2=size=1920x1080:rate=30:duration=16",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=16",
                 "-c:v", "libx264", "-preset", "ultrafast",
                 "-c:a", "aac", "-shortest", str(src)],
                check=True, timeout=180)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                 "sine=frequency=220:duration=16", str(bgm)],
                check=True, timeout=60)
            captured = {}

            def fake_clean(source, start, duration, **kw):
                captured.update(kw)
                wav = td / "voice.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                     "sine=frequency=330:duration=15", str(wav)],
                    check=True, timeout=60)
                return str(wav), {"enabled": True,
                                  "method": "gtcrn+spectral_gate",
                                  "mix_clean_ratio": kw.get("mix_ratio"),
                                  "laugh_protect": kw.get("laugh_protect")}

            spec = EditSpec(
                source=str(src), template="romantic", duration_s=15.0,
                title="测试标题", output=str(td / "out.mp4"),
                bgm_path=str(bgm), use_hyperframes=False,
                face_track_enabled=False, highlight_v4_enabled=False,
                highlight_at_s=10.0, highlight_manual=True,
                audio_mix_ratio=0.8, audio_laugh_protect=False,
                subtitles=[{"start": 1.0, "end": 2.0, "text": "你好"}],
                voice_onsets=[1.05])
            with patch("editing.audio_clean.clean_source_audio",
                       fake_clean):
                meta = render_clip(spec)
            self.assertEqual(captured["mix_ratio"], 0.8)
            self.assertFalse(captured["laugh_protect"])
            self.assertEqual(meta["audio_clean"]["mix_clean_ratio"], 0.8)
            cg_meta = meta["color_grade"]
            for key in ("enabled", "mode", "reason", "measured",
                        "params", "rounds", "verdict", "elapsed_s"):
                self.assertIn(key, cg_meta)
            self.assertTrue(meta["quality_golden"]["enabled"])
            self.assertEqual(meta["subtitle_alignment"]["source"],
                             "transcript_segments")
            self.assertTrue(Path(meta["clip"]).exists())


if __name__ == "__main__":
    unittest.main()
