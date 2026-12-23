"""QC P0 回归（2026-12-22）：前置门 verdict 进确认包、look pending 与
warnings 未处置拦截打包、标题多版本/warnings处置进 md、合规扩展到
字幕/置顶评。零付费、合成素材。"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from publish.package import build_package
from quality import gate


def valid_preflight():
    """构造 validate_preflight 能过的完整前置门 schema。"""
    return {
        "verdict": "pass", "pass": True,
        "source_gate": {
            "verdict": "pass", "pass": True,
            "acceptable_for_edit": True, "failed": [], "warnings": [],
            "checks": {}, "metrics": {"width": 1080, "height": 1920},
            "remediation": []},
        "burned_prescreen": {
            "tier": "no_signal", "score": 0.1, "frames": 12,
            "metrics": {}, "detail": "未检出文字信号（合成测试）"},
        "bgm_fit": {
            "status": "ran", "selected": "测试曲",
            "selected_track": {"name": "测试曲", "title": "测试曲",
                               "gate_pass": True},
            "tracks": [{"name": "测试曲", "gate_pass": True}]},
    }


def clip_result(td, **kw):
    clip = Path(td) / "clip.mp4"
    clip.write_bytes(b"x")
    base = {"clip": str(clip), "template": "romantic",
            "highlight_at_s": 11.0, "highlight_text": "就是这里",
            "hook_type": "命题标题常驻", "bgm_beat_s": 11.0,
            "preflight": valid_preflight(),
            "title_variants": ["她笑了？", "嘴上说不热", "傲娇本娇"],
            "title_variant_styles": ["白橙悬念", "青蓝反差", "白字描边"]}
    base.update(kw)
    return base


def quality(**kw):
    base = {"pass": True, "resolution": "1080x1920", "duration_s": 16,
            "size_mb": 5.0, "warnings": [],
            "look_check": "passed: 抽帧目检清晰细腻（合成测试）"}
    base.update(kw)
    return base


class TestPackageIntercepts(unittest.TestCase):
    def _build(self, td, result, q, **kw):
        return build_package(result, q, title="她笑了？", caption="文案",
                             tags=["浪漫"], out_dir=str(Path(td) / "pkg"),
                             date="2026-12-22", **kw)

    def test_pending_look_refused(self):
        with tempfile.TemporaryDirectory() as td:
            for look in ("pending: clear/detailed", "pending", "", None):
                q = quality()
                if look is None:
                    q.pop("look_check")
                else:
                    q["look_check"] = look
                with self.assertRaises(ValueError):
                    self._build(td, clip_result(td), q)

    def test_undisposed_warnings_refused(self):
        with tempfile.TemporaryDirectory() as td:
            q = quality(warnings=["packaging_hyperframes", "sharpness"])
            with self.assertRaises(ValueError):
                self._build(td, clip_result(td), q)
            # 空处置文本不算覆盖；只覆盖一条仍拒绝
            with self.assertRaises(ValueError):
                self._build(td, clip_result(td), q,
                            warnings_disposition={
                                "packaging_hyperframes": "已确认旧路径",
                                "sharpness": "  "})

    def test_disposition_passes_and_md_self_proves(self):
        with tempfile.TemporaryDirectory() as td:
            q = quality(warnings=["packaging_hyperframes", "sharpness"])
            disposition = {"packaging_hyperframes": "开关关闭旧烧录路径，已确认",
                           "sharpness": "抽帧目检清晰，合成源锐度警告可接受"}
            pkg = self._build(td, clip_result(td), q,
                              warnings_disposition=disposition)
            self.assertEqual(pkg["preflight"], valid_preflight())
            self.assertEqual(pkg["title_variants"],
                             ["她笑了？", "嘴上说不热", "傲娇本娇"])
            self.assertEqual(pkg["warnings"],
                             ["packaging_hyperframes", "sharpness"])
            self.assertEqual(pkg["warnings_disposition"], disposition)
            md = Path(pkg["package_md"]).read_text(encoding="utf-8")
            for needle in ("标题多版本", "她笑了？", "嘴上说不热", "傲娇本娇",
                           "前置门", "packaging_hyperframes",
                           "开关关闭旧烧录路径，已确认", "sharpness",
                           "抽帧目检清晰", "观感项：passed:"):
                self.assertIn(needle, md)

    def test_disposition_priority_quality_then_clip(self):
        with tempfile.TemporaryDirectory() as td:
            q = quality(warnings=["sharpness"],
                        warnings_disposition={"sharpness": "quality层处置"})
            pkg = self._build(td, clip_result(td), q)
            self.assertEqual(pkg["warnings_disposition"],
                             {"sharpness": "quality层处置"})
            q2 = quality(warnings=["sharpness"])
            result = clip_result(
                td, warnings_disposition={"sharpness": "clip层处置"})
            pkg2 = self._build(td, result, q2)
            self.assertEqual(pkg2["warnings_disposition"],
                             {"sharpness": "clip层处置"})

    def test_compliance_covers_subtitle_and_pinned(self):
        # 字幕/置顶评含拦截词时打包须被合规拦下（词表样本见 compliance 测试）
        with tempfile.TemporaryDirectory() as td:
            for kw in ({"subtitle_text": "直接两个巴子"},
                       {"pinned_comment": "直接两个巴子"}):
                with self.assertRaises(ValueError):
                    self._build(td, clip_result(td, **kw), quality())


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class TestGatePreflightAndLook(unittest.TestCase):
    def _clip(self, td):
        clip = Path(td) / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=720x1280:rate=15", "-f", "lavfi",
             "-i", "sine=frequency=440:sample_rate=44100", "-t", "6",
             "-c:v", "libx264", "-preset", "ultrafast",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
            check=True, capture_output=True)
        return str(clip)

    def test_no_preflight_fails_gate(self):
        with tempfile.TemporaryDirectory() as td:
            clip = self._clip(td)
            with mock.patch.object(gate, "aesthetic_checks",
                                   return_value={}):
                r = gate.check_clip(clip, "romantic", meta={})
            self.assertIn("preflight_gates", r["checks"])
            self.assertFalse(r["checks"]["preflight_gates"]["pass"])
            self.assertFalse(r["pass"])
            self.assertTrue(r["look_check"].startswith("pending"))

    def test_valid_preflight_look_and_undisposed(self):
        with tempfile.TemporaryDirectory() as td:
            clip = self._clip(td)
            meta = {"preflight": valid_preflight(),
                    "look_checked": True,
                    "look_check_detail": "抽帧目检清晰细腻",
                    "look_checked_by": "test", "look_frames": [1, 2, 3],
                    "warnings_disposition": {"highlight_shadow": "影子只记录"}}
            warn = {"highlight_shadow": {"pass": True, "warn": True,
                                         "detail": "shadow"},
                    "sharpness": {"pass": True, "warn": True,
                                  "detail": "soft"}}
            with mock.patch.object(gate, "aesthetic_checks",
                                   return_value=dict(warn)):
                r = gate.check_clip(clip, "romantic", meta=meta)
            self.assertTrue(r["checks"]["preflight_gates"]["pass"],
                            r["checks"]["preflight_gates"])
            self.assertTrue(r["look_check"].startswith(
                "passed: 抽帧目检清晰细腻"))
            self.assertIn("by=test", r["look_check"])
            self.assertIn("frames=3", r["look_check"])
            self.assertEqual(r["warnings_disposition"],
                             {"highlight_shadow": "影子只记录"})
            self.assertIn("sharpness", r["warnings_undisposed"])
            self.assertNotIn("highlight_shadow",
                             r["warnings_undisposed"])


if __name__ == "__main__":
    unittest.main()
