"""高光 v4 影子运行测试：单判定影子秒、双判分歧信号、失败不阻断、
pending 补判、pipeline 开关、QC/确认包定秒展示。2026-12-24 转生产：
判读决策渲染前定秒，分歧/失败回退 B1（集成全链见
test_highlight_integration）。"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from editing.highlight_shadow import (complete_pending_shadow,
                                      format_shadow_line, run_shadow)
from editing.pipeline import EditSpec, render_clip
from publish.package import build_package
from quality.gate import check_clip


def segs(n=14, step=5.0):
    return [{"start": 2 + i * step, "end": 4 + i * step,
             "text": f"爱情里第{i}个道理是真诚", "punct": "。"}
            for i in range(n)]


def judge_by_onset(reverse=False, confidence=0.8, abstain=False):
    def judge(packet, prompt):
        cands = sorted(packet["candidates"],
                       key=lambda c: c["onset_s"], reverse=reverse)
        return {"ranking": [c["letter"] for c in cands],
                "confidence": confidence, "abstain": abstain,
                "top1_reason": "test"}
    return judge


class TestShadowRun(unittest.TestCase):
    def _run(self, td, **kw):
        return run_shadow(duration_s=72, segments=segs(),
                          category="romantic",
                          desc="“爱情里第3个道理是真诚”",
                          production_at_s=17.0, production_text="B1句",
                          clip_id="clip1", source="src.mp4",
                          template="romantic",
                          log_path=str(Path(td) / "shadow.jsonl"), **kw)

    def test_single_judge_records_diff_and_log(self):
        with tempfile.TemporaryDirectory() as td:
            rec = self._run(td, judge_a=judge_by_onset())
            self.assertEqual(rec["shadow"]["status"], "ok")
            self.assertEqual(rec["production"]["method"], "B1")
            self.assertEqual(rec["production"]["at_s"], 17.0)
            self.assertEqual(rec["production"]["text"], "B1句")
            self.assertIsNotNone(rec["shadow"]["at_s"])
            self.assertAlmostEqual(
                rec["diff"]["delta_s"],
                rec["shadow"]["at_s"] - 17.0, places=2)
            self.assertEqual(rec["dual"]["decision"], "single_judge_only")
            lines = Path(td, "shadow.jsonl").read_text(
                encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["clip_id"], "clip1")

    def test_dual_agree_and_disagree_signal(self):
        with tempfile.TemporaryDirectory() as td:
            agree = self._run(td, judge_a=judge_by_onset(),
                              judge_b=judge_by_onset())
            self.assertEqual(agree["dual"]["agreement"], "same_peak")
            self.assertFalse(agree["dual"]["abstain_signal"])
            disagree = self._run(td, judge_a=judge_by_onset(),
                                 judge_b=judge_by_onset(reverse=True))
            self.assertEqual(disagree["dual"]["agreement"], "disagree")
            self.assertTrue(disagree["dual"]["abstain_signal"])
            # 分歧只出信号，影子秒仍是 A 单判（不融合、不弃秒）
            self.assertEqual(disagree["shadow"]["at_s"],
                             agree["shadow"]["at_s"])
            self.assertEqual(disagree["shadow"]["status"], "ok")

    def test_judge_failure_never_raises(self):
        def boom(packet, prompt):
            raise RuntimeError("judge down")
        with tempfile.TemporaryDirectory() as td:
            rec = self._run(td, judge_a=boom, judge_b=boom)
            self.assertEqual(rec["shadow"]["status"], "error")
            self.assertIsNone(rec["shadow"]["at_s"])
            # A 挂 B 活：降级用 B，标注 judge=b
            rec2 = self._run(td, judge_a=boom,
                             judge_b=judge_by_onset())
            self.assertEqual(rec2["shadow"]["status"], "ok")
            self.assertEqual(rec2["shadow"]["judge"], "b")

    def test_pending_then_complete(self):
        with tempfile.TemporaryDirectory() as td:
            log = str(Path(td) / "shadow.jsonl")
            rec = self._run(td)  # 无 judge → pending 落盘
            self.assertEqual(rec["shadow"]["status"], "pending_judge")
            self.assertNotIn("_pending", rec)  # 大字段只在日志
            done = complete_pending_shadow(
                log, clip_id="clip1", judge_a=judge_by_onset(),
                judge_b=judge_by_onset(reverse=True))
            self.assertEqual(done["shadow"]["status"], "ok")
            self.assertTrue(done["dual"]["abstain_signal"])
            self.assertTrue(done["completed_from_pending"])
            lines = Path(log).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_no_candidates_and_format_line(self):
        with tempfile.TemporaryDirectory() as td:
            rec = run_shadow(duration_s=20, segments=[],
                             production_at_s=10.0,
                             log_path=str(Path(td) / "s.jsonl"))
            self.assertEqual(rec["shadow"]["status"], "no_candidates")
            self.assertIn("生产定秒 B1 10.0s", format_shadow_line(rec))
            self.assertIn("未记录", format_shadow_line(None))
            self.assertIn("开关关闭", format_shadow_line(
                {"enabled": False, "shadow": {"status": "disabled"}}))


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class TestPipelineWiring(unittest.TestCase):
    def _src(self, td):
        src = Path(td) / "src.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=720x1280:rate=30", "-f", "lavfi",
             "-i", "sine=frequency=440:sample_rate=44100", "-t", "16",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-shortest", str(src)], check=True)
        return src

    def _spec(self, src, out, td, **kw):
        return EditSpec(
            source=str(src), template="humor", duration_s=15,
            title="她等的人来了",
            subtitles=[{"start": 1.0 + i * 2, "end": 2.5 + i * 2,
                        "text": f"第{i}句反差台词"} for i in range(6)],
            highlight_at_s=11.0, highlight_text="就是这句",
            output=str(out), use_hyperframes=False,
            highlight_shadow_log=str(Path(td) / "shadow.jsonl"), **kw)

    def test_render_dual_disagree_falls_back_to_b1(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = self._src(td), Path(td) / "clip.mp4"
            result = render_clip(self._spec(
                src, out, td, shadow_judge_a=judge_by_onset(),
                shadow_judge_b=judge_by_onset(reverse=True)))
            self.assertTrue(out.exists())
            # 双判分歧回退 B1 基线 11.0，决策留痕（转生产新语义）
            self.assertEqual(result["highlight_at_s"], 11.0)
            self.assertEqual(result["highlight_decision"]["method"],
                             "b1_fallback")
            self.assertEqual(result["highlight_decision"]["reason"],
                             "dual_disagreement")
            shadow = result["highlight_shadow"]
            self.assertTrue(shadow["enabled"])
            self.assertEqual(shadow["shadow"]["status"], "ok")
            self.assertTrue(shadow["dual"]["abstain_signal"])
            self.assertTrue(Path(td, "shadow.jsonl").exists())
            # QC 展示差异、永不因影子拦截
            quality = check_clip(str(out), "humor", meta=result)
            self.assertIn("highlight_shadow", quality["checks"])
            self.assertTrue(quality["checks"]["highlight_shadow"]["pass"])
            self.assertIn("高光定秒", quality["checks"]
                          ["highlight_shadow"]["detail"])
            self.assertTrue(quality["checks"]["highlight_shadow"]["warn"])

    def test_render_shadow_off_and_failure_not_blocking(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = self._src(td), Path(td) / "clip.mp4"
            result = render_clip(self._spec(
                src, out, td, highlight_shadow_enabled=False))
            self.assertTrue(out.exists())
            self.assertEqual(result["highlight_shadow"]["shadow"]["status"],
                             "disabled")
            self.assertFalse(Path(td, "shadow.jsonl").exists())
            # judge 全挂也不阻断出片
            def boom(packet, prompt):
                raise RuntimeError("down")
            out2 = Path(td) / "clip2.mp4"
            result2 = render_clip(self._spec(
                src, out2, td, shadow_judge_a=boom, shadow_judge_b=boom))
            self.assertTrue(out2.exists())
            self.assertEqual(result2["highlight_shadow"]["shadow"]["status"],
                             "error")
            self.assertEqual(result2["highlight_at_s"], 11.0)
            self.assertEqual(result2["highlight_decision"]["reason"],
                             "judge_parse_error")

    def test_package_shows_shadow_diff(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "clip.mp4"
            clip.write_bytes(b"x")
            shadow = run_shadow(
                duration_s=72, segments=segs(), category="romantic",
                production_at_s=17.0, clip_id="clip",
                judge_a=judge_by_onset(),
                log_path=str(Path(td) / "s.jsonl"))
            # QC P0：look pending/warnings未处置拒绝打包，此处给已目检证据
            quality = {"pass": True, "resolution": "1080x1920",
                       "duration_s": 20, "size_mb": 5.0, "warnings": [],
                       "look_check": "passed: 抽帧目检清晰细腻（合成测试）"}
            pkg = build_package(
                {"clip": str(clip), "template": "romantic",
                 "highlight_at_s": 17.0, "highlight_text": "B1句",
                 "preflight": {
                     "verdict": "pass", "pass": True,
                     "source_gate": {"verdict": "pass", "pass": True,
                                     "acceptable_for_edit": True,
                                     "failed": [], "warnings": [],
                                     "checks": {}, "metrics": {},
                                     "remediation": []},
                     "burned_prescreen": {"tier": "no_signal",
                                          "score": 0.1, "frames": 12,
                                          "metrics": {},
                                          "detail": "未检出文字信号"},
                     "bgm_fit": {"status": "ran",
                                 "selected": "测试曲",
                                 "selected_track": {"name": "测试曲",
                                                    "title": "测试曲",
                                                    "gate_pass": True},
                                 "tracks": [{"name": "测试曲",
                                             "gate_pass": True}]}},
                 "highlight_shadow": shadow},
                quality, title="标题", caption="文案", tags=["浪漫"],
                out_dir=str(Path(td) / "packages"), date="2026-12-22")
            self.assertEqual(pkg["highlight_shadow"]["shadow"]["status"],
                             "ok")
            md = Path(pkg["package_md"]).read_text(encoding="utf-8")
            self.assertIn("高光定秒：生产定秒 B1 17.0s", md)


class TestShadowSignals(unittest.TestCase):
    """信号口径与盲测对齐：RMS/帧差/laugh_feat/YAMNet 现提取。"""

    def _make_media(self, td, dur=12):
        media = Path(td) / "src.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i",
             f"testsrc2=size=320x568:rate=15:duration={dur}",
             "-f", "lavfi", "-i",
             f"sine=frequency=440:sample_rate=16000:duration={dur}",
             "-c:v", "libx264", "-preset", "ultrafast",
             "-c:a", "aac", "-shortest", str(media)],
            check=True, capture_output=True)
        return media

    def test_extract_signals_blindtest_caliber(self):
        from editing.highlight_shadow import extract_signals
        with tempfile.TemporaryDirectory() as td:
            media = self._make_media(td)
            sig = extract_signals(str(media), start_s=2.0, duration_s=8)
            # RMS 0.5s 中心点：8s -> 约 15 点，首点 0.25
            self.assertGreaterEqual(len(sig["rms"]), 14)
            self.assertEqual(sig["rms"][0][0], 0.25)
            self.assertAlmostEqual(sig["rms"][1][0] - sig["rms"][0][0],
                                   0.5, places=2)
            # laugh_feat 0.25s 步进五列
            self.assertGreater(len(sig["laugh_feat"]), 28)
            self.assertEqual(len(sig["laugh_feat"][0]), 5)
            # frame_diff packet 运动 0.5s 分桶，相对秒
            self.assertTrue(sig["frame_diff"])
            self.assertTrue(all(0 <= t <= 8 for t, _ in sig["frame_diff"]))
            # YAMNet 已接（正弦音无笑声，onset 可为空但不得报错）
            self.assertIsNotNone(sig["extra_laugh_onsets"])
            self.assertNotIn("yamnet", sig["errors"])

    def test_extract_signals_cache_hit(self):
        from editing import highlight_shadow as hs
        with tempfile.TemporaryDirectory() as td:
            media = self._make_media(td)
            cache_dir = Path(td) / "sigcache"
            with mock.patch.object(hs, "SIGNAL_CACHE_DIR", cache_dir):
                sig1 = hs.extract_signals(str(media), 2.0, 8)
                self.assertTrue(list(cache_dir.glob("*.json")))
                # 第二次命中缓存：音频抽取不应再被调用
                with mock.patch.object(
                        hs, "_audio16k",
                        side_effect=AssertionError("cache miss")):
                    sig2 = hs.extract_signals(str(media), 2.0, 8)
                self.assertEqual(sig1["rms"], sig2["rms"])
                # 选段不同不命中
                sig3 = hs.extract_signals(str(media), 0.0, 8)
                self.assertNotEqual(sig1["rms"], sig3["rms"][:len(sig1["rms"])]
                                    if sig3["rms"] else None)

    def test_run_shadow_extracts_from_media(self):
        with tempfile.TemporaryDirectory() as td:
            media = self._make_media(td, dur=72)
            rec = run_shadow(
                duration_s=72, segments=segs(), category="romantic",
                desc="“爱情里第3个道理是真诚”", production_at_s=17.0,
                clip_id="clip1", source=str(media), template="romantic",
                judge_a=judge_by_onset(), media_path=str(media),
                media_start_s=0.0,
                log_path=str(Path(td) / "shadow.jsonl"))
            self.assertEqual(rec["shadow"]["status"], "ok")
            self.assertEqual(rec["signals"]["source"],
                             "extracted_from_media")
            self.assertGreater(rec["signals"]["n_rms"], 100)
            self.assertGreater(rec["signals"]["n_frame_diff"], 100)
            self.assertGreater(rec["signals"]["n_laugh_feat"], 200)
            self.assertEqual(rec["signals"]["errors"], {})

    def test_extract_failure_recorded_not_raised(self):
        with tempfile.TemporaryDirectory() as td:
            rec = run_shadow(
                duration_s=72, segments=segs(), category="romantic",
                desc="“爱情里第3个道理是真诚”", production_at_s=17.0,
                clip_id="clip1", judge_a=judge_by_onset(),
                media_path=str(Path(td) / "missing.mp4"),
                log_path=str(Path(td) / "shadow.jsonl"))
            self.assertEqual(rec["shadow"]["status"], "ok")
            self.assertIn("audio", rec["signals"]["errors"])


if __name__ == "__main__":
    unittest.main()
