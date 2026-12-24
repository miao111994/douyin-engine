"""高光 v4 转生产集成测试（2026-12-24，judge-sync-design 两段式）。

覆盖：highlight-prepare 出 ctx（信号+B1+v4池+双判prompt+指纹）、
构造 ranking -> edit 渲染前定秒驱动 highlight_at_s/BGM 卡点、
回退矩阵（分歧/低置信/弃权/无判读/解析失败/指纹不一致/无候选）、
manual 最高优先、开关关闭纯 B1、影子日志 append 文件锁并发。
构造 ranking 不调真 LLM；渲染用 15s 小样本旧烧录路径。
"""
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from editing.highlight_shadow import append_shadow_log
from editing.pipeline import (EditSpec, build_highlight_context,
                              render_clip, resolve_highlight_decision)


def segs():
    return [{"start": 1.0 + i * 2, "end": 2.5 + i * 2,
             "text": f"第{i}句反差台词哈哈哈！"} for i in range(6)]


def ranking_for(ctx, which, target_onset, confidence=0.9, abstain=False):
    cands = ctx[f"packet_{which}"]["candidates"]
    target = min(cands, key=lambda c: abs(c["onset_s"] - target_onset))
    letters = [target["letter"]] + [c["letter"] for c in cands
                                    if c["letter"] != target["letter"]]
    return {"ranking": letters, "confidence": confidence,
            "abstain": abstain, "top1_reason": "test"}


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class HighlightIntegrationBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        td = Path(cls._td.name)
        cls.src = td / "src.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=720x1280:rate=30", "-f", "lavfi",
             "-i", "sine=frequency=440:sample_rate=44100", "-t", "16",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-shortest", str(cls.src)], check=True)
        cls.bgm = td / "bgm.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "sine=frequency=660:sample_rate=44100", "-t", "20",
             str(cls.bgm)], check=True)
        cls.ctx = build_highlight_context(
            str(cls.src), start_s=0.0, duration_s=15.0, template="humor",
            segments=segs(), title="测试标题", clip_id="clipx")
        cls.td = td

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _spec(self, **kw):
        base = dict(source=str(self.src), template="humor", duration_s=15,
                    title="测试标题", subtitles=segs(),
                    output=str(self.td / "clip.mp4"),
                    use_hyperframes=False, audio_clean_enabled=False,
                    highlight_shadow_log=str(self.td / "shadow.jsonl"))
        base.update(kw)
        return EditSpec(**base)

    def _ranking_file(self, name, payload):
        path = self.td / name
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(json.dumps(payload, ensure_ascii=False),
                            encoding="utf-8")
        return str(path)


class TestPrepare(HighlightIntegrationBase):
    def test_ctx_fields(self):
        ctx = self.ctx
        self.assertEqual(ctx["version"], 1)
        self.assertTrue(ctx["fingerprint"])
        self.assertIsNotNone(ctx["b1"]["at_s"])
        self.assertGreater(ctx["v4"]["pool_size"], 0)
        self.assertTrue(ctx["prompt_a"])
        self.assertTrue(ctx["prompt_b"])
        self.assertNotEqual(ctx["prompt_a"], ctx["prompt_b"])
        self.assertIn("signals", ctx)
        self.assertIsInstance(ctx["peak_times_s"], list)
        self.assertTrue(ctx["sentence_boundaries"])


class TestDecisionMatrix(HighlightIntegrationBase):
    def _far_onset(self):
        b1 = self.ctx["b1"]["at_s"]
        onsets = [c["onset_s"] for c in self.ctx["v4"]["result_pool"]]
        return max(onsets, key=lambda o: abs(o - b1))

    def test_v4_adopted_dual_agree(self):
        target = self._far_onset()
        ra = self._ranking_file("ra.json", ranking_for(self.ctx, "a", target))
        rb = self._ranking_file("rb.json", ranking_for(self.ctx, "b", target))
        spec = self._spec(highlight_context=self.ctx,
                          highlight_ranking_a=ra, highlight_ranking_b=rb,
                          bgm_path=str(self.bgm))
        decision, record, should_log = resolve_highlight_decision(
            spec, clip_id="clipx")
        self.assertEqual(decision["method"], "v4")
        self.assertAlmostEqual(decision["at_s"], target, delta=1.5)
        self.assertEqual(spec.highlight_at_s, decision["at_s"])
        self.assertEqual(spec.bgm_beat_s, decision["at_s"])  # 卡点对齐
        self.assertFalse(decision["low_confidence"])
        self.assertEqual(record["production"]["method"], "v4")
        self.assertTrue(should_log)

    def test_fallback_matrix(self):
        b1 = self.ctx["b1"]["at_s"]
        target = self._far_onset()
        other = min((c["onset_s"] for c in self.ctx["v4"]["result_pool"]),
                    key=lambda o: abs(o - b1))
        cases = []
        # 双判分歧
        cases.append(("dual_disagreement", dict(
            highlight_ranking_a=self._ranking_file(
                "d-a.json", ranking_for(self.ctx, "a", target)),
            highlight_ranking_b=self._ranking_file(
                "d-b.json", ranking_for(self.ctx, "b", other)))))
        # 低置信
        cases.append(("v4_low_confidence", dict(
            highlight_ranking_a=self._ranking_file(
                "low.json", ranking_for(self.ctx, "a", target,
                                        confidence=0.2)))))
        # 弃权
        cases.append(("v4_abstain", dict(
            highlight_ranking_a=self._ranking_file(
                "ab.json", ranking_for(self.ctx, "a", target,
                                       abstain=True)))))
        # 无判读
        cases.append(("no_judge", {}))
        # 解析失败（非法 JSON）
        cases.append(("judge_parse_error", dict(
            highlight_ranking_a=self._ranking_file("bad.json", "{不是json"))))
        # ranking 文件缺失
        cases.append(("judge_parse_error", dict(
            highlight_ranking_a=str(self.td / "missing.json"))))
        for reason, kw in cases:
            with self.subTest(reason=reason, kw=list(kw)):
                spec = self._spec(highlight_context=self.ctx, **kw)
                decision, record, _ = resolve_highlight_decision(
                    spec, clip_id="clipx")
                self.assertEqual(decision["method"], "b1_fallback")
                self.assertEqual(decision["reason"], reason)
                self.assertEqual(decision["at_s"], b1)
                self.assertTrue(decision["low_confidence"])
                self.assertEqual(spec.highlight_at_s, b1)
                self.assertEqual(record["production"]["method"],
                                 "b1_fallback")
                self.assertEqual(record["production"]["fallback_reason"],
                                 reason)

    def test_context_mismatch_fallback(self):
        ctx = dict(self.ctx, fingerprint="0" * 64)
        ra = self._ranking_file(
            "mm.json", ranking_for(self.ctx, "a", self._far_onset()))
        spec = self._spec(highlight_context=ctx, highlight_ranking_a=ra)
        decision, record, _ = resolve_highlight_decision(
            spec, clip_id="clipx")
        self.assertEqual(decision["method"], "b1_fallback")
        self.assertEqual(decision["reason"], "context_mismatch")
        self.assertIsNotNone(decision["at_s"])  # 现算 B1 基线不阻断
        self.assertEqual(record["shadow"]["status"], "context_mismatch")

    def test_no_candidates_fallback(self):
        ctx = json.loads(json.dumps(self.ctx))
        ctx["v4"]["result_pool"] = []
        ctx["v4"]["pool_size"] = 0
        spec = self._spec(highlight_context=ctx)
        decision, _, _ = resolve_highlight_decision(spec, clip_id="clipx")
        self.assertEqual(decision["method"], "b1_fallback")
        self.assertEqual(decision["reason"], "no_candidates")
        self.assertEqual(decision["at_s"], self.ctx["b1"]["at_s"])

    def test_manual_highest_priority(self):
        ra = self._ranking_file(
            "man.json", ranking_for(self.ctx, "a", self._far_onset()))
        spec = self._spec(highlight_context=self.ctx,
                          highlight_ranking_a=ra,
                          highlight_at_s=8.0, highlight_manual=True)
        decision, record, _ = resolve_highlight_decision(
            spec, clip_id="clipx")
        self.assertEqual(decision["method"], "manual")
        self.assertEqual(decision["at_s"], 8.0)
        self.assertEqual(spec.highlight_at_s, 8.0)
        self.assertEqual(record["production"]["method"], "manual")

    def test_switch_off_pure_b1(self):
        ra = self._ranking_file(
            "off.json", ranking_for(self.ctx, "a", self._far_onset()))
        spec = self._spec(highlight_context=self.ctx,
                          highlight_ranking_a=ra,
                          highlight_v4_enabled=False)
        decision, record, should_log = resolve_highlight_decision(
            spec, clip_id="clipx")
        self.assertEqual(decision["method"], "b1_fallback")
        self.assertEqual(decision["reason"], "v4_disabled")
        self.assertEqual(decision["at_s"], self.ctx["b1"]["at_s"])
        self.assertEqual(record["shadow"]["status"], "disabled")
        self.assertFalse(should_log)


class TestRenderEndToEnd(HighlightIntegrationBase):
    def test_render_v4_decision_drives_clip(self):
        b1 = self.ctx["b1"]["at_s"]
        onsets = [c["onset_s"] for c in self.ctx["v4"]["result_pool"]]
        target = max(onsets, key=lambda o: abs(o - b1))
        ra = self._ranking_file("e-a.json",
                                ranking_for(self.ctx, "a", target))
        rb = self._ranking_file("e-b.json",
                                ranking_for(self.ctx, "b", target))
        out = self.td / "clip-v4.mp4"
        result = render_clip(self._spec(
            output=str(out), highlight_context=self.ctx,
            highlight_ranking_a=ra, highlight_ranking_b=rb,
            bgm_path=str(self.bgm)))
        self.assertTrue(out.exists())
        decision = result["highlight_decision"]
        self.assertEqual(decision["method"], "v4")
        self.assertEqual(result["highlight_at_s"], decision["at_s"])
        self.assertEqual(result["bgm_beat_s"], decision["at_s"])
        self.assertEqual(
            result["highlight_shadow"]["production"]["method"], "v4")
        log_lines = (self.td / "shadow.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        last = json.loads(log_lines[-1])
        self.assertEqual(last["production"]["method"], "v4")

    def test_render_no_judge_fallback_not_blocking(self):
        out = self.td / "clip-fallback.mp4"
        result = render_clip(self._spec(
            output=str(out), highlight_context=self.ctx))
        self.assertTrue(out.exists())
        decision = result["highlight_decision"]
        self.assertEqual(decision["method"], "b1_fallback")
        self.assertEqual(decision["reason"], "no_judge")
        self.assertEqual(result["highlight_at_s"], self.ctx["b1"]["at_s"])


class TestAppendLogLock(unittest.TestCase):
    def test_concurrent_append_no_corrupt_lines(self):
        with tempfile.TemporaryDirectory() as td:
            log = str(Path(td) / "s.jsonl")

            def worker(n):
                for i in range(10):
                    append_shadow_log({"clip_id": f"c{n}", "i": i}, log)

            threads = [threading.Thread(target=worker, args=(n,))
                       for n in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            lines = Path(log).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 80)
            for line in lines:  # 每行都是完整 JSON，无交错写坏
                json.loads(line)


if __name__ == "__main__":
    unittest.main()
