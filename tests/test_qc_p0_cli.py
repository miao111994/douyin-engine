"""QC P0 编排修复：CLI 证据注入 / 前置门参数 / 影子 judge 注入路径。"""
import json
import tempfile
import unittest
from pathlib import Path

import cli
from editing.highlight_shadow import (judge_from_ranking_file,
                                      latest_shadow_record,
                                      pending_shadow_record, run_shadow)


def _parse(argv):
    return cli.build_parser().parse_args(argv)


class TestCliEvidenceInjection(unittest.TestCase):
    def test_edit_evidence_args_into_spec(self):
        args = _parse([
            "edit", "src.mp4", "--template", "humor", "--duration", "20",
            "--title", "她笑了", "--tags", "浪漫,反差",
            "--source-identifier-checked", "--subtitle-sync-checked",
            "--decorative-border-checked", "--bgm-single-track-checked",
            "--ai-watermark-checked", "--internal-iterations", "3",
            "--title-variant", "她笑了", "--title-variant", "嘴上说不热",
            "--title-variant", "他等的人来了",
            "--title-variant-style", "白字描边",
            "--title-variant-style", "青蓝反差",
            "--subtitle-text", "我都不好意思", "--bgm-mood-match", "抒情垫底",
            "--pinned-comment", "你们怎么看", "--preflight",
            "--bgm-profile", "p.json", "--bgm-candidate", "Every Hour=bgm.mp3"])
        cfg = {"packaging": {"hyperframes_enabled": True},
               "highlight_shadow": {"enabled": True}}
        pf = {"verdict": "conditional"}
        spec = cli.edit_spec_from_args(args, cfg, [], preflight=pf)
        self.assertTrue(spec.source_identifier_checked)
        self.assertTrue(spec.subtitle_sync_checked)
        self.assertTrue(spec.decorative_border_checked)
        self.assertTrue(spec.bgm_single_track_checked)
        self.assertTrue(spec.ai_watermark_checked)
        self.assertEqual(spec.internal_iterations, 3)
        self.assertEqual(len(spec.title_variants), 3)
        self.assertEqual(len(spec.title_variant_styles), 2)
        self.assertEqual(spec.tags, ["浪漫", "反差"])
        self.assertEqual(spec.subtitle_text, "我都不好意思")
        self.assertEqual(spec.bgm_mood_match, "抒情垫底")
        self.assertEqual(spec.pinned_comment, "你们怎么看")
        self.assertEqual(spec.preflight, pf)
        self.assertTrue(args.preflight)
        self.assertEqual(cli._bgm_candidates(args.bgm_candidate),
                         {"Every Hour": "bgm.mp3"})

    def test_package_meta_merge_look_and_disposition(self):
        args = _parse([
            "package", "clip.mp4", "--title", "她笑了",
            "--subtitle-sync-checked", "--look-checked",
            "--look-detail", "抽帧清晰、封面成立、字幕对嘴",
            "--look-by", "agent", "--look-frame", "f1.jpg",
            "--warning-disposition", "subtitle_contrast=抽帧目检对比足够",
            "--warning-disposition", "highlight_shadow=已补判"])
        meta = {"internal_iterations": 3, "bgm_mood_match": "旧判定",
                "warnings_disposition": {"color_cast": "偏色在容忍内"}}
        merged = cli.package_meta_from_args(args, meta)
        self.assertTrue(merged["subtitle_sync_checked"])
        # 未显式给的证据不许清掉 meta 已有值
        self.assertEqual(merged["internal_iterations"], 3)
        self.assertEqual(merged["bgm_mood_match"], "旧判定")
        self.assertTrue(merged["look_checked"])
        self.assertIn("封面成立", merged["look_check_detail"])
        self.assertEqual(merged["look_frames"], ["f1.jpg"])
        self.assertEqual(set(merged["warnings_disposition"]),
                         {"color_cast", "subtitle_contrast",
                          "highlight_shadow"})

    def test_bad_disposition_format_rejected(self):
        args = _parse(["package", "c.mp4", "--title", "t",
                       "--warning-disposition", "no-equals"])
        with self.assertRaises(ValueError):
            cli.package_meta_from_args(args, {})


class TestShadowJudgeCliPath(unittest.TestCase):
    def _pending(self, td):
        log = str(Path(td) / "shadow.jsonl")
        segs = [{"start": 1.0 + i * 3, "end": 2.5 + i * 3,
                 "text": f"第{i}句台词内容啊"} for i in range(6)]
        rec = run_shadow(duration_s=20, segments=segs, category="humor",
                         production_at_s=10.0, clip_id="clip1",
                         log_path=log)
        self.assertEqual(rec["shadow"]["status"], "pending_judge")
        return log

    def test_pending_prompt_and_ranking_file_complete(self):
        with tempfile.TemporaryDirectory() as td:
            log = self._pending(td)
            pend = pending_shadow_record(log, "clip1")
            self.assertIsNotNone(pend)
            self.assertIn("prompt", pend["_pending"])
            letters = pend["_pending"]["mapping_letters"]
            ranking = {"ranking": list(letters), "abstain": False,
                       "confidence": 0.8}
            rpath = Path(td) / "ranking-a.json"
            rpath.write_text(json.dumps(ranking), encoding="utf-8")
            from editing.highlight_shadow import complete_pending_shadow
            done = complete_pending_shadow(
                log_path=log, clip_id="clip1",
                judge_a=judge_from_ranking_file(str(rpath)))
            self.assertEqual(done["shadow"]["status"], "ok")
            # 打包自动附最新补判：latest 覆盖 pending
            latest = latest_shadow_record(log, "clip1")
            self.assertEqual(latest["shadow"]["status"], "ok")
            self.assertNotIn("_pending", latest)

    def test_empty_ranking_file_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.json"
            p.write_text("  ", encoding="utf-8")
            with self.assertRaises(ValueError):
                judge_from_ranking_file(str(p))


if __name__ == "__main__":
    unittest.main()
