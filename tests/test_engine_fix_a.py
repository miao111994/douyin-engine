"""效率修复A：证据/QC与渲染解耦 + 音频增量 remux。

798 主包三轮全量渲染的教训：补 checked 证据、改 bgm_beat 标注
只应重跑 QC；改 BGM 起点/音量只应重混音轨（视频流 copy）。
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cli


def _parse(argv):
    return cli.build_parser().parse_args(argv)


class TestEvidenceDecoupledFromRender(unittest.TestCase):
    def test_quality_args_merge_evidence_and_annotations(self):
        args = _parse([
            "quality", "clip.mp4", "--meta", "m.json",
            "--ai-watermark-checked", "--decorative-border-checked",
            "--hook-type", "悬念画面+疑问句", "--bgm-beat", "18.0",
            "--highlight-at", "18.0", "--internal-iterations", "4",
            "--look-checked", "--look-detail", "抽帧无色块"])
        meta = {"template": "humor", "bgm_beat_s": 20.34,
                "bgm_mood_match": "旧判定", "internal_iterations": 3}
        merged = cli.meta_from_args(args, meta)
        self.assertTrue(merged["ai_watermark_checked"])
        self.assertTrue(merged["decorative_border_checked"])
        self.assertEqual(merged["hook_type"], "悬念画面+疑问句")
        self.assertEqual(merged["bgm_beat_s"], 18.0)
        self.assertEqual(merged["highlight_at_s"], 18.0)
        self.assertEqual(merged["internal_iterations"], 4)
        self.assertTrue(merged["look_checked"])
        # 未显式给的不清掉
        self.assertEqual(merged["bgm_mood_match"], "旧判定")

    def test_package_overrides_annotations_too(self):
        args = _parse(["package", "c.mp4", "--title", "t",
                       "--bgm-beat", "18.0", "--hook-type", "引号原话点题"])
        merged = cli.package_meta_from_args(args, {"bgm_beat_s": 20.34})
        self.assertEqual(merged["bgm_beat_s"], 18.0)
        self.assertEqual(merged["hook_type"], "引号原话点题")

    def test_enrich_edit_meta_adds_remux_fields(self):
        args = _parse(["edit", "s.mp4", "--bgm", "b.mp3",
                       "--bgm-start", "3.05", "--bgm-volume", "0.2"])
        meta = cli.enrich_edit_meta({"clip": "c.mp4"}, args)
        self.assertEqual(meta["bgm_start_s"], 3.05)
        self.assertEqual(meta["bgm_volume"], 0.2)


class TestPlanAudioRemux(unittest.TestCase):
    META = {"bgm_path": "b.mp3", "bgm_start_s": 3.05, "bgm_volume": 0.16}

    def test_no_audio_change_is_annotation_only(self):
        self.assertFalse(cli.plan_audio_remux(self.META)["remix"])

    def test_same_values_no_remix(self):
        plan = cli.plan_audio_remux(self.META, bgm_start=3.05,
                                    bgm_volume=0.16)
        self.assertFalse(plan["remix"])

    def test_start_change_remixes(self):
        plan = cli.plan_audio_remux(self.META, bgm_start=5.0)
        self.assertTrue(plan["remix"])
        self.assertEqual(plan["changes"]["bgm_start_s"],
                         {"old": 3.05, "new": 5.0})

    def test_old_meta_missing_values_remixes_not_guess(self):
        plan = cli.plan_audio_remux({}, bgm_start=3.05)
        self.assertTrue(plan["remix"])


@unittest.skipUnless(shutil.which("ffmpeg"), "需要 ffmpeg")
class TestRemuxAudioIntegration(unittest.TestCase):
    def _make(self, path, vf, af, dur=2):
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", vf, "-f", "lavfi", "-i", af,
             "-t", str(dur), "-c:v", "libx264", "-preset", "ultrafast",
             "-c:a", "aac", "-shortest", str(path)],
            check=True, capture_output=True, text=True)

    def _video_stream(self, path):
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height,nb_frames",
             "-of", "json", str(path)],
            check=True, capture_output=True, text=True)
        return json.loads(out.stdout)["streams"][0]

    def test_remix_copies_video_and_annotation_only_skips_ffmpeg(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src, clip, bgm = td / "src.mp4", td / "clip.mp4", td / "bgm.mp3"
            self._make(src, "testsrc=size=720x1280:rate=30",
                       "sine=frequency=440:sample_rate=44100")
            self._make(clip, "testsrc=size=720x1280:rate=30",
                       "sine=frequency=440:sample_rate=44100")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                 "-i", "sine=frequency=880:sample_rate=44100",
                 "-t", "4", str(bgm)],
                check=True, capture_output=True, text=True)
            meta = {"template": "humor", "source": str(src), "start_s": 0,
                    "duration_s": 2, "clip": str(clip),
                    "bgm_path": str(bgm), "bgm_start_s": 0.0,
                    "bgm_volume": 0.16, "bgm_beat_s": 20.34}
            meta_path = td / "clip.meta.json"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            before = self._video_stream(clip)
            clip_bytes = clip.read_bytes()

            # 只改标注：不跑 ffmpeg，文件字节不变，meta 更新
            args = _parse(["remux-audio", str(clip), "--meta",
                           str(meta_path), "--bgm-beat", "18.0"])
            plan = cli.plan_audio_remux(meta, bgm=args.bgm,
                                        bgm_start=args.bgm_start,
                                        bgm_volume=args.bgm_volume)
            self.assertFalse(plan["remix"])
            self.assertEqual(clip.read_bytes(), clip_bytes)

            # 改 BGM 起点：重混音轨，视频流参数不变（copy）
            out = td / "out.mp4"
            cli.remix_audio(str(clip), meta, str(out),
                            str(bgm), 1.0, 0.2)
            self.assertTrue(out.exists() and out.stat().st_size > 0)
            after = self._video_stream(out)
            self.assertEqual(after["codec_name"], before["codec_name"])
            self.assertEqual(after["width"], before["width"])
            self.assertEqual(after["height"], before["height"])


if __name__ == "__main__":
    unittest.main()
