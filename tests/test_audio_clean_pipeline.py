"""源背景音清除接 pipeline 默认（GTCRN+谱门控）+ 立体声48kHz 测试。

2026-12-23 用户硬规矩：叠 BGM 前源背景音清除干净只留人声；
v3 单声道 96kHz 丢 BGM 立体声，pipeline 默认须立体声 48kHz。
"""
import json
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

import cli
from editing.audio_clean import _rms_db, normalize_segments, spectral_gate
from editing.pipeline import EditSpec, render_clip

ENGINE = Path(__file__).resolve().parent.parent


def _write_wav(path, samples, sample_rate=48000):
    pcm = np.clip(samples, -1, 1)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(2 if pcm.ndim == 2 else 1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())


def _probe_audio(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels,channel_layout",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def _decode_stereo(path):
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2",
         "-ar", "48000", "-f", "f32le", "-"],
        capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2)


class TestSpectralGate(unittest.TestCase):
    def test_gap_noise_suppressed_speech_kept(self):
        sr = 16000
        t = np.arange(sr * 4) / sr
        rng = np.random.default_rng(2)
        x = (rng.normal(0, 0.08, len(t))
             + 0.25 * np.sin(2 * np.pi * 220 * t) * (t < 2)).astype(np.float32)
        y, ev = spectral_gate(x, speech_segments=[{"start": 0, "end": 2}])
        self.assertLess(_rms_db(y[sr * 2:]), _rms_db(x[sr * 2:]) - 15)
        self.assertGreater(_rms_db(y[:sr * 2]), _rms_db(x[:sr * 2]) - 4)
        self.assertLess(float(np.max(np.abs(y))), 1.0)  # 无边缘爆音
        self.assertEqual(ev["alpha"], 2.0)
        self.assertEqual(ev["floor"], 0.05)

    def test_no_subtitles_vad(self):
        sr = 16000
        t = np.arange(sr * 4) / sr
        rng = np.random.default_rng(2)
        x = (rng.normal(0, 0.08, len(t))
             + 0.25 * np.sin(2 * np.pi * 220 * t) * (t < 2)).astype(np.float32)
        y, ev = spectral_gate(x)
        self.assertGreater(ev["speech_frames"], 0)
        self.assertLess(_rms_db(y[sr * 2:]), _rms_db(x[sr * 2:]) - 15)


    def test_normalize_segments_accepts_tuples(self):
        # clean_source_audio 先规范化成 tuple 再传 spectral_gate，
        # 二次规范化不许把分句丢掉（字幕口径曾因此失效）
        self.assertEqual(
            normalize_segments([(0.5, 2.0), {"start": 3, "end": 4}], 10),
            [(0.5, 2.0), (3.0, 4.0)])


class TestDefaultsAndSwitch(unittest.TestCase):
    def test_spec_default_enabled(self):
        self.assertTrue(EditSpec(source=__file__).audio_clean_enabled)

    def test_cli_default_and_switch_off(self):
        cfg = cli.load_config()
        self.assertTrue(cfg["audio_clean"]["enabled"])
        self.assertEqual(cfg["audio_clean"]["output_sample_rate"], 48000)
        self.assertEqual(cfg["audio_clean"]["output_channels"], 2)
        for argv, expected in (
                (["edit", "x.mp4", "--bgm", "b.wav"], True),
                (["edit", "x.mp4", "--bgm", "b.wav",
                  "--no-audio-clean"], False)):
            args = cli.build_parser().parse_args(argv)
            spec = cli.edit_spec_from_args(args, cfg, [])
            self.assertEqual(spec.audio_clean_enabled, expected)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class TestRenderAudioClean(unittest.TestCase):
    def _fixtures(self, td):
        sr = 48000
        t = np.arange(sr * 16) / sr
        rng = np.random.default_rng(3)
        # 源：人声样 220Hz 两段 + 持续舞台音乐 440Hz + 底噪
        voice = 0.30 * np.sin(2 * np.pi * 220 * t) * (
            ((t >= 0.5) & (t < 5)) | ((t >= 10) & (t < 15)))
        stage = 0.12 * np.sin(2 * np.pi * 440 * t) \
            + rng.normal(0, 0.03, len(t))
        src_wav = Path(td) / "src.wav"
        _write_wav(src_wav, np.stack([voice + stage] * 2, axis=1))
        src = Path(td) / "src.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=30",
             "-i", str(src_wav), "-t", "16",
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-ac", "2", "-ar", "48000", str(src)],
            check=True)
        # BGM 立体声：左 660 / 右 880，验不丢立体声
        bgm = Path(td) / "bgm.wav"
        _write_wav(bgm, np.stack([
            0.25 * np.sin(2 * np.pi * 660 * t),
            0.25 * np.sin(2 * np.pi * 880 * t)], axis=1))
        return src, bgm

    def _spec(self, td, src, bgm, out, **kw):
        return EditSpec(
            source=str(src), template="humor", duration_s=15,
            title="测试", bgm_path=str(bgm), bgm_volume=0.30,
            subtitles=[{"start": 0.5, "end": 5.0, "text": "第一句"},
                       {"start": 10.0, "end": 15.0, "text": "第二句"}],
            use_hyperframes=False, highlight_shadow_enabled=False,
            audio_clean_cache_dir=str(Path(td) / "cache"),
            output=str(out), **kw)

    def test_render_cleans_source_and_stereo_48k(self):
        with tempfile.TemporaryDirectory() as td:
            src, bgm = self._fixtures(td)
            out = Path(td) / "clip.mp4"
            result = render_clip(self._spec(td, src, bgm, out))
            clean = result["audio_clean"]
            self.assertTrue(clean["enabled"])
            self.assertEqual(clean["method"], "gtcrn+spectral_gate")
            self.assertLess(clean["rms_db_clean"], clean["rms_db_source"])
            audio = _probe_audio(out)
            self.assertEqual(int(audio["sample_rate"]), 48000)
            self.assertEqual(int(audio["channels"]), 2)
            stereo = _decode_stereo(out)
            # BGM 左右不同频：两声道不应相同（单声道化会完全一致）
            self.assertGreater(
                float(np.sqrt(np.mean(np.square(
                    stereo[:, 0] - stereo[:, 1])))), 0.01)
            # 缓存：同参数再渲命中，不重算清理
            out2 = Path(td) / "clip2.mp4"
            result2 = render_clip(self._spec(td, src, bgm, out2))
            self.assertTrue(result2["audio_clean"]["cache_hit"])

    def test_switch_off_still_stereo_48k(self):
        with tempfile.TemporaryDirectory() as td:
            src, bgm = self._fixtures(td)
            out = Path(td) / "clip.mp4"
            result = render_clip(self._spec(
                td, src, bgm, out, audio_clean_enabled=False))
            self.assertFalse(result["audio_clean"]["enabled"])
            audio = _probe_audio(out)
            self.assertEqual(int(audio["sample_rate"]), 48000)
            self.assertEqual(int(audio["channels"]), 2)

    def test_remux_cleans_and_stereo_48k(self):
        with tempfile.TemporaryDirectory() as td:
            src, bgm = self._fixtures(td)
            out = Path(td) / "clip.mp4"
            render_clip(self._spec(td, src, bgm, out,
                                   audio_clean_enabled=False))
            meta = {"source": str(src), "start_s": 0.0, "duration_s": 15,
                    "subtitle_track": [
                        {"start": 0.5, "end": 5.0, "text": "第一句"},
                        {"start": 10.0, "end": 15.0, "text": "第二句"}]}
            evidence = {}
            remuxed = Path(td) / "remuxed.mp4"
            cli.remix_audio(str(out), meta, str(remuxed), str(bgm),
                            0.0, 0.30, evidence_out=evidence)
            self.assertTrue(evidence["enabled"])
            self.assertEqual(evidence["method"], "gtcrn+spectral_gate")
            audio = _probe_audio(remuxed)
            self.assertEqual(int(audio["sample_rate"]), 48000)
            self.assertEqual(int(audio["channels"]), 2)


if __name__ == "__main__":
    unittest.main()
