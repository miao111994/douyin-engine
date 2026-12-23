import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from quality.source_gate import (check_source, crop_geometry,
                                 evaluate_source, normalized_bpp,
                                 required_bpp)

ENGINE_DIR = Path(__file__).resolve().parent.parent


class TestSourceGateThresholds(unittest.TestCase):
    def test_lesson_case_rejected(self):
        """教训负例：1920x1080/2.64Mbps/30fps 裁608放大1.78x 必糊。"""
        r = evaluate_source(1920, 1080, bitrate_bps=2_640_000, fps=30,
                            codec="h264", clarity_median=300,
                            clarity_segment_min=250)
        self.assertEqual(r["verdict"], "reject")
        self.assertFalse(r["acceptable_for_edit"])
        self.assertIn("bitrate_bpp", r["failed"])
        self.assertEqual(r["metrics"]["crop_w"], 608)  # 607.5 取整
        self.assertAlmostEqual(r["metrics"]["upscale"], 1.78, places=2)
        self.assertAlmostEqual(r["metrics"]["bpp_h264eq"], 0.0425, places=3)
        # 清晰度再高也救不了码率 FAIL（单帧锐≠整段不糊）
        self.assertTrue(r["checks"]["crop_clarity"]["pass"])

    def test_high_bitrate_landscape_passes(self):
        """同为1080p横屏，5.73Mbps（素材池实测高码率源）码率干净过；
        裁切宽608仍警告，故整体条件放行而非干净过。"""
        r = evaluate_source(1920, 1080, bitrate_bps=5_730_000, fps=30,
                            clarity_median=500, clarity_segment_min=400)
        self.assertEqual(r["verdict"], "conditional")
        self.assertTrue(r["acceptable_for_edit"])
        self.assertEqual(r["warnings"], ["crop_resolution"])
        self.assertFalse(r["checks"]["bitrate_bpp"]["warn"])

    def test_1440p_landscape_clean_pass(self):
        r = evaluate_source(2560, 1440, bitrate_bps=10_000_000, fps=30,
                            clarity_median=500, clarity_segment_min=400)
        self.assertEqual(r["verdict"], "pass")
        self.assertTrue(r["pass"])
        self.assertEqual(r["metrics"]["crop_w"], 810)

    def test_720p_landscape_rejected_on_resolution(self):
        r = evaluate_source(1280, 720, bitrate_bps=8_000_000, fps=30,
                            clarity_median=800, clarity_segment_min=700)
        self.assertEqual(r["verdict"], "reject")
        self.assertIn("crop_resolution", r["failed"])
        self.assertEqual(r["metrics"]["crop_w"], 405)

    def test_vertical_native_low_bitrate_not_killed_by_bitrate_alone(self):
        """抖音竖屏原生1.32Mbps落警告带，清晰度实测好则条件放行；
        0.91Mbps低于FAIL线则淘汰。"""
        warn = evaluate_source(1080, 1920, bitrate_bps=1_320_000, fps=30,
                               clarity_median=500, clarity_segment_min=400)
        self.assertEqual(warn["verdict"], "conditional")
        self.assertEqual(warn["warnings"], ["bitrate_bpp"])
        fail = evaluate_source(1080, 1920, bitrate_bps=910_000, fps=30,
                               clarity_median=500, clarity_segment_min=400)
        self.assertEqual(fail["verdict"], "reject")
        self.assertIn("bitrate_bpp", fail["failed"])

    def test_double_warn_under_magnification_rejected(self):
        """放大>1.5x 且码率/清晰度双警告：无干净证据，淘汰。
        4.74Mbps/60fps 横屏（素材池最高码率虎牙源）码率仅警告，
        清晰度也警告时不得条件放行；清晰度干净过则可条件放行。"""
        both = evaluate_source(1920, 1080, bitrate_bps=4_740_000, fps=60,
                               clarity_median=150, clarity_segment_min=120)
        self.assertEqual(both["verdict"], "reject")
        self.assertIn("upscale_compensation", both["failed"])
        rescued = evaluate_source(1920, 1080, bitrate_bps=4_740_000, fps=60,
                                  clarity_median=500,
                                  clarity_segment_min=400)
        self.assertEqual(rescued["verdict"], "conditional")

    def test_unmeasured_clarity_never_clean_pass(self):
        r = evaluate_source(1080, 1920, bitrate_bps=4_000_000, fps=30)
        self.assertEqual(r["verdict"], "conditional")
        self.assertIn("crop_clarity", r["warnings"])

    def test_clarity_fail_and_segment_fail(self):
        blur = evaluate_source(1080, 1920, bitrate_bps=4_000_000, fps=30,
                               clarity_median=80, clarity_segment_min=70)
        self.assertEqual(blur["verdict"], "reject")
        self.assertIn("crop_clarity", blur["failed"])
        # 中位过但一段糊（前段不稳）同样淘汰
        seg = evaluate_source(1080, 1920, bitrate_bps=4_000_000, fps=30,
                              clarity_median=400, clarity_segment_min=50)
        self.assertEqual(seg["verdict"], "reject")
        # 氛围柔焦带（对标114-155）只警告不误杀
        mood = evaluate_source(1080, 1920, bitrate_bps=4_000_000, fps=30,
                               clarity_median=140, clarity_segment_min=120)
        self.assertEqual(mood["verdict"], "conditional")

    def test_crop_bottom_ratio_costs_resolution(self):
        """裁底部字幕带10%：1080p横屏裁切宽608→547，放大1.78→1.97x，
        码率要求同步抬高。"""
        geo = crop_geometry(1920, 1080, crop_bottom_ratio=0.10)
        self.assertEqual(geo["crop_w"], 547)
        self.assertAlmostEqual(geo["upscale"], 1.98, places=2)
        plain = evaluate_source(1920, 1080, bitrate_bps=3_400_000, fps=30,
                                clarity_median=500, clarity_segment_min=400)
        cropped = evaluate_source(1920, 1080, bitrate_bps=3_400_000, fps=30,
                                  clarity_median=500,
                                  clarity_segment_min=400,
                                  crop_bottom_ratio=0.10)
        self.assertNotIn("bitrate_bpp", plain["failed"])
        self.assertIn("bitrate_bpp", cropped["failed"])

    def test_codec_and_fps_normalization(self):
        # HEVC 同码率折 H.264 等效更高
        self.assertGreater(
            normalized_bpp(2_000_000, 1080, 1920, 30, "hevc"),
            normalized_bpp(2_000_000, 1080, 1920, 30, "h264"))
        # 60fps 不按线性腰斩（sqrt折算）
        bpp30 = normalized_bpp(2_000_000, 1920, 1080, 30)
        bpp60 = normalized_bpp(2_000_000, 1920, 1080, 60)
        self.assertAlmostEqual(bpp60, bpp30 / 2 ** 0.5, places=6)
        # 要求线随放大平方涨
        self.assertAlmostEqual(required_bpp(2.0)[0],
                               4 * required_bpp(1.0)[0], places=9)

    def test_missing_evidence_and_truncated_file_fail_closed(self):
        no_br = evaluate_source(1920, 1080, bitrate_bps=None, fps=30,
                                clarity_median=500, clarity_segment_min=400)
        self.assertEqual(no_br["verdict"], "reject")
        truncated = evaluate_source(
            1080, 1920, bitrate_bps=22_625, fps=30, clarity_median=500,
            clarity_segment_min=400, bitrate_mismatch_ratio=113.0)
        self.assertEqual(truncated["verdict"], "reject")
        self.assertIn("bitrate_integrity", truncated["failed"])

    def test_low_fps_rejected(self):
        r = evaluate_source(1080, 1920, bitrate_bps=4_000_000, fps=15,
                            clarity_median=500, clarity_segment_min=400)
        self.assertEqual(r["verdict"], "reject")
        self.assertIn("fps", r["failed"])


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class TestCheckSourceIntegration(unittest.TestCase):
    def _make(self, td, name, vf, bitrate):
        src = Path(td) / name
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=1920x1080:rate=30", "-t", "4",
             "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast",
             "-b:v", bitrate, "-pix_fmt", "yuv420p", str(src)],
            check=True)
        return src

    def test_lesson_like_synthetic_rejected_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            src = self._make(td, "lesson.mp4", "null", "2640k")
            r = check_source(src, duration_s=4)
            self.assertEqual(r["verdict"], "reject", r)
            self.assertIn("bitrate_bpp", r["failed"])
            self.assertGreater(r["metrics"]["clarity_frames"], 0)
            out = subprocess.run(
                [sys.executable, "cli.py", "source-quality", str(src),
                 "--duration", "4"], cwd=ENGINE_DIR,
                capture_output=True, text=True, timeout=120)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(json.loads(out.stdout)["verdict"], "reject")

    def test_corrupt_source_rejected_not_crash(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "empty.mp4"
            bad.write_bytes(b"")
            r = check_source(bad)
            self.assertEqual(r["verdict"], "reject")
            self.assertIn("probe", r["failed"])

    def test_blurred_source_clarity_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            src = self._make(td, "blur.mp4", "scale=320:180,scale=1920:1080", "8000k")
            r = check_source(src, duration_s=4)
            self.assertEqual(r["verdict"], "reject", r)
            self.assertIn("crop_clarity", r["failed"])


if __name__ == "__main__":
    unittest.main()
