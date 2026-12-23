"""烧录预筛测试：合成帧标定分档语义（suspect 只强制目检不判死，
no_signal 不等于干净），真实标注样本实测见
hidden_files/burned-prescreen-2105.md。"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from quality.burned_prescreen import (evaluate_prescreen, frame_features,
                                      glyph_mask, prescreen_source)
from quality.source_gate import check_source

H, W = 640, 360


def clean_frame(seed=0):
    """低饱和平滑场景：渐变 + 柔和色块，无锐边高饱和填充。"""
    y, x = np.mgrid[0:H, 0:W]
    f = np.stack([90 + 40 * x / W, 100 + 30 * y / H,
                  110 + 20 * (x + y) / (W + H)], axis=2)
    f[200:420, 90:270] += [25, 18, 10]  # 主体色块（低饱和、软边近似）
    return f + seed


def burned_frame():
    """深色场景 + 底部黄字幕行 + 顶部白标题行（字形块阵列）。"""
    f = np.full((H, W, 3), 45.0)
    f[150:430, 70:290] = [95, 80, 75]           # 主体
    for row_y in (505, 545):                    # 字幕两行
        for x in range(35, 320, 26):
            f[row_y:row_y + 20, x:x + 15] = [245, 215, 40]
    for x in range(55, 300, 34):                # 标题一行
        f[45:75, x:x + 22] = [250, 250, 250]
    return f


def colorful_blob_frame():
    """大块高饱和色块（KTV 灯光类）：填充不贴边、游程少。"""
    f = np.full((H, W, 3), 60.0)
    f[180:460, 60:300] = [230, 30, 60]
    f[80:170, 40:180] = [30, 200, 220]
    return f


class TestPrescreenTiers(unittest.TestCase):
    def test_burned_subtitle_and_title_suspect(self):
        r = evaluate_prescreen([burned_frame() for _ in range(8)])
        self.assertEqual(r["tier"], "suspect", r)
        self.assertGreaterEqual(r["score"], 0.75)
        self.assertEqual(r["metrics"]["hit_rate"], 1.0)
        self.assertIn(r["metrics"]["worst_zone"], ("top", "low"))

    def test_clean_scene_no_signal_not_clean_proof(self):
        r = evaluate_prescreen([clean_frame(i) for i in range(8)])
        self.assertEqual(r["tier"], "no_signal", r)
        self.assertIn("不等于干净", r["detail"])

    def test_colorful_blob_weaker_than_burned_text(self):
        """锐边大色块形似图形叠加层，预筛误报 suspect 可接受
        （只强制目检）；但 runs 信号须明显弱于真文字行，
        score 不得高过烧录字幕样本。"""
        blob = evaluate_prescreen(
            [colorful_blob_frame() for _ in range(8)])
        burned = evaluate_prescreen([burned_frame() for _ in range(8)])
        self.assertLess(blob["metrics"]["score_parts"]["runs"], 1.0, blob)
        self.assertLess(blob["score"], burned["score"], (blob, burned))

    def test_intermittent_sticker_hit_rate_visible(self):
        """贴纸半数帧出现：hit_rate 须如实报 0.5，不被中位掩盖。"""
        frames = [burned_frame() if i % 2 == 0 else clean_frame(i)
                  for i in range(8)]
        r = evaluate_prescreen(frames)
        self.assertEqual(r["metrics"]["hit_rate"], 0.5, r)
        self.assertIn(r["tier"], ("watch", "suspect"), r)

    def test_too_few_frames_unmeasurable(self):
        r = evaluate_prescreen([burned_frame() for _ in range(3)])
        self.assertEqual(r["tier"], "unmeasurable")
        self.assertIsNone(r["score"])

    def test_glyph_mask_excludes_blob_interior(self):
        mask = glyph_mask(colorful_blob_frame())
        self.assertFalse(mask[320, 180])       # 色块内部不算字形
        self.assertTrue(glyph_mask(burned_frame())[505, 40])  # 字幕块上缘贴边
        self.assertFalse(glyph_mask(burned_frame())[515, 42])  # 字形块内部

    def test_frame_features_zones(self):
        feat = frame_features(burned_frame())
        self.assertGreater(feat["zones"]["low"], 0.006)
        self.assertGreater(feat["band"], 0.03)
        self.assertGreater(feat["runs_per_row"], 4.0)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class TestPrescreenIntegration(unittest.TestCase):
    def _make(self, td, name, frame_fn):
        src = Path(td) / name
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "10",
             "-i", "-", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "18", "-pix_fmt", "yuv420p", str(src)],
            stdin=subprocess.PIPE)
        for i in range(30):
            proc.stdin.write(
                np.clip(frame_fn(i), 0, 255).astype(np.uint8).tobytes())
        proc.stdin.close()
        proc.wait(timeout=120)
        self.assertEqual(proc.returncode, 0)
        return src

    def test_video_suspect_vs_clean_and_source_gate_wiring(self):
        with tempfile.TemporaryDirectory() as td:
            burned = self._make(td, "burned.mp4",
                                lambda i: burned_frame())
            clean = self._make(td, "clean.mp4", clean_frame)
            self.assertEqual(prescreen_source(burned)["tier"], "suspect")
            self.assertEqual(prescreen_source(clean)["tier"], "no_signal")
            # 接入源门：suspect 只加警告降条件放行，永不单独 reject
            r = check_source(burned, burned_prescreen=True)
            self.assertIn("burned_prescreen", r["warnings"])
            self.assertNotIn("burned_prescreen", r["failed"])
            self.assertEqual(
                r["burned_prescreen"]["tier"], "suspect")
            r2 = check_source(clean, burned_prescreen=True)
            self.assertNotIn("burned_prescreen", r2["warnings"])
            # 默认关：不带预筛字段（批量盘点不付 seek 成本）
            self.assertNotIn("burned_prescreen",
                             check_source(clean))

    def test_missing_file_unmeasurable_not_crash(self):
        r = prescreen_source("/nonexistent/nope.mp4")
        self.assertEqual(r["tier"], "unmeasurable")


if __name__ == "__main__":
    unittest.main()
