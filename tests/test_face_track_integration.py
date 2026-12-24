"""人脸跟踪构图集成测试（2026-12-24 第2块）。

覆盖 follow/split 滤镜拓扑、静态回退逐字一致、resolve 回退矩阵
（关/人工/竖屏/模型缺失/低检出/异常）、crop_bottom 坐标系重钳制、
CLI 开关与人工优先、ffmpeg 真跑 follow/split 表达式。
"""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from editing import face_track
from editing.pipeline import EditSpec, build_filter, resolve_face_track

TRAJ = [{"t": 0.0, "cx": 0.35}, {"t": 5.0, "cx": 0.55},
        {"t": 10.0, "cx": 0.70}]
TRACK_L = [{"t": 0.0, "cx": 0.25}, {"t": 10.0, "cx": 0.30}]
TRACK_R = [{"t": 0.0, "cx": 0.75}, {"t": 10.0, "cx": 0.70}]


def _spec(**kw):
    base = dict(source=__file__, template="romantic", duration_s=20)
    base.update(kw)
    return EditSpec(**base)


def _track_result(mode="follow"):
    res = {"mode": mode, "trajectory": [dict(p) for p in TRAJ],
           "detect_rate": 0.93, "n_frames": 60, "mean_score": 0.85}
    if mode == "split":
        res["tracks"] = [[dict(p) for p in TRACK_L],
                         [dict(p) for p in TRACK_R]]
        res["split_rate"] = 0.9
        res["split_motion_std"] = [0.08, 0.03]
    return res


class TestBuildFilterFaceTrack(unittest.TestCase):
    def test_static_fallback_byte_identical(self):
        fc, mode = build_filter(_spec(focus_x=0.4), 1920, 1080)
        self.assertEqual(mode, "crop_9_16_landscape")
        self.assertIn(
            "[0:v]fps=30,crop='ih*9/16':ih:"
            "'max(0,min(iw-ih*9/16,0.4*iw-ih*9/32))':0,"
            "scale=1080:1920:flags=lanczos", fc)

    def test_follow_expression_escaped_and_clamped(self):
        spec = _spec()
        spec.face_track_result = {"mode": "follow", "trajectory": TRAJ,
                                  "tracks": None}
        fc, mode = build_filter(spec, 1920, 1080)
        self.assertEqual(mode, "crop_9_16_landscape")
        self.assertIn("crop='ih*9/16':ih:'max(0\\,min(iw-ih*9/16\\,", fc)
        self.assertIn("if(lt(t\\,", fc)          # 逗号已转义
        self.assertIn("floor((", fc)             # 偶数对齐
        self.assertNotIn("vstack", fc)

    def test_split_topology_title_once(self):
        spec = _spec(title="双人标题")
        spec.face_track_result = {
            "mode": "split", "trajectory": TRAJ,
            "tracks": [TRACK_L, TRACK_R]}
        fc, mode = build_filter(spec, 1920, 1080)
        self.assertEqual(mode, "crop_9_16_landscape")
        self.assertIn("split=2[ft0][ft1]", fc)
        self.assertEqual(fc.count("crop='ih*9/8':ih:"), 2)
        self.assertEqual(fc.count("scale=1080:960:flags=lanczos"), 2)
        self.assertIn("[fttop][ftbot]vstack=inputs=2,", fc)
        self.assertEqual(fc.count("双人标题"), 1)   # 标题只叠一次
        self.assertEqual(fc.count("eq=saturation"), 1)  # 调色只做一次
        self.assertTrue(fc.endswith("[v]"))

    def test_vertical_ignores_track_result(self):
        spec = _spec()
        spec.face_track_result = {"mode": "follow", "trajectory": TRAJ,
                                  "tracks": None}
        fc, mode = build_filter(spec, 1080, 1920)
        self.assertEqual(mode, "crop_9_16")
        self.assertNotIn("lt(t", fc)


class TestResolveFaceTrack(unittest.TestCase):
    def test_disabled(self):
        meta = resolve_face_track(_spec(face_track_enabled=False),
                                  "x.mp4", 1920, 1080)
        self.assertEqual((meta["mode"], meta["reason"]),
                         ("static_fallback", "disabled"))

    def test_manual_focus_x_wins(self):
        with patch.object(face_track, "track_subject") as m:
            meta = resolve_face_track(
                _spec(face_track_manual=True, focus_x=0.3),
                "x.mp4", 1920, 1080)
        m.assert_not_called()
        self.assertEqual(meta["reason"], "manual_focus_x")

    def test_vertical_source_skips(self):
        with patch.object(face_track, "track_subject") as m:
            meta = resolve_face_track(_spec(), "x.mp4", 1080, 1920)
        m.assert_not_called()
        self.assertEqual(meta["reason"], "vertical_source")

    def test_model_missing_fallback(self):
        with patch.object(face_track, "MODEL_PATH",
                          Path("/nonexistent/yunet.onnx")):
            meta = resolve_face_track(_spec(), "x.mp4", 1920, 1080)
        self.assertEqual((meta["mode"], meta["reason"]),
                         ("static_fallback", "model_missing"))

    def test_low_detect_rate_fallback(self):
        with patch.object(face_track, "track_subject",
                          return_value=None):
            meta = resolve_face_track(_spec(), "x.mp4", 1920, 1080)
        self.assertEqual(meta["reason"], "low_detect_rate")

    def test_track_error_fallback_not_raise(self):
        with patch.object(face_track, "track_subject",
                          side_effect=RuntimeError("boom")):
            meta = resolve_face_track(_spec(), "x.mp4", 1920, 1080)
        self.assertEqual(meta["mode"], "static_fallback")
        self.assertEqual(meta["reason"], "track_error:RuntimeError")

    def test_follow_success_meta(self):
        spec = _spec()
        with patch.object(face_track, "track_subject",
                          return_value=_track_result()):
            meta = resolve_face_track(spec, "x.mp4", 1920, 1080)
        self.assertEqual(meta["mode"], "follow")
        self.assertEqual(meta["detect_rate"], 0.93)
        self.assertEqual(meta["cx_min"], 0.35)
        self.assertEqual(meta["cx_max"], 0.70)
        self.assertEqual(spec.face_track_result["mode"], "follow")

    def test_split_success_meta(self):
        spec = _spec()
        with patch.object(face_track, "track_subject",
                          return_value=_track_result("split")):
            meta = resolve_face_track(spec, "x.mp4", 1920, 1080)
        self.assertEqual(meta["mode"], "split")
        self.assertEqual(meta["split_rate"], 0.9)
        self.assertEqual(len(spec.face_track_result["tracks"]), 2)

    def test_split_window_too_wide_downgrades(self):
        # 1280x1080 近方图：分屏半窗 1215<1280 可分；1100x1080 半窗
        # 1215>=1100 不可分，降级 follow 留痕
        spec = _spec()
        with patch.object(face_track, "track_subject",
                          return_value=_track_result("split")):
            meta = resolve_face_track(spec, "x.mp4", 1100, 1080)
        self.assertEqual(meta["mode"], "follow")
        self.assertEqual(meta["reason"], "split_window_too_wide")

    def test_crop_bottom_reclamps_trajectory(self):
        # crop_bottom 0.2：eff_h=864，crop_w=486，cx 下限
        # 486/2/1920=0.1266；全高口径下限 0.1582 更宽松的反例：
        # cx=0.10 两口径都越界，须被拉到裁后下限而非全高下限
        res = _track_result()
        res["trajectory"] = [{"t": 0.0, "cx": 0.10},
                             {"t": 10.0, "cx": 0.95}]
        spec = _spec(crop_bottom_ratio=0.2)
        with patch.object(face_track, "track_subject", return_value=res):
            meta = resolve_face_track(spec, "x.mp4", 1920, 1080)
        self.assertEqual(meta["effective_h"], 864)
        traj = spec.face_track_result["trajectory"]
        self.assertAlmostEqual(traj[0]["cx"], 486 / 2 / 1920, places=4)
        self.assertAlmostEqual(traj[1]["cx"], 1 - 486 / 2 / 1920,
                               places=4)


class TestCliFaceTrack(unittest.TestCase):
    def _spec_from_cli(self, argv):
        import cli
        args = cli.build_parser().parse_args(argv)
        return cli.edit_spec_from_args(args, {}, [])

    def test_default_tracking_on_not_manual(self):
        spec = self._spec_from_cli(["edit", "x.mp4"])
        self.assertTrue(spec.face_track_enabled)
        self.assertFalse(spec.face_track_manual)
        self.assertEqual(spec.focus_x, 0.5)

    def test_no_face_track_switch(self):
        spec = self._spec_from_cli(["edit", "x.mp4", "--no-face-track"])
        self.assertFalse(spec.face_track_enabled)

    def test_explicit_focus_x_is_manual(self):
        spec = self._spec_from_cli(
            ["edit", "x.mp4", "--focus-x", "0.3"])
        self.assertTrue(spec.face_track_manual)
        self.assertEqual(spec.focus_x, 0.3)


class TestFfmpegRealFilter(unittest.TestCase):
    def _render(self, spec):
        fc, _ = build_filter(spec, 1920, 1080, burn_text=False)
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "o.mp4")
            proc = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                 "-i", "testsrc2=size=1920x1080:rate=30:duration=2",
                 "-filter_complex", fc, "-map", "[v]",
                 "-c:v", "libx264", "-preset", "ultrafast", out],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
            probe = subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height",
                 "-of", "csv=p=0", out], text=True).strip()
            self.assertEqual(probe, "1080,1920")

    def test_follow_filter_renders(self):
        spec = _spec()
        spec.face_track_result = {"mode": "follow", "trajectory": TRAJ,
                                  "tracks": None}
        self._render(spec)

    def test_split_filter_renders(self):
        spec = _spec()
        spec.face_track_result = {
            "mode": "split", "trajectory": TRAJ,
            "tracks": [TRACK_L, TRACK_R]}
        self._render(spec)

    def test_split_with_crop_bottom_renders(self):
        spec = _spec(crop_bottom_ratio=0.15)
        spec.face_track_result = {
            "mode": "split", "trajectory": TRAJ,
            "tracks": [TRACK_L, TRACK_R]}
        self._render(spec)


if __name__ == "__main__":
    unittest.main()
