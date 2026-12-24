"""face_track 测试：轨迹平滑/死区限速/回退判定/双人判定/表达式生成。

检测部分用 mock session 合成输出 + 真模型空帧冒烟（模型缺失时跳过）。
"""
import math
import unittest

import numpy as np

from editing import face_track as ft


def face(cx, cy=0.4, area=0.01, score=0.8):
    return {"cx": cx, "cy": cy, "area": area, "score": score}


class TestSmoothDeadzone(unittest.TestCase):
    def test_moving_average_damps_spike(self):
        vals = [0.5] * 4 + [0.9] + [0.5] * 4
        out = ft.smooth_moving_average(vals, 3)
        self.assertLess(out[4], 0.7)
        self.assertEqual(len(out), len(vals))

    def test_deadzone_holds_jitter(self):
        times = [i / 3 for i in range(6)]
        vals = [0.50, 0.505, 0.495, 0.508, 0.50, 0.503]
        out = ft.apply_deadzone_ratelimit(times, vals, dead_zone=0.01)
        self.assertTrue(all(abs(v - 0.50) < 1e-9 for v in out))

    def test_ratelimit_caps_jump(self):
        times = [0.0, 1 / 3, 2 / 3, 1.0]
        vals = [0.2, 0.9, 0.9, 0.9]
        out = ft.apply_deadzone_ratelimit(times, vals, max_speed=0.25)
        # 每步最多移动 0.25/3
        for a, b in zip(out, out[1:]):
            self.assertLessEqual(abs(b - a), 0.25 / 3 + 1e-9)
        self.assertGreater(out[-1], out[0])


class TestBuildTrajectory(unittest.TestCase):
    def test_follow_single_subject(self):
        samples = [[face(0.3 + 0.01 * i)] for i in range(30)]
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertIsNotNone(res)
        self.assertEqual(res["mode"], "follow")
        self.assertEqual(res["detect_rate"], 1.0)
        cxs = [p["cx"] for p in res["trajectory"]]
        self.assertGreater(cxs[-1], cxs[0])          # 跟随右移
        crop_ratio = (1080 * 9 / 16) / 1920
        self.assertTrue(all(crop_ratio / 2 - 1e-9 <= c <= 1 - crop_ratio / 2 + 1e-9
                            for c in cxs))            # clamp 在合法范围

    def test_fallback_low_detect_rate(self):
        samples = [[face(0.5)]] * 3 + [[]] * 27      # 检出率 10%
        self.assertIsNone(ft.build_trajectory(samples, 1920, 1080))

    def test_fallback_no_faces(self):
        self.assertIsNone(ft.build_trajectory([[]] * 10, 1920, 1080))

    def test_fallback_vertical_source(self):
        samples = [[face(0.5)]] * 10
        self.assertIsNone(ft.build_trajectory(samples, 720, 1280))

    def test_gap_interpolation(self):
        samples = [[face(0.3)]] * 5 + [[]] * 2 + [[face(0.5)]] * 8
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertIsNotNone(res)
        gap = res["trajectory"][5]
        self.assertFalse(gap["hit"])
        self.assertTrue(0.3 < gap["cx"] < 0.55)

    def test_split_two_persistent_faces(self):
        # 真双人：两张脸都有持续位移（运动量门槛见 SPLIT_MIN_MOTION_STD）
        samples = [[face(0.25 + 0.03 * math.sin(i / 4)),
                    face(0.75 + 0.03 * math.cos(i / 5))]
                   for i in range(30)]
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertIsNotNone(res)
        self.assertEqual(res["mode"], "split")
        self.assertEqual(len(res["tracks"]), 2)
        left = res["tracks"][0][0]["cx"]
        right = res["tracks"][1][0]["cx"]
        self.assertLess(left, right)
        self.assertTrue(all(m >= ft.SPLIT_MIN_MOTION_STD
                            for m in res["split_motion_std"]))

    def test_no_split_static_poster_face(self):
        # 单人移动 + 静止海报大脸（area 0.02）：海报不算第二人
        samples = [[face(0.3 + 0.02 * math.sin(i / 4), area=0.01),
                    face(0.8, area=0.02)] for i in range(30)]
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertIsNotNone(res)
        self.assertEqual(res["mode"], "follow")

    def test_no_split_both_static(self):
        # 两张静止大脸（双海报/大屏）：不分屏
        samples = [[face(0.25, area=0.02), face(0.75, area=0.02)]
                   for _ in range(30)]
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertEqual(res["mode"], "follow")

    def test_no_split_poster_jitter_only(self):
        # 海报脸只有检测抖动量级位移（std~0.002）：仍不算第二人
        samples = [[face(0.3 + 0.02 * math.sin(i / 4), area=0.01),
                    face(0.8 + 0.002 * math.sin(i * 2.7), area=0.02)]
                   for i in range(30)]
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertEqual(res["mode"], "follow")

    def test_no_split_when_faces_close(self):
        # 两人都在单窗可容纳范围，不分屏
        samples = [[face(0.45), face(0.58)] for _ in range(30)]
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertEqual(res["mode"], "follow")

    def test_main_subject_prefers_persistent(self):
        # 大脸只出现 3 帧，小脸全程在场 -> 主主体选持续的
        samples = []
        for i in range(30):
            frame = [face(0.6, area=0.008)]
            if i < 3:
                frame.append(face(0.2, area=0.05))
            samples.append(frame)
        res = ft.build_trajectory(samples, 1920, 1080, sample_fps=3)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["trajectory"][-1]["cx"], 0.6, delta=0.05)


class TestExpression(unittest.TestCase):
    def test_single_point_constant(self):
        expr = ft.crop_x_expression([{"t": 0, "cx": 0.5}], 1920, 608)
        self.assertAlmostEqual(float(expr), 0.5 * 1920 - 304, delta=0.1)

    def test_clamp_bounds(self):
        expr = ft.crop_x_expression([{"t": 0, "cx": 0.0}], 1920, 608)
        self.assertEqual(float(expr), 0.0)
        expr = ft.crop_x_expression([{"t": 0, "cx": 1.0}], 1920, 608)
        self.assertEqual(float(expr), 1920 - 608)

    def test_piecewise_linear_form(self):
        traj = [{"t": 0, "cx": 0.3}, {"t": 1.0, "cx": 0.6},
                {"t": 2.0, "cx": 0.6}]
        expr = ft.crop_x_expression(traj, 1920, 608)
        self.assertIn("if(lt(t,", expr)
        self.assertIn("(t-0.000)", expr)

    def test_simplify_collinear_points(self):
        traj = [{"t": i / 3, "cx": 0.3 + 0.01 * i} for i in range(30)]
        expr = ft.crop_x_expression(traj, 1920, 608)
        # 共线点被简化，表达式远短于 30 段
        self.assertLess(expr.count("if(lt"), 5)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            ft.crop_x_expression([], 1920, 608)

    def test_segment_cap_random_walk(self):
        # 60s 3fps 随机游走：无 cap 时 166 段，cap 后 ≤60 段且偏差受控
        import random
        random.seed(42)
        cx, traj = 0.5, []
        for i in range(181):
            cx = min(0.84, max(0.16, cx + random.gauss(0, 0.02)))
            traj.append({"t": i / 3, "cx": cx})
        expr = ft.crop_x_expression(traj, 1920, 608)
        self.assertLessEqual(expr.count("if(lt"), 60)
        self.assertLess(len(expr), 3200)
        pts = sorted((p["t"], min(max(p["cx"] * 1920 - 304, 0), 1312))
                     for p in traj)
        kept, dev = ft._cap_points(pts, 60)
        self.assertLessEqual(len(kept) - 1, 60)
        # DP 简化实测偏差约 34px（贪心法同段数 101px）；留余量断言
        self.assertLessEqual(dev, 45.0)

    def test_even_alignment(self):
        # 单点奇数 x 向下取偶
        expr = ft.crop_x_expression([{"t": 0, "cx": 0.5003}], 1920, 608)
        self.assertEqual(float(expr) % 2, 0)
        # 分段表达式整体 floor(.../2)*2 包裹
        traj = [{"t": 0, "cx": 0.3}, {"t": 1.0, "cx": 0.61},
                {"t": 2.0, "cx": 0.4}]
        expr = ft.crop_x_expression(traj, 1920, 608)
        self.assertTrue(expr.startswith("floor(("))
        self.assertTrue(expr.endswith(")/2)*2"))

    @unittest.skipUnless(__import__("shutil").which("ffmpeg"), "无 ffmpeg")
    def test_expression_ffmpeg_runs(self):
        import subprocess
        traj = [{"t": i / 3, "cx": 0.3 + 0.02 * i} for i in range(10)]
        expr = ft.crop_x_expression(traj, 1920, 608).replace(",", "\\,")
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi",
               "-i", "color=black:s=1920x1080:r=30:d=3",
               "-vf", f"crop=608:1080:x='{expr}':y=0",
               "-frames:v", "10", "-f", "null", "-"]
        subprocess.run(cmd, check=True, timeout=60)


class _FakeInput:
    name = "input"


class _FakeOutput:
    def __init__(self, name):
        self.name = name


class _FakeSession:
    """在 stride8 特征图 (row=40,col=40) 放一张脸，其余为零。"""

    def get_inputs(self):
        return [_FakeInput()]

    def get_outputs(self):
        return [_FakeOutput(f"{k}_{s}") for k in ("cls", "obj", "bbox", "kps")
                for s in (8, 16, 32)]

    def run(self, _names, _feed):
        outs = {}
        for s in (8, 16, 32):
            n = (640 // s) ** 2
            outs[f"cls_{s}"] = np.zeros((1, n, 1), dtype=np.float32)
            outs[f"obj_{s}"] = np.zeros((1, n, 1), dtype=np.float32)
            outs[f"bbox_{s}"] = np.zeros((1, n, 4), dtype=np.float32)
            outs[f"kps_{s}"] = np.zeros((1, n, 10), dtype=np.float32)
        i = 40 * 80 + 40                     # stride8, fm=80
        outs["cls_8"][0, i, 0] = 0.81
        outs["obj_8"][0, i, 0] = 1.0         # score=sqrt(0.81)=0.9
        outs["bbox_8"][0, i] = [0.5, 0.5, math.log(10), math.log(12)]
        order = [o.name for o in self.get_outputs()]
        return [outs[name] for name in order]


class TestDetectMock(unittest.TestCase):
    def test_decode_mock_face(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        boxes = ft.detect_faces(frame, session=_FakeSession())
        self.assertEqual(len(boxes), 1)
        b = boxes[0]
        # cx=(40+0.5)*8=324/640 -> 960 宽上 486；w=exp(ln10)*8=80 -> 120
        self.assertAlmostEqual(b.cx, 486, delta=1)
        self.assertAlmostEqual(b.w, 120, delta=1)
        self.assertAlmostEqual(b.score, 0.9, delta=0.01)

    def test_nms_collapses_overlap(self):
        a = ft.FaceBox(100, 100, 80, 80, 0.9)
        b = ft.FaceBox(104, 102, 80, 80, 0.8)
        c = ft.FaceBox(400, 100, 80, 80, 0.7)
        kept = ft._nms([a, b, c])
        self.assertEqual(len(kept), 2)


@unittest.skipUnless(ft.MODEL_PATH.exists(), "YuNet 模型未下载")
class TestRealModel(unittest.TestCase):
    def test_blank_frame_no_face(self):
        frame = np.full((540, 960, 3), 128, dtype=np.uint8)
        self.assertEqual(ft.detect_faces(frame), [])


if __name__ == "__main__":
    unittest.main()
