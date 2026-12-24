"""color_grade 测试：合成帧测量、参数钳制、正常片不动、偏色校正方向、
verify 加强/fail 路径。"""
import unittest

import numpy as np

from editing import color_grade as cg


def solid(r, g, b, n=4, size=64, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(n):
        f = np.zeros((size, size, 3))
        f[..., 0], f[..., 1], f[..., 2] = r, g, b
        if noise:
            f = f + rng.normal(0, noise, f.shape)
        frames.append(np.clip(f, 0, 255))
    return frames


def textured(base=(122, 121, 120), n=4, size=128, seed=1):
    """平滑明暗纹理的近中性帧（动态范围/饱和在正常带，非逐像素噪声）。"""
    frames = []
    yy, xx = np.mgrid[0:size, 0:size]
    lum = (60 * np.sin(xx / size * 6.28) + 40 * np.cos(yy / size * 6.28))[..., None]
    for _ in range(n):
        f = np.array(base, dtype=np.float64) + lum
        f[: size // 3, : size // 3] += np.array([50, -5, -40])   # 红块
        f[-size // 3:, -size // 3:] += np.array([-40, -5, 50])   # 蓝块抵消
        frames.append(np.clip(f, 0, 255))
    return frames


class TestMeasure(unittest.TestCase):
    def test_warm_cast_direction(self):
        frames = solid(165, 128, 82)
        for f in frames:
            f[:, 32:] = [120, 118, 116]  # 半幅中性，肤色覆盖不超限
        m = cg.measure_frames(frames)
        self.assertTrue(m["ok"])
        self.assertLess(m["cast_du"], -8)   # 暖黄:蓝不足 ΔU 负
        self.assertGreater(m["cast_dv"], 8)  # 红多 ΔV 正

    def test_neutral_no_cast(self):
        m = cg.measure_frames(solid(128, 128, 128))
        self.assertAlmostEqual(m["cast_du"], 0, delta=0.5)
        self.assertAlmostEqual(m["cast_dv"], 0, delta=0.5)

    def test_noise_estimate(self):
        clean = cg.measure_frames(textured())
        noisy = cg.measure_frames(solid(128, 128, 128, noise=12))
        self.assertGreater(noisy["noise_sigma"], cg.NOISE_ON)
        self.assertLess(clean["noise_sigma"], noisy["noise_sigma"])

    def test_empty_frames(self):
        self.assertFalse(cg.measure_frames([])["ok"])


class TestGradeParams(unittest.TestCase):
    def test_normal_clip_unchanged(self):
        m = cg.measure_frames(textured())
        out = cg.grade_params(m)
        self.assertEqual(out["filter"], cg.BASE_FILTER)
        self.assertFalse(out["changed"])

    def test_warm_cast_correction_direction(self):
        frames = solid(165, 128, 82)
        for f in frames:
            f[:, 32:] = [120, 118, 116]  # 半幅中性，肤色覆盖不超限
        m = cg.measure_frames(frames)
        out = cg.grade_params(m)
        gains = out["params"]["wb_gains"]
        self.assertLess(gains[0], 1.0)     # 压红
        self.assertGreater(gains[2], 1.0)  # 提蓝
        self.assertIn("colorchannelmixer", out["filter"])

    def test_gains_clamped(self):
        m = cg.measure_frames(solid(240, 120, 20))  # 极端偏色
        gains = cg.grade_params(m)["params"]["wb_gains"]
        for g in gains:
            self.assertGreaterEqual(g, cg.GAIN_MIN)
            self.assertLessEqual(g, cg.GAIN_MAX)

    def test_dark_clip_brightens_clamped(self):
        m = cg.measure_frames(textured(base=(45, 43, 42)))
        out = cg.grade_params(m)
        self.assertGreater(out["params"]["brightness"], cg.BASE_BRIGHTNESS)
        self.assertLessEqual(out["params"]["brightness"],
                             cg.BASE_BRIGHTNESS + cg.BRIGHTNESS_MAX + 1e-9)

    def test_overexposed_no_brighten(self):
        frames = solid(250, 248, 246)
        m = cg.measure_frames(frames)
        out = cg.grade_params(m)
        self.assertLessEqual(out["params"]["brightness"], cg.BASE_BRIGHTNESS)

    def test_noise_opens_hqdn3d_before_unsharp(self):
        m = cg.measure_frames(solid(128, 128, 128, noise=12))
        out = cg.grade_params(m)
        self.assertIn("hqdn3d", out["filter"])
        self.assertLess(out["filter"].index("hqdn3d"),
                        out["filter"].index("unsharp"))
        luma = out["params"]["hqdn3d"][0]
        self.assertTrue(1.5 <= luma <= 4.0)

    def test_measure_fail_fallback_base(self):
        out = cg.grade_params({"ok": False, "reason": "no_frames"})
        self.assertEqual(out["filter"], cg.BASE_FILTER)


class TestVerify(unittest.TestCase):
    def _m(self, du, dv, mean=122, p90=180, over=0.01, chan=(140, 120, 100)):
        return {"ok": True, "cast_du": du, "cast_dv": dv, "mean": mean,
                "p90": p90, "over_frac": over,
                "channel_mean": list(chan),
                "skin_du": None, "skin_dv": None, "skin_coverage": 0}

    def test_pass(self):
        v = cg.verify_grade(self._m(-20, 18), self._m(-3, 4), round_no=1)
        self.assertEqual(v["status"], "pass")

    def test_strengthen_round1(self):
        v = cg.verify_grade(self._m(-20, 18), self._m(-14, 12), round_no=1)
        self.assertEqual(v["status"], "strengthen")
        gains = v["delta"]["wb_gains_extra"]
        self.assertLess(gains[0], 1.0)
        self.assertGreater(gains[2], 1.0)

    def test_fail_round2(self):
        v = cg.verify_grade(self._m(-20, 18), self._m(-14, 12), round_no=2)
        self.assertEqual(v["status"], "fail")

    def test_exposure_strengthen(self):
        v = cg.verify_grade(self._m(0, 0, mean=40), self._m(0, 0, mean=55),
                            round_no=1)
        self.assertEqual(v["status"], "strengthen")
        self.assertGreater(v["delta"]["brightness_delta"], 0)

    def test_simulated_correction_converges(self):
        """数值模拟：增益作用于通道均值后 Δ 应进警告线内（钳制时两轮）。"""
        frames = solid(165, 128, 82)
        for f in frames:
            f[:, 32:] = [120, 118, 116]  # 半幅中性，肤色覆盖不超限
        m = cg.measure_frames(frames)
        chan = np.array(m["channel_mean"])
        for _ in range(2):
            gains = cg.grade_params(m)["params"].get("wb_gains")
            if not gains:
                break
            chan = chan * np.array(gains)
            m = {**m, "channel_mean": list(chan),
                 "cast_du": float(cg._U_COEF @ chan),
                 "cast_dv": float(cg._V_COEF @ chan),
                 "skin_du": None, "skin_dv": None}
        self.assertLessEqual(max(abs(m["cast_du"]), abs(m["cast_dv"])),
                             cg.CAST_WARN)


if __name__ == "__main__":
    unittest.main()


class TestStageLight(unittest.TestCase):
    """彩色舞台光：全局偏色大但肤色正常，不强校正、不判 FAIL。"""

    def _stage(self):
        return {"ok": True, "cast_du": 31.0, "cast_dv": -14.0,
                "mean": 167.0, "p90": 206.0, "p10": 55.0,
                "over_frac": 0.0, "under_frac": 0.0, "saturation": 0.46,
                "noise_sigma": 1.0, "clarity": 400.0,
                "channel_mean": [147.0, 136.0, 206.0],
                "skin_coverage": 0.02, "skin_du": -3.0, "skin_dv": 23.0}

    def test_no_strong_correction(self):
        out = cg.grade_params(self._stage())
        gains = out["params"].get("wb_gains")
        if gains:  # 允许轻微修正，但蓝通道不得被砍到钳制下限
            self.assertGreater(gains[2], 0.88)

    def test_verify_uses_effective_cast(self):
        v = cg.verify_grade(self._stage(), self._stage(), round_no=1)
        self.assertTrue(v["checks"]["cast"])


class TestNanGuard(unittest.TestCase):
    """NaN/Inf 测量不得生成非法滤镜或 NaN 增益（监工条件项1）。"""

    def _m(self, **over):
        m = {"ok": True, "cast_du": -14.0, "cast_dv": 12.0, "mean": 122.0,
             "p10": 50.0, "p90": 180.0, "over_frac": 0.01,
             "saturation": 0.3, "noise_sigma": 1.0,
             "channel_mean": [150.0, 128.0, 105.0],
             "skin_coverage": 0.0, "skin_du": None, "skin_dv": None}
        m.update(over)
        return m

    def test_nan_cast_fallback_base(self):
        out = cg.grade_params(self._m(cast_du=float("nan"),
                                      cast_dv=float("nan")))
        self.assertEqual(out["filter"], cg.BASE_FILTER)
        self.assertFalse(out["changed"])
        self.assertNotIn("nan", out["filter"])

    def test_inf_channel_fallback_base(self):
        out = cg.grade_params(self._m(channel_mean=[150.0, 128.0,
                                                    float("inf")]))
        self.assertEqual(out["filter"], cg.BASE_FILTER)

    def test_nan_mean_fallback_base(self):
        out = cg.grade_params(self._m(mean=float("nan")))
        self.assertEqual(out["filter"], cg.BASE_FILTER)

    def test_nan_verify_fail_no_delta(self):
        v = cg.verify_grade(self._m(), self._m(cast_du=float("nan")),
                            round_no=1)
        self.assertEqual(v["status"], "fail")
        self.assertEqual(v["delta"], {})

    def test_nan_skin_distrusted_not_crash(self):
        out = cg.grade_params(self._m(skin_coverage=0.02,
                                      skin_du=float("nan"), skin_dv=23.0))
        self.assertNotIn("nan", out["filter"])
        for g in out["params"].get("wb_gains", []):
            self.assertTrue(np.isfinite(g))


class TestSkinWeightAdaptive(unittest.TestCase):
    """覆盖率自适应权重（监工条件项2）：低覆盖保舞台光、高覆盖防误入。"""

    def test_weight_curve(self):
        self.assertEqual(cg._skin_weight(0.01), cg.SKIN_WEIGHT)
        self.assertEqual(cg._skin_weight(0.25), cg.SKIN_WEIGHT_HIGH_COV)
        self.assertTrue(cg.SKIN_WEIGHT_HIGH_COV < cg._skin_weight(0.15)
                        < cg.SKIN_WEIGHT)

    def test_low_coverage_blue_preserved(self):
        # 798 蓝光实测口径：覆盖0.85%，bb 不得砍到洗掉氛围
        m = {"ok": True, "cast_du": 34.1, "cast_dv": -13.9, "mean": 152.0,
             "p10": 55.0, "p90": 206.0, "over_frac": 0.0,
             "saturation": 0.46, "noise_sigma": 1.0,
             "channel_mean": [123.1, 135.1, 199.7],
             "skin_coverage": 0.0085, "skin_du": -2.8, "skin_dv": 23.2}
        gains = cg.grade_params(m)["params"]["wb_gains"]
        self.assertGreater(gains[2], 0.90)

    def test_high_coverage_wood_capped(self):
        # 暖木背景25%覆盖误入肤色掩码：bb 限幅1.18 不过校正
        m = {"ok": True, "cast_du": -9.0, "cast_dv": 11.0, "mean": 130.0,
             "p10": 60.0, "p90": 190.0, "over_frac": 0.0,
             "saturation": 0.3, "noise_sigma": 1.0,
             "channel_mean": [145.0, 128.0, 110.0],
             "skin_coverage": 0.25, "skin_du": -28.0, "skin_dv": 48.0}
        gains = cg.grade_params(m)["params"]["wb_gains"]
        self.assertLessEqual(gains[2], 1.18 + 1e-9)
