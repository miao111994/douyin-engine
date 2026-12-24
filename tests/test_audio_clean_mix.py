"""E轨：干湿混合 + 笑声能量保护（2026-12-24）。"""
import json
import math
import unittest

import numpy as np

from editing.audio_clean import (_resolve_gtcrn_threads, _resolve_mix_ratio,
                                 mix_clean_dry, spectral_gate)

SR = 16000


class MixCleanDryTest(unittest.TestCase):
    def setUp(self):
        self.clean = np.full(SR * 4, 0.2, dtype=np.float32)
        self.raw = np.full(SR * 4, 0.6, dtype=np.float32)

    def test_default_is_pure_clean_no_full_mix(self):
        # 硬规矩：全程混合默认关，默认纯清理
        mixed, ev = mix_clean_dry(self.clean, self.raw)
        np.testing.assert_array_equal(mixed, self.clean)
        self.assertEqual(ev["mix_clean_ratio"], 1.0)

    def test_explicit_ratio_75_25(self):
        mixed, ev = mix_clean_dry(self.clean, self.raw, clean_ratio=0.75)
        self.assertAlmostEqual(float(mixed[0]), 0.75 * 0.2 + 0.25 * 0.6,
                               places=5)
        self.assertEqual(ev["mix_clean_ratio"], 0.75)

    def test_default_laugh_local_protection_only(self):
        # 默认路径：笑声窗外纯清理，窗内局部降清理占比保笑声
        mixed, ev = mix_clean_dry(self.clean, self.raw,
                                  laugh_onsets=[(2.0, 0.9)])
        self.assertAlmostEqual(float(mixed[int(0.5 * SR)]), 0.2, places=5)
        self.assertAlmostEqual(float(mixed[int(2.5 * SR)]),
                               0.4 * 0.2 + 0.6 * 0.6, places=4)
        self.assertEqual(ev["mix_ratio_min"], 0.4)

    def test_ratio_0_is_raw(self):
        mixed, _ = mix_clean_dry(self.clean, self.raw, clean_ratio=0.0)
        np.testing.assert_allclose(mixed, self.raw, atol=1e-6)

    def test_laugh_window_raises_dry_share(self):
        mixed, ev = mix_clean_dry(self.clean, self.raw, clean_ratio=0.75,
                                  laugh_onsets=[(2.0, 0.8)])
        inside = float(mixed[int(2.5 * SR)])   # 笑声窗内：40%清理
        outside = float(mixed[int(0.5 * SR)])  # 窗外：75%清理
        self.assertAlmostEqual(inside, 0.4 * 0.2 + 0.6 * 0.6, places=4)
        self.assertAlmostEqual(outside, 0.75 * 0.2 + 0.25 * 0.6, places=5)
        self.assertEqual(ev["mix_ratio_min"], 0.4)
        self.assertEqual(ev["laugh_onsets"], [2.0])

    def test_laugh_onset_plain_float_and_bad_items(self):
        mixed, ev = mix_clean_dry(self.clean, self.raw,
                                  laugh_onsets=[2.0, "x", None])
        self.assertEqual(ev["laugh_onsets"], [2.0])
        self.assertGreater(float(mixed[int(2.5 * SR)]),
                           float(mixed[int(0.5 * SR)]))

    def test_no_click_at_window_edge(self):
        # 边缘余弦过渡：相邻样本差不应出现阶跃
        mixed, _ = mix_clean_dry(self.clean, self.raw,
                                 laugh_onsets=[(2.0, 0.8)])
        self.assertLess(float(np.max(np.abs(np.diff(mixed)))), 0.01)

    def test_ratio_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            mix_clean_dry(self.clean, self.raw, clean_ratio=1.5)
        with self.assertRaises(ValueError):
            mix_clean_dry(self.clean, self.raw, laugh_clean_ratio=-0.1)

    def test_resolve_mix_ratio_config(self):
        self.assertEqual(_resolve_mix_ratio({}), 1.0)
        self.assertEqual(_resolve_mix_ratio(
            {"audio_clean": {"mix_clean_ratio": 1.0}}), 1.0)
        self.assertEqual(_resolve_mix_ratio(
            {"audio_clean": {"mix_clean_ratio": "bad"}}), 1.0)
        self.assertEqual(_resolve_mix_ratio(
            {"audio_clean": {"mix_clean_ratio": 2}}), 1.0)
        self.assertEqual(_resolve_mix_ratio(
            {"audio_clean": {"mix_clean_ratio": 0.75}}), 0.75)

    def test_nan_onset_does_not_expand_to_full_clip(self):
        # 监工探针1：NaN onset 曾扩窗全片，默认纯清理静默变
        # 60% 原声混合。非法项跳过，全片保持纯清理，evidence 无 NaN。
        mixed, ev = mix_clean_dry(
            self.clean, self.raw,
            laugh_onsets=[(float("nan"), 0.9), float("nan")])
        np.testing.assert_array_equal(mixed, self.clean)
        self.assertEqual(ev["laugh_onsets"], [])
        self.assertNotIn("mix_ratio_min", ev)
        json.dumps(ev, allow_nan=False)  # evidence 可严格 JSON 序列化

    def test_inf_onset_filtered_not_crash(self):
        # 监工探针2：±inf 曾 OverflowError 崩渲染；合法 onset 不受影响
        mixed, ev = mix_clean_dry(
            self.clean, self.raw,
            laugh_onsets=[float("inf"), float("-inf"), (2.0, 0.9)])
        self.assertEqual(ev["laugh_onsets"], [2.0])
        self.assertAlmostEqual(float(mixed[int(0.5 * SR)]), 0.2, places=5)
        self.assertAlmostEqual(float(mixed[int(2.5 * SR)]),
                               0.4 * 0.2 + 0.6 * 0.6, places=4)
        json.dumps(ev, allow_nan=False)

    def test_huge_finite_onset_clamped_not_crash(self):
        mixed, ev = mix_clean_dry(self.clean, self.raw,
                                  laugh_onsets=[1e308, -1e308])
        np.testing.assert_array_equal(mixed, self.clean)
        self.assertTrue(all(math.isfinite(o) for o in ev["laugh_onsets"]))

    def test_config_section_not_dict_falls_back(self):
        # 监工探针3：{"audio_clean": "junk"} 曾 AttributeError
        self.assertEqual(_resolve_mix_ratio({"audio_clean": "junk"}), 1.0)
        self.assertEqual(_resolve_gtcrn_threads({"audio_clean": "junk"}), 2)
        self.assertEqual(_resolve_mix_ratio("junk"), 1.0)
        self.assertEqual(_resolve_gtcrn_threads(["junk"]), 2)
        self.assertEqual(_resolve_mix_ratio(
            {"audio_clean": {"mix_clean_ratio": float("nan")}}), 1.0)
        self.assertEqual(_resolve_gtcrn_threads(
            {"audio_clean": {"num_threads": float("inf")}}), 2)

    def test_nan_laugh_window_falls_back_default(self):
        # 监工探针4：laugh_window_s=NaN 曾扩窗；回默认 1.2s，
        # 窗外（3.5s）保持纯清理
        for bad in (float("nan"), float("inf"), -1.0, "junk", None):
            mixed, ev = mix_clean_dry(self.clean, self.raw,
                                      laugh_onsets=[(2.0, 0.9)],
                                      laugh_window_s=bad)
            self.assertEqual(ev["laugh_window_s"], 1.2)
            self.assertAlmostEqual(float(mixed[int(2.5 * SR)]),
                                   0.4 * 0.2 + 0.6 * 0.6, places=4)
            self.assertAlmostEqual(float(mixed[int(3.5 * SR)]), 0.2,
                                   places=5)

    def test_bad_sample_rate_guarded(self):
        for bad in (0, -16000, float("nan"), float("inf"), "junk", None):
            mixed, ev = mix_clean_dry(self.clean, self.raw,
                                      laugh_onsets=[(2.0, 0.9)],
                                      sample_rate=bad)
            self.assertAlmostEqual(float(mixed[int(0.5 * SR)]), 0.2,
                                   places=5)
            self.assertAlmostEqual(float(mixed[int(2.5 * SR)]),
                                   0.4 * 0.2 + 0.6 * 0.6, places=4)




class SentenceGapLaughTest(unittest.TestCase):
    def test_gap_laugh_restored_after_gate(self):
        # 句间笑声缺口：字幕段外笑声被句间扩展门 0.22 压扁，
        # 笑声局部保护在门后补回能量；句间非笑声段仍清干净。
        rng = np.random.default_rng(7)
        x = (rng.standard_normal(SR * 6) * 0.01).astype(np.float32)
        t = np.arange(SR) / SR
        x[SR:2 * SR] += (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        x[3 * SR:4 * SR] += (0.3 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
        gated, _ = spectral_gate(x, speech_segments=[{"start": 1, "end": 2}])
        mixed, _ = mix_clean_dry(gated, x, laugh_onsets=[(3.0, 0.9)])
        def rms(a, s, e):
            return float(np.sqrt(np.mean(a[int(s*SR):int(e*SR)].astype(np.float64)**2)))
        self.assertLess(rms(gated, 3.2, 3.9), rms(x, 3.2, 3.9) * 0.5)
        self.assertGreater(rms(mixed, 3.2, 3.9), rms(gated, 3.2, 3.9) * 1.8)
        # 非笑声句间段（5-6s）不被混合污染，与门后一致
        np.testing.assert_allclose(mixed[5*SR:], gated[5*SR:], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
