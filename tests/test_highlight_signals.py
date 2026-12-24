"""高光落点峰值组装测试（2026-12-24 A轨补位）。

覆盖：RMS 局部峰值提取（中位数突出度口径）、峰间隔贪心、
平台段、笑声 onset 对提取、合并去重排序、缺字段容错、
空输入、与 decide_highlight 的落点吸附联动。
"""
import unittest

from editing.highlight_production import decide_highlight
from editing.highlight_signals import assemble_peak_times, rms_peak_times


def _rms(values, start=0.25, step=0.5):
    return [[round(start + i * step, 2), v]
            for i, v in enumerate(values)]


class RmsPeakTimesTest(unittest.TestCase):
    def test_two_peaks_above_prominence_ratio(self):
        # 中位数 0.10，突出度峰 0.50@2.25 与 0.30@5.25，
        # 归一 1.0 与 0.6 均 >= 0.5；小 bump 0.05 归一 0.1 被滤
        series = _rms([0.10, 0.10, 0.10, 0.10, 0.60, 0.10, 0.10,
                       0.15, 0.10, 0.10, 0.40, 0.10, 0.10])
        self.assertEqual(rms_peak_times(series), [2.25, 5.25])

    def test_median_subtraction_ignores_loud_baseline(self):
        # 全程响（基线 0.80）：原始值处处高，只有突出峰算峰
        series = _rms([0.80, 0.82, 0.80, 0.81, 0.80, 0.95, 0.80,
                       0.82, 0.80, 0.81, 0.80])
        self.assertEqual(rms_peak_times(series), [2.75])

    def test_min_distance_keeps_stronger_peak(self):
        # 两峰相距 1.0s < 默认间隔 2.0s，只留强峰
        series = _rms([0.10, 0.10, 0.50, 0.10, 0.60, 0.10, 0.10,
                       0.10, 0.10])
        self.assertEqual(rms_peak_times(series), [2.25])
        self.assertEqual(
            rms_peak_times(series, min_distance_s=0.5), [1.25, 2.25])

    def test_plateau_takes_first_point(self):
        series = _rms([0.10, 0.10, 0.60, 0.60, 0.10, 0.10, 0.10])
        self.assertEqual(rms_peak_times(series), [1.25])

    def test_flat_or_short_series_returns_empty(self):
        self.assertEqual(rms_peak_times(_rms([0.5] * 9)), [])
        self.assertEqual(rms_peak_times(_rms([0.0] * 9)), [])
        self.assertEqual(rms_peak_times([[0.25, 0.9]]), [])
        self.assertEqual(rms_peak_times([]), [])
        self.assertEqual(rms_peak_times(None), [])

    def test_malformed_items_skipped(self):
        series = [[0.25, 0.10], None, ["x", 0.5], [1.25, None],
                  [1.75, 0.60], [2.25, 0.10], [2.75, 0.10],
                  [3.25, 0.10]]
        self.assertEqual(rms_peak_times(series), [1.75])


class AssemblePeakTimesTest(unittest.TestCase):
    def test_merge_laugh_pairs_and_rms_peaks_dedup_sorted(self):
        signals = {
            "rms": _rms([0.10, 0.10, 0.10, 0.10, 0.60, 0.10,
                         0.10, 0.10, 0.10]),
            # extra_laugh_onsets 是 (t, peak) 对；2.25 与 RMS 峰重合去重
            "extra_laugh_onsets": [(7.5, 0.42), (2.25, 0.31)],
            "frame_diff": [[0.0, 100.0]],
            "errors": {},
        }
        self.assertEqual(assemble_peak_times(signals), [2.25, 7.5])

    def test_plain_float_onsets_tolerated(self):
        signals = {"extra_laugh_onsets": [3.0, 9.25]}
        self.assertEqual(assemble_peak_times(signals), [3.0, 9.25])

    def test_missing_fields_return_partial(self):
        self.assertEqual(assemble_peak_times({}), [])
        self.assertEqual(assemble_peak_times(None), [])
        self.assertEqual(
            assemble_peak_times({"rms": None,
                                 "extra_laugh_onsets": None}), [])
        self.assertEqual(
            assemble_peak_times({"extra_laugh_onsets": [(4.0, 0.5)]}),
            [4.0])
        self.assertEqual(
            assemble_peak_times(
                {"rms": _rms([0.10, 0.10, 0.60, 0.10, 0.10, 0.10])}),
            [1.25])

    def test_feeds_decide_highlight_peak_snap(self):
        signals = {"extra_laugh_onsets": [(11.2, 0.4)], "rms": None}
        peaks = assemble_peak_times(signals)
        d = decide_highlight(v4_onset_s=10.4, v4_confidence=0.8,
                             b1_at_s=20.0, peak_times_s=peaks)
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 11.2)
        self.assertTrue(d["peak_snapped"])


if __name__ == "__main__":
    unittest.main()
