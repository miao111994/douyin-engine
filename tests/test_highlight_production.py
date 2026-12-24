"""高光 v4 转生产定秒决策测试（2026-12-24 用户授权）。

覆盖：v4采用/分歧回退/低置信回退/无v4回退/弃权回退/
置信缺失回退/峰值吸附/句界吸附/边界值/影子记录字段对齐。
"""
import math
import unittest

from editing.highlight_production import (
    decide_from_shadow_record, decide_highlight,
    sentence_boundaries_from_segments, snap_to_peak, snap_to_sentence)
from editing.highlight_v4 import LLM_MIN_CONFIDENCE


class DecideHighlightTest(unittest.TestCase):
    def test_v4_adopted(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 10.0)
        self.assertFalse(d["low_confidence"])
        self.assertEqual(d["reason"], "v4_adopted")

    def test_dual_disagreement_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.9,
                             dual_disagreement=True, b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertTrue(d["low_confidence"])
        self.assertEqual(d["reason"], "dual_disagreement")

    def test_low_confidence_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0,
                             v4_confidence=LLM_MIN_CONFIDENCE - 0.01,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertTrue(d["low_confidence"])
        self.assertEqual(d["reason"], "v4_low_confidence")

    def test_confidence_exactly_at_threshold_adopted(self):
        d = decide_highlight(v4_onset_s=10.0,
                             v4_confidence=LLM_MIN_CONFIDENCE,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "v4")
        self.assertFalse(d["low_confidence"])

    def test_missing_v4_falls_back(self):
        d = decide_highlight(v4_onset_s=None, v4_confidence=None,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertTrue(d["low_confidence"])
        self.assertEqual(d["reason"], "v4_missing")

    def test_abstain_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.9,
                             v4_abstain=True, b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["reason"], "v4_abstain")

    def test_missing_confidence_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=None,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["reason"], "v4_confidence_missing")

    def test_both_missing_at_s_none(self):
        d = decide_highlight()
        self.assertEqual(d["method"], "b1_fallback")
        self.assertIsNone(d["at_s"])
        self.assertTrue(d["low_confidence"])

    def test_peak_snap_nearest_within_window(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0,
                             peak_times_s=[8.0, 11.2, 10.6])
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 10.6)
        self.assertTrue(d["peak_snapped"])
        self.assertEqual(d["onset_s"], 10.0)

    def test_peak_outside_window_no_snap(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0, peak_times_s=[11.6, 8.4])
        self.assertEqual(d["at_s"], 10.0)
        self.assertFalse(d["peak_snapped"])

    def test_peak_exactly_at_window_edge_snaps(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0, peak_times_s=[11.5])
        self.assertEqual(d["at_s"], 11.5)
        self.assertTrue(d["peak_snapped"])

    def test_sentence_boundary_small_align(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0,
                             sentence_boundaries=[9.8, 14.0])
        self.assertEqual(d["at_s"], 9.8)

    def test_sentence_boundary_far_no_drag(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0,
                             sentence_boundaries=[9.0, 14.0])
        self.assertEqual(d["at_s"], 10.0)


class SnapHelpersTest(unittest.TestCase):
    def test_snap_to_sentence_nearest(self):
        self.assertEqual(snap_to_sentence(10.4, [8.0, 10.0, 13.0]),
                         10.0)
        self.assertEqual(snap_to_sentence(11.6, [8.0, 10.0, 13.0]),
                         13.0)

    def test_snap_to_sentence_max_shift(self):
        self.assertEqual(
            snap_to_sentence(11.6, [10.0, 13.0], max_shift_s=0.5),
            11.6)

    def test_snap_to_sentence_empty_and_none(self):
        self.assertEqual(snap_to_sentence(10.0, []), 10.0)
        self.assertEqual(snap_to_sentence(10.0, None), 10.0)
        self.assertIsNone(snap_to_sentence(None, [1.0]))

    def test_snap_to_sentence_segment_dicts(self):
        segs = [{"start": 0.0, "end": 4.5, "text": "a"},
                {"start": 4.5, "end": 9.0, "text": "b"}]
        self.assertEqual(sentence_boundaries_from_segments(segs),
                         [0.0, 4.5, 9.0])
        self.assertEqual(snap_to_sentence(4.2, segs), 4.5)

    def test_snap_to_peak_tie_takes_earlier(self):
        at, snapped = snap_to_peak(10.0, [10.5, 9.5])
        self.assertEqual(at, 9.5)
        self.assertTrue(snapped)

    def test_snap_to_peak_no_peaks(self):
        self.assertEqual(snap_to_peak(10.0, []), (10.0, False))
        self.assertEqual(snap_to_peak(10.0, None), (10.0, False))


def _record(status="ok", at_s=10.0, confidence=0.8, abstain=False,
            agreement="same_peak", abstain_signal=False,
            b1_at_s=20.0):
    return {
        "production": {"method": "B1", "at_s": b1_at_s},
        "shadow": {"method": "v4_single_judge", "status": status,
                   "at_s": at_s, "confidence": confidence,
                   "abstain": abstain},
        "dual": {"agreement": agreement,
                 "abstain_signal": abstain_signal},
    }


class FromShadowRecordTest(unittest.TestCase):
    def test_ok_consensus_adopted(self):
        d = decide_from_shadow_record(_record())
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 10.0)

    def test_single_judge_only_adopted(self):
        d = decide_from_shadow_record(_record(
            agreement="unknown", abstain_signal=None))
        self.assertEqual(d["method"], "v4")

    def test_disagreement_signal_falls_back(self):
        d = decide_from_shadow_record(_record(
            agreement="disagree", abstain_signal=True))
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertTrue(d["low_confidence"])

    def test_pending_falls_back(self):
        d = decide_from_shadow_record(_record(
            status="pending_judge", at_s=None, confidence=None,
            agreement="unknown", abstain_signal=None))
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["reason"], "v4_missing")

    def test_abstain_status_falls_back(self):
        d = decide_from_shadow_record(_record(
            status="abstain", abstain=True))
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["reason"], "v4_abstain")

    def test_error_status_falls_back(self):
        d = decide_from_shadow_record(_record(status="error"))
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)

    def test_empty_record_falls_back(self):
        d = decide_from_shadow_record(None)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertIsNone(d["at_s"])


class InvalidInputTest(unittest.TestCase):
    """监工探针回归：非法输入一律回退 B1，绝不抛错/绕过阈值。"""

    def test_confidence_nan_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0,
                             v4_confidence=math.nan, b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertTrue(d["low_confidence"])
        self.assertEqual(d["reason"], "v4_confidence_invalid")
        self.assertIsNone(d["confidence"])

    def test_confidence_above_one_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=1.5,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertTrue(d["low_confidence"])
        self.assertEqual(d["reason"], "v4_confidence_out_of_range")

    def test_confidence_negative_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=-0.1,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertTrue(d["low_confidence"])
        self.assertEqual(d["reason"], "v4_confidence_out_of_range")

    def test_confidence_inf_falls_back(self):
        d = decide_highlight(v4_onset_s=10.0,
                             v4_confidence=math.inf, b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["reason"], "v4_confidence_invalid")

    def test_onset_nan_falls_back(self):
        d = decide_highlight(v4_onset_s=math.nan, v4_confidence=0.9,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertEqual(d["reason"], "v4_onset_invalid")
        self.assertIsNone(d["onset_s"])

    def test_onset_negative_falls_back(self):
        d = decide_highlight(v4_onset_s=-5.0, v4_confidence=0.9,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertEqual(d["reason"], "v4_onset_invalid")

    def test_onset_zero_adopted(self):
        d = decide_highlight(v4_onset_s=0.0, v4_confidence=0.9,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 0.0)
        self.assertFalse(d["low_confidence"])

    def test_confidence_string_falls_back_no_raise(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence="high",
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertEqual(d["reason"], "v4_confidence_invalid")

    def test_onset_string_falls_back_no_raise(self):
        d = decide_highlight(v4_onset_s="soon", v4_confidence=0.9,
                             b1_at_s=20.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["reason"], "v4_onset_invalid")

    def test_b1_nan_at_s_none(self):
        d = decide_highlight(v4_onset_s=None, v4_confidence=None,
                             b1_at_s=math.nan)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertIsNone(d["at_s"])

    def test_b1_negative_at_s_none(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.1,
                             b1_at_s=-3.0)
        self.assertEqual(d["method"], "b1_fallback")
        self.assertIsNone(d["at_s"])

    def test_shadow_string_record_falls_back_no_raise(self):
        d = decide_from_shadow_record(
            {"shadow": "broken", "dual": "broken",
             "production": {"at_s": 20.0}})
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)

    def test_non_dict_record_falls_back_no_raise(self):
        for record in ("broken", 42, [("shadow", {})]):
            d = decide_from_shadow_record(record)
            self.assertEqual(d["method"], "b1_fallback")
            self.assertIsNone(d["at_s"])

    def test_record_string_confidence_falls_back(self):
        d = decide_from_shadow_record(_record(confidence="high"))
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["at_s"], 20.0)
        self.assertEqual(d["reason"], "v4_confidence_invalid")

    def test_record_nan_confidence_falls_back(self):
        d = decide_from_shadow_record(_record(confidence=math.nan))
        self.assertEqual(d["method"], "b1_fallback")
        self.assertEqual(d["reason"], "v4_confidence_invalid")

    def test_sentence_boundaries_skip_invalid_items(self):
        boundaries = [9.8, "bad", None, math.nan, -1.0,
                      {"start": "x", "end": 14.0},
                      ("bad", 20.0), object()]
        self.assertEqual(
            sentence_boundaries_from_segments(boundaries),
            [9.8, 14.0, 20.0])
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0,
                             sentence_boundaries=boundaries)
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 9.8)

    def test_peak_times_skip_invalid_items(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0,
                             peak_times_s=["bad", math.nan, -1.0,
                                           None, 10.6])
        self.assertEqual(d["at_s"], 10.6)
        self.assertTrue(d["peak_snapped"])

    def test_sentence_boundaries_non_list_no_raise(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0, sentence_boundaries=5)
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 10.0)

    def test_peak_times_non_list_no_raise(self):
        d = decide_highlight(v4_onset_s=10.0, v4_confidence=0.8,
                             b1_at_s=20.0, peak_times_s=5)
        self.assertEqual(d["method"], "v4")
        self.assertEqual(d["at_s"], 10.0)
        self.assertFalse(d["peak_snapped"])


if __name__ == "__main__":
    unittest.main()
