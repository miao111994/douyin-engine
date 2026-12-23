import unittest

from editing.highlight_v2 import (_percentile_prominence,
                                  backtrack_to_sentence, baseline_rms_peak,
                                  clauses_from_tokens, laugh_onsets,
                                  score_candidates, segments_from_tokens,
                                  text_features)

SEGS = [
    {"start": 2.0, "end": 6.0, "text": "今天天气不错我们出去走走吧", "punct": "。"},
    {"start": 10.0, "end": 14.0,
     "text": "懂得所有虚伪后依然保持真诚这才是必杀技", "punct": "。"},
    {"start": 20.0, "end": 23.0, "text": "你转个2699就行了", "punct": "。"},
    {"start": 24.0, "end": 26.0, "text": "哈哈哈哈笑死我了", "punct": "。"},
]


class TestV2(unittest.TestCase):
    def test_segments_from_tokens_times_not_invented(self):
        segs = segments_from_tokens(list("你好吗？走吧。"),
                                    [1.0, 1.2, 1.4, 1.6, 3.0, 3.2, 3.4])
        self.assertEqual(segs[0]["start"], 1.0)
        self.assertEqual(segs[0]["punct"], "？")
        self.assertEqual(segs[1]["start"], 3.0)

    def test_text_semantic_proposition_beats_filler(self):
        filler, _ = text_features(SEGS[0])
        prop, feats = text_features(SEGS[1])
        self.assertGreater(prop, filler)
        self.assertIn("contrast_flip", feats)
        self.assertIn("universal_claim", feats)

    def test_laugh_backtracks_to_previous_sentence(self):
        t, text, how = backtrack_to_sentence(24.5, SEGS)
        self.assertEqual(how, "clause_before_laugh")
        self.assertLessEqual(t, 24.5)
        # 无句可回溯时固定回溯并标注
        t2, _, how2 = backtrack_to_sentence(100.0, SEGS)
        self.assertEqual(how2, "fixed_backtrack_no_sentence")
        self.assertEqual(t2, 97.5)

    def test_laugh_onsets_need_sustained_run(self):
        series = [(float(i), 0.9 if i in (10, 11) else 0.1)
                  for i in range(30)]
        onsets = laugh_onsets(series)
        self.assertEqual(onsets[0][0], 10.0)
        single = [(float(i), 0.9 if i == 10 else 0.1) for i in range(30)]
        self.assertEqual(laugh_onsets(single), [])

    def test_fusion_romantic_ignores_loud_laugh(self):
        laugh_feat = [[i * 0.25, 0.2, 0.05, 0.9, 0.5] for i in range(120)]
        r = score_candidates(40, segments=SEGS,
                             rms=[(i * 0.5, 0.1) for i in range(80)],
                             frame_diff=[(i * 0.5, 1.0) for i in range(80)],
                             laugh_feat=laugh_feat, category="romantic")
        self.assertEqual(r["weights"]["laugh"], 0.0)
        self.assertIn("danmaku_audience", r["signals_missing"])
        self.assertTrue(r["candidates"])
        self.assertIn("proposition", r["candidates"][0])

    def test_no_position_prior_long_video(self):
        # 长视频高光可在 5% 处，旧 40-80% 先验会压死它，v2 不应
        segs = [{"start": 30.0, "end": 34.0,
                 "text": "真正的兄弟不仅有情义更有默契", "punct": "。"}]
        r = score_candidates(900, segments=segs, category="romantic")
        self.assertEqual(r["candidates"][0]["at_s"], 30.0)

    def test_baseline_skips_first_10pct(self):
        rms = [(1.0, 9.9), (20.0, 5.0), (30.0, 4.0), (40.0, 3.0)]
        self.assertEqual(baseline_rms_peak(rms, 100)[0], 20.0)


class TestV21Mechanisms(unittest.TestCase):
    """二轮机制回归：去饱和/分句/硬门（轨道 F/G），非同集调参断言。"""

    def test_clause_split_gap_and_fragment_merge(self):
        toks = list("你好兄弟，") + list("我第") + list("第一") + \
            list("见到你开始我的脑袋就空的")
        ts = [3.9, 4.1, 4.3, 4.5, 4.55, 4.56, 4.8, 5.52, 5.8] + \
            [6.3 + i * 0.2 for i in range(12)]
        clauses = clauses_from_tokens(toks, ts, "romantic")
        merged = [c for c in clauses if "见到你" in c["text"]]
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["start"], 4.56)  # 碎片首作 anchor

    def test_empty_punct_no_question_feature(self):
        # 回归："" in "？?" 为 True 的 bug 曾给无标点分句白送问句分
        _, feats = text_features({"start": 1, "end": 2,
                                  "text": "随便说说而已", "punct": ""})
        self.assertNotIn("question", feats)
        self.assertNotIn("exclamation", feats)

    def test_contrast_regex_no_false_flip(self):
        _, feats = text_features({"start": 1, "end": 2,
                                  "text": "因为不是自家兄弟", "punct": "，"})
        self.assertNotIn("contrast_flip", feats)
        _, feats2 = text_features({"start": 1, "end": 2,
                                   "text": "我们不是朋友吗", "punct": "？"})
        self.assertIn("contrast_flip", feats2)

    def test_specific_detail_gated(self):
        _, feats = text_features(SEGS[2])  # 纯数字过程句不单独得分
        self.assertNotIn("specific_detail", feats)

    def test_percentile_prominence_desaturated(self):
        pts = [(i * 0.5, 1.0 + (i % 7)) for i in range(40)]
        normed = _percentile_prominence(pts)
        vals = list(normed.values())
        self.assertLess(sum(v > 0.6 for v in vals) / len(vals), 0.35)
        self.assertEqual(min(vals), 0.0)

    def test_loud_visual_capped_and_no_signal_peak_with_text(self):
        rms = [(i * 0.5, 10.0 if i == 40 else 1.0) for i in range(80)]
        r = score_candidates(40, segments=SEGS, rms=rms, frame_diff=rms,
                             category="humor")
        for c in r["candidates"]:
            self.assertLessEqual(c["signals"]["loud"], 0.6)
            self.assertLessEqual(c["signals"]["visual"], 0.6)
            self.assertNotEqual(c["via"], "signal_peak")
            self.assertTrue(c["proposition"])

    def test_resonance_requires_text_or_laughter(self):
        # 纯 loud+visual 亮、文本弱 -> 共振 0
        segs = [{"start": 10.0, "end": 12.0, "text": "嗯嗯啊啊哦哦",
                 "punct": "。"}]
        rms = [(i * 0.5, 1.0) for i in range(80)]
        rms[20] = rms[21] = (10.0, 9.0)
        r = score_candidates(40, segments=segs, rms=rms, frame_diff=rms,
                             category="humor")
        self.assertEqual(r["candidates"][0]["resonance"], 0.0)

    def test_desc_anchor_earliest_and_gate(self):
        segs = [
            {"start": 2.0, "end": 3.0, "text": "我操长这么帅", "punct": "。"},
            {"start": 9.0, "end": 10.0, "text": "我长这么帅", "punct": "。"},
            {"start": 15.0, "end": 17.0,
             "text": "懂得所有虚伪才是必杀技", "punct": "。"}]
        r = score_candidates(20, segments=segs, category="humor",
                             desc="“长这么帅！”#搞笑")
        self.assertTrue(r["desc_anchor_hit"])
        self.assertEqual(r["candidates"][0]["at_s"], 2.0)  # 重复取首次

    def test_anchor_emphasis_separated(self):
        r = score_candidates(40, segments=SEGS, category="romantic")
        top = r["candidates"][0]
        self.assertEqual(top["anchor_s"], top["at_s"])
        self.assertGreaterEqual(top["emphasis_s"], top["anchor_s"])
        self.assertLessEqual(top["emphasis_s"] - top["anchor_s"], 0.81)

    def test_performance_laugh_onset_is_anchor(self):
        laugh_feat = [[i * 0.25, 0.2, 0.05, 0.1, 0.05] for i in range(120)]
        for i in range(40, 48):  # 10s 起持续笑声爆发
            laugh_feat[i] = [i * 0.25, 0.2, 0.05, 0.9, 0.5]
        r = score_candidates(40, segments=[], laugh_feat=laugh_feat,
                             category="performance")
        self.assertTrue(any(c["via"] == "laugh_onset"
                            for c in r["candidates"]))


if __name__ == "__main__":
    unittest.main()
