"""高光 v4 测试：子类型路由/span 化/分段配额/双判集成。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from editing.highlight_v4 import (build_packet_v4, merge_spans,
                                  oracle_coverage, parse_ranking_v4,
                                  quota_pool, render_prompt_v4,
                                  rerank_dual_judge, route_subtype,
                                  score_candidates_v4)


def clause(start, end, text, punct="", speaker=None):
    c = {"start": start, "end": end, "text": text, "punct": punct}
    if speaker is not None:
        c["speaker"] = speaker
    return c


def romance_segs(n=14, step=5.0):
    return [clause(2 + i * step, 4 + i * step,
                   f"爱情里第{i}个道理是真诚", "。") for i in range(n)]


class TestSpan(unittest.TestCase):
    def test_fragment_and_dangling_merge(self):
        segs = [clause(2, 3, "当的男生"),
                clause(3.2, 5, "是不爱你的", "。"),
                clause(10, 12, "因为他从来"),
                clause(12.2, 14, "没有用心过", "。"),
                clause(20, 23, "独立完整的一句话", "。")]
        spans = merge_spans(segs)
        texts = [s["text"] for s in spans]
        self.assertIn("当的男生是不爱你的", texts)
        self.assertIn("因为他从来没有用心过", texts)
        self.assertIn("独立完整的一句话", texts)

    def test_no_merge_across_speaker_or_pause(self):
        segs = [clause(2, 3, "短句", speaker=0),
                clause(3.2, 5, "对方的话", "。", speaker=1),
                clause(20, 21, "短句"),
                clause(24, 26, "停顿之后的话", "。")]
        spans = merge_spans(segs)
        self.assertEqual(len(spans), 4)


class TestRoute(unittest.TestCase):
    def test_lianmai_by_speakers(self):
        segs = [clause(2, 4, "你喜欢什么样的", "？", speaker=0),
                clause(5, 7, "我喜欢真诚的", "。", speaker=1)]
        subtype, sig = route_subtype("romantic", segs, 30)
        self.assertEqual(subtype, "lianmai_reaction")
        self.assertEqual(sig["speakers"], 2)

    def test_romance_thesis_by_desc_overlap(self):
        segs = [clause(2, 5, "这样的男生是不爱你的", "。"),
                clause(10, 13, "后面展开讲讲日常", "。")]
        subtype, _ = route_subtype(
            "romantic", segs, 30, desc="“这样的男生是不爱你的”")
        self.assertEqual(subtype, "romance_thesis_monologue")

    def test_romance_reading_and_close_and_humor(self):
        long_segs = [clause(i * 6 + 2, i * 6 + 5,
                            "这是一句很长的朗读文案讲的是爱情与人生选择",
                            "。") for i in range(6)]
        self.assertEqual(route_subtype("romantic", long_segs, 40)[0],
                         "romance_reading")
        short_segs = [clause(2, 4, "真诚才是必杀技", "！"),
                      clause(10, 12, "就这样吧", "。")]
        self.assertEqual(route_subtype("romantic", short_segs, 20)[0],
                         "romance_close_monologue")
        self.assertEqual(route_subtype("humor", short_segs, 20)[0],
                         "humor_contrast")


class TestQuota(unittest.TestCase):
    def test_quota_covers_segments_and_pool_size(self):
        scored = [{"onset_s": float(i * 4), "anchor_s": float(i * 4 + 2),
                   "proposition": f"句{i}", "score": 1 - i * 0.01}
                  for i in range(30)]
        pool = quota_pool(scored, 90)     # >60s 池 20、分 4 段
        self.assertEqual(len(pool), 20)
        self.assertEqual({c["segment_id"] for c in pool}, {0, 1, 2, 3})
        # 尾段候选（规则序靠后）靠配额进池
        self.assertTrue(any(c["onset_s"] >= 67.5 for c in pool))
        self.assertTrue(oracle_coverage(pool, 68.0))
        self.assertFalse(oracle_coverage(pool, 200.0))

    def test_score_v4_pool_and_subtype(self):
        r = score_candidates_v4(72, segments=romance_segs(),
                                category="romantic",
                                desc="“爱情里第3个道理是真诚”")
        self.assertEqual(r["subtype"], "romance_thesis_monologue")
        self.assertLessEqual(len(r["rerank_pool"]), 20)
        self.assertTrue(all("segment_id" in c for c in r["rerank_pool"]))


class TestPrompt(unittest.TestCase):
    def test_romance_prompt_no_thesis_ban_humor_keeps(self):
        r = score_candidates_v4(72, segments=romance_segs(),
                                category="romantic",
                                desc="“爱情里第3个道理是真诚”")
        packet, _ = build_packet_v4(r, duration_s=72,
                                    desc="“爱情里第3个道理是真诚”",
                                    seed=1)
        prompt = render_prompt_v4(packet)
        self.assertIn("双轨判读", prompt)
        self.assertNotIn("不得排第一", prompt)
        self.assertIn("labels", prompt)
        # 无 desc 消融标记
        packet2, _ = build_packet_v4(r, duration_s=72, desc=None, seed=1)
        self.assertTrue(packet2["desc_ablation"])
        humor_packet = dict(packet, subtype="humor_contrast")
        self.assertIn("不得排第一", render_prompt_v4(humor_packet))

    def test_parse_labels_validation(self):
        r = score_candidates_v4(72, segments=romance_segs(),
                                category="romantic")
        packet, _ = build_packet_v4(r, duration_s=72, seed=2)
        letters = [c["letter"] for c in packet["candidates"]]
        ok = parse_ranking_v4(
            {"ranking": letters, "confidence": 0.8, "abstain": False,
             "labels": {letters[0]: "立题"}}, packet)
        self.assertEqual(ok["labels"][letters[0]], "立题")
        with self.assertRaises(ValueError):
            parse_ranking_v4(
                {"ranking": letters, "labels": {"ZZ": "立题"}}, packet)


def judge_returning(order_fn, confidence=0.8, abstain=False):
    """order_fn(packet)->ranking letters。记录见到的 packet 顺序。"""
    seen = []

    def judge(packet, prompt):
        seen.append([c["onset_s"] for c in packet["candidates"]])
        return {"ranking": order_fn(packet), "confidence": confidence,
                "abstain": abstain, "top1_reason": "test"}
    judge.seen = seen
    return judge


def by_onset(packet, reverse=False):
    cands = sorted(packet["candidates"], key=lambda c: c["onset_s"],
                   reverse=reverse)
    return [c["letter"] for c in cands]


class TestDualJudge(unittest.TestCase):
    def setUp(self):
        self.result = score_candidates_v4(
            72, segments=romance_segs(), category="romantic")

    def test_consensus_independent_shuffle(self):
        ja = judge_returning(lambda p: by_onset(p))
        jb = judge_returning(lambda p: by_onset(p))
        out = rerank_dual_judge(self.result, ja, jb, duration_s=72,
                                seed=7)
        self.assertEqual(out["ensemble"]["decision"], "consensus")
        self.assertEqual(out["ensemble"]["judges_called"], 2)
        self.assertFalse(out["abstain"])
        # 独立打乱：两判读者见到的字母序不同（seed 不同）
        self.assertNotEqual(ja.seen[0], jb.seen[0])

    def test_mutual_top3_borda_low_consensus(self):
        def swap_top2(p):
            ranking = by_onset(p)
            ranking[0], ranking[1] = ranking[1], ranking[0]
            return ranking
        ja = judge_returning(lambda p: by_onset(p))
        jb = judge_returning(swap_top2)
        out = rerank_dual_judge(self.result, ja, jb, duration_s=72,
                                seed=7)
        self.assertEqual(out["ensemble"]["decision"],
                         "borda_low_consensus")
        self.assertFalse(out["abstain"])
        self.assertIn("low_consensus", out["abstain_reasons"])

    def test_hard_disagreement_third_judge_majority(self):
        ja = judge_returning(lambda p: by_onset(p))
        jb = judge_returning(lambda p: by_onset(p, reverse=True))
        jc = judge_returning(lambda p: by_onset(p))
        out = rerank_dual_judge(self.result, ja, jb, jc,
                                duration_s=72, seed=7)
        self.assertEqual(out["ensemble"]["decision"],
                         "third_judge_majority")
        self.assertEqual(out["ensemble"]["judges_called"], 3)

    def test_hard_disagreement_no_third_abstains(self):
        ja = judge_returning(lambda p: by_onset(p))
        jb = judge_returning(lambda p: by_onset(p, reverse=True))
        out = rerank_dual_judge(self.result, ja, jb, duration_s=72,
                                seed=7)
        self.assertTrue(out["abstain"])
        self.assertEqual(out["route_decision"], "recall_pool")

    def test_three_way_disagreement_abstains(self):
        def middle_first(p):
            ranking = by_onset(p)
            mid = ranking[len(ranking) // 2]
            return [mid] + [x for x in ranking if x != mid]
        ja = judge_returning(lambda p: by_onset(p))
        jb = judge_returning(lambda p: by_onset(p, reverse=True))
        jc = judge_returning(middle_first)
        out = rerank_dual_judge(self.result, ja, jb, jc,
                                duration_s=72, seed=7)
        self.assertEqual(out["ensemble"]["decision"],
                         "abstain_three_way_disagreement")
        self.assertTrue(out["abstain"])

    def test_single_failure_degrades_both_fail_fallback(self):
        def boom(packet, prompt):
            raise RuntimeError("judge down")
        jb = judge_returning(lambda p: by_onset(p))
        out = rerank_dual_judge(self.result, boom, jb, duration_s=72,
                                seed=7)
        self.assertEqual(out["ensemble"]["decision"],
                         "single_judge_degraded")
        out2 = rerank_dual_judge(self.result, boom, boom,
                                 duration_s=72, seed=7)
        self.assertEqual(out2["ensemble"]["decision"],
                         "fallback_rule_order")


if __name__ == "__main__":
    unittest.main()
