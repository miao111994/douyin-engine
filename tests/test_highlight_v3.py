"""高光 v3 机制测试：漏斗/NMS、完整性门控、去饱和、进展、说话人、弃权。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from editing.highlight_v3 import (apply_llm_ranking, assign_speakers,
                                  build_llm_packet, listwise_rerank,
                                  parse_llm_ranking, render_llm_prompt,
                                  rerank_llm, score_candidates_v3)


def clause(start, end, text, punct="", speaker=None):
    c = {"start": start, "end": end, "text": text, "punct": punct}
    if speaker is not None:
        c["speaker"] = speaker
    return c


class TestV3(unittest.TestCase):
    def test_anchor_is_payoff_completion(self):
        segs = [clause(2, 4, "今天天气不错"),
                clause(10, 13, "爱才是坚定的选择", "。"),
                clause(14, 15, "就这样吧")]
        r = score_candidates_v3(20, segments=segs, category="romantic")
        top = r["candidates"][0]
        self.assertEqual(top["onset_s"], 10)
        self.assertEqual(top["anchor_s"], 13)  # 完成点，非首 token

    def test_dangling_setup_cannot_beat_complete(self):
        # 首句立题命题词吃满但结尾悬空；后句收束完整
        segs = [clause(2, 5, "什么才是爱情因为"),
                clause(6, 9, "我们聊聊日常琐事"),
                clause(30, 33, "真诚才是必杀技", "！"),
                clause(34, 35, "就这样")]
        r = score_candidates_v3(40, segments=segs, category="romantic")
        self.assertNotEqual(r["candidates"][0]["proposition"],
                            "什么才是爱情因为")
        dangling = [c for c in r["candidates"] if c["dangling"]]
        for c in dangling:
            self.assertFalse(c["complete"])

    def test_desaturation_downweights_ubiquitous_feature(self):
        # 通篇 abstract 词：特征缩放应明显低于 1
        segs = [clause(i * 5 + 2, i * 5 + 4, f"爱情和喜欢第{i}句")
                for i in range(10)]
        r = score_candidates_v3(55, segments=segs, category="romantic")
        self.assertLess(r["feature_scale"].get("abstract_proposition", 1), 0.6)

    def test_progress_rewards_recurrence_close(self):
        segs = [clause(2, 5, "真诚才是必杀技"),
                clause(10, 13, "中间聊点别的日常"),
                clause(20, 23, "真诚才是真正的必杀技", "。"),
                clause(25, 26, "就这样吧")]
        r = score_candidates_v3(30, segments=segs, category="romantic")
        prog = {c["onset_s"]: c["signals"]["progress"]
                for c in r["candidates"]}
        if 20 in prog and 2 in prog:
            self.assertGreater(prog[20], prog[2])

    def test_funnel_windows_and_cross_peak_top3(self):
        segs = []
        for i in range(24):
            segs.append(clause(i * 5 + 2, i * 5 + 4,
                               "真诚才是必杀技" if i % 6 == 5
                               else f"日常聊天内容{i}"))
        r = score_candidates_v3(125, segments=segs, category="humor")
        self.assertGreater(len(r["windows"]), 1)
        wids = [c["window_id"] for c in r["candidates"]]
        self.assertEqual(len(wids), len(set(wids)))  # top3 跨峰

    def test_speaker_other_reaction_and_route(self):
        segs = [clause(2, 5, "你猜我带了什么", speaker=0),
                clause(6, 9, "她橡胶过敏", speaker=0),
                clause(9.5, 10.5, "哈哈哈绝了", speaker=1),
                clause(20, 23, "日常继续聊天", speaker=1)]
        r = score_candidates_v3(30, segments=segs, category="humor")
        self.assertEqual(r["route"], "lianmai_reaction")
        self.assertEqual(r["speaker_status"], "present")
        hit = [c for c in r["candidates"]
               if c["proposition"] == "她橡胶过敏"]
        if hit:
            self.assertEqual(
                hit[0]["speaker_detail"]["other_reaction"], 1.0)

    def test_speaker_missing_not_fabricated(self):
        segs = [clause(2, 5, "真诚才是必杀技", "。")]
        r = score_candidates_v3(20, segments=segs, category="romantic")
        self.assertEqual(r["speaker_status"], "missing")
        self.assertIn("speaker_diarization", r["signals_missing"])

    def test_abstain_routes_to_recall_pool(self):
        segs = [clause(2, 4, "嗯嗯啊啊"), clause(6, 8, "那个那个")]
        r = score_candidates_v3(20, segments=segs, category="humor",
                                rms=[(i * 0.5, 0.1 + (i % 7) * 0.05)
                                     for i in range(40)])
        self.assertTrue(r["abstain"])
        self.assertEqual(r["route_decision"], "recall_pool")
        self.assertTrue(r["recall_pool"])

    def test_desc_not_hard_gate(self):
        # desc 引号命中弱句不应硬门压过强完整候选
        segs = [clause(2, 4, "今天吃饭了吗"),
                clause(20, 23, "真诚才是必杀技", "！"),
                clause(24, 25, "就这样")]
        r = score_candidates_v3(30, segments=segs, category="romantic",
                                desc="“今天吃饭了吗”")
        self.assertEqual(r["candidates"][0]["proposition"],
                         "真诚才是必杀技")

    def test_rerank_complete_payoff_beats_dangling_setup(self):
        # 立题句文本强但悬空无反应；payoff 句有 setup 铺垫+反应收束
        segs = [clause(2, 5, "什么才是爱情因为"),
                clause(6, 8, "你觉得爱情是什么", "？"),
                clause(20, 23, "爱情就是坚定的选择", "。"),
                clause(23.5, 24.5, "哈哈哈绝了"),
                clause(30, 33, "日常聊天继续啊")]
        r = score_candidates_v3(40, segments=segs, category="romantic",
                                rerank=True)
        self.assertTrue(r["rerank_pool"])
        self.assertEqual(r["rerank_pool"][0]["proposition"],
                         "爱情就是坚定的选择")
        top = r["candidates"][0]
        self.assertIn("rerank_dims", top)
        self.assertGreater(top["rerank_dims"]["completeness"], 0.4)
        self.assertTrue(top["pairwise_vs"])  # 逐对对比可审计

    def test_rerank_pool_capped_12_and_dims_explicit(self):
        segs = [clause(i * 4 + 2, i * 4 + 4, f"第{i}句日常内容啊", "。")
                for i in range(20)]
        r = score_candidates_v3(90, segments=segs, category="humor",
                                rerank=True)
        self.assertLessEqual(len(r["rerank_pool"]), 12)
        dims = r["rerank_pool"][0]["rerank_dims"]
        self.assertEqual(set(dims), {"completeness", "setup_support",
                                     "closure", "reaction", "progress",
                                     "text", "specificity"})

    def test_listwise_rerank_direct(self):
        clauses = [clause(2, 5, "铺垫问题是什么", "？"),
                   clause(6, 9, "这就是最终答案", "。"),
                   clause(9.5, 10.5, "哈哈哈")]
        pool = [{"clause_idx": 0, "onset_s": 2, "anchor_s": 5,
                 "score": 0.9, "dangling": True, "evidence": [],
                 "signals": {"completeness": 0.2, "reaction": 0.0,
                             "progress": 0.0, "text": 0.8}},
                {"clause_idx": 1, "onset_s": 6, "anchor_s": 9,
                 "score": 0.4, "dangling": False,
                 "evidence": ["reaction_after", "pause_after"],
                 "signals": {"completeness": 0.8, "reaction": 0.5,
                             "progress": 0.3, "text": 0.4}}]
        out = listwise_rerank(pool, clauses)
        self.assertEqual(out[0]["clause_idx"], 1)  # 完整 payoff 胜高分悬空

    def _llm_result(self):
        segs = [clause(2, 5, "什么才是爱情因为"),
                clause(6, 8, "你觉得爱情是什么", "？"),
                clause(20, 23, "爱情就是坚定的选择", "。"),
                clause(23.5, 24.5, "哈哈哈绝了"),
                clause(30, 33, "日常聊天继续啊"),
                clause(40, 43, "真诚才是必杀技", "！"),
                clause(44, 45, "就这样")]
        return score_candidates_v3(50, segments=segs, category="romantic",
                                   rerank=True)

    def test_llm_packet_anonymized_no_scores(self):
        r = self._llm_result()
        packet, mapping = build_llm_packet(r, duration_s=50, seed=7)
        blob = str(packet)
        for leak in ("score", "rerank_rank", "clause_idx", "window_id"):
            self.assertNotIn(leak, blob)     # 规则分/排名/内部字段不进包
        letters = [c["letter"] for c in packet["candidates"]]
        self.assertEqual(len(letters), len(set(letters)))
        self.assertEqual(set(letters), set(mapping["letters"]))
        packet2, _ = build_llm_packet(r, duration_s=50, seed=7)
        self.assertEqual(packet, packet2)    # seed 可复现打乱
        prompt = render_llm_prompt(packet)
        self.assertIn("payoff", prompt)
        self.assertNotIn("rerank_rank", prompt)

    def test_parse_llm_ranking_strict(self):
        r = self._llm_result()
        packet, _ = build_llm_packet(r, duration_s=50, seed=7)
        letters = [c["letter"] for c in packet["candidates"]]
        raw = "判读如下：\n```json\n" + str(
            {"ranking": letters[::-1], "confidence": 0.8,
             "abstain": False, "top1_reason": "收束完整"}
        ).replace("'", '"').replace("False", "false") + "\n```"
        parsed = parse_llm_ranking(raw, packet)
        self.assertEqual(parsed["ranking"], letters[::-1])
        self.assertEqual(parsed["confidence"], 0.8)
        for bad in ({"ranking": letters[:-1]},                    # 缺失
                    {"ranking": letters + [letters[0]]},          # 重复
                    {"ranking": ["Z"] + letters[1:]},             # 未知
                    {"ranking": letters, "confidence": 1.5},      # 越界
                    {"ranking": letters, "abstain": "yes"}):      # 非布尔
            with self.assertRaises(ValueError):
                parse_llm_ranking(bad, packet)

    def test_apply_llm_ranking_reorders_and_abstain_aligns(self):
        r = self._llm_result()
        packet, mapping = build_llm_packet(r, duration_s=50, seed=7)
        target = [k for k, v in mapping["letters"].items()
                  if v["proposition"] == "真诚才是必杀技"][0]
        rest = [c["letter"] for c in packet["candidates"]
                if c["letter"] != target]
        parsed = parse_llm_ranking(
            {"ranking": [target] + rest, "confidence": 0.9,
             "abstain": False, "top1_reason": "命题收束"}, packet)
        out = apply_llm_ranking(r, packet, mapping, parsed)
        self.assertEqual(out["candidates"][0]["proposition"],
                         "真诚才是必杀技")
        self.assertEqual(out["llm"]["status"], "applied")
        self.assertFalse(out["abstain"])
        # LLM 弃权 → recall_pool；低置信同理
        for payload, reason in (
                ({"ranking": [target] + rest, "confidence": 0.9,
                  "abstain": True}, "llm_abstain"),
                ({"ranking": [target] + rest, "confidence": 0.3,
                  "abstain": False}, "llm_low_confidence")):
            out = apply_llm_ranking(
                r, packet, mapping, parse_llm_ranking(payload, packet))
            self.assertTrue(out["abstain"])
            self.assertEqual(out["route_decision"], "recall_pool")
            self.assertIn(reason, out["abstain_reasons"])

    def test_llm_confident_clears_rule_margin(self):
        r = self._llm_result()
        r["abstain"] = True
        r["abstain_reasons"] = ["margin_too_small", "best_score_low"]
        packet, mapping = build_llm_packet(r, duration_s=50, seed=7)
        letters = [c["letter"] for c in packet["candidates"]]
        out = apply_llm_ranking(r, packet, mapping, parse_llm_ranking(
            {"ranking": letters, "confidence": 0.85, "abstain": False},
            packet))
        self.assertFalse(out["abstain"])
        self.assertEqual(out["route_decision"], "定秒")

    def test_rerank_llm_fallback_on_judge_failure(self):
        r = self._llm_result()
        rule_top = r["candidates"][0]["proposition"]
        out = rerank_llm(r, lambda p, prompt: "不是JSON",
                         duration_s=50, seed=7)
        self.assertEqual(out["llm"]["status"], "fallback")
        self.assertIn("error", out["llm"])
        self.assertEqual(out["candidates"][0]["proposition"], rule_top)

        def boom(packet, prompt):
            raise RuntimeError("agent 超时")
        out = rerank_llm(r, boom, duration_s=50, seed=7)
        self.assertEqual(out["llm"]["status"], "fallback")
        self.assertEqual(out["candidates"][0]["proposition"], rule_top)

    def test_rerank_llm_end_to_end_judge_sees_no_scores(self):
        r = self._llm_result()
        seen = {}

        def judge(packet, prompt):
            seen["packet"] = packet
            letters = [c["letter"] for c in packet["candidates"]]
            return {"ranking": letters, "confidence": 0.8,
                    "abstain": False, "top1_reason": "ok"}
        out = rerank_llm(r, judge, duration_s=50, seed=7)
        self.assertEqual(out["llm"]["status"], "applied")
        self.assertNotIn("score", str(seen["packet"]))
        self.assertTrue(all("llm_rank" in c for c in out["candidates"]))

    def test_assign_speakers_overlap(self):
        segs = [clause(0, 5, "甲说话"), clause(5, 10, "乙说话")]
        turns = [{"start": 0, "end": 5.2, "speaker": 0},
                 {"start": 5.2, "end": 10, "speaker": 1}]
        out = assign_speakers(segs, turns)
        self.assertEqual([c["speaker"] for c in out], [0, 1])


if __name__ == "__main__":
    unittest.main()
