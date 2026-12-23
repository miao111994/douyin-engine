"""hook_score v4 合成单元测试（不读任何真值/标签）。"""
import inspect
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine.editing.hook import (score_hook, truncate_segments, clean_desc,
                                 genericity, challenge_clarity, execution_signal,
                                 load_opening_ocr, load_opening_ocr_segments,
                                 classify_ocr_segment, asr_fragment_info,
                                 text_features, predict_manifest,
                                 HOOK_PRESENT_THRESHOLD)

ALL = ["desc", "opening_asr", "audio", "visual"]


class TestHookScore(unittest.TestCase):
    def test_strong_proposition_beats_weak_chat(self):
        strong = score_hook(desc="我可以错过任何人，唯独不想错过你",
                            genre="romance", opening_text="",
                            sensory=0.3, signals_present=ALL)
        weak = score_hook(desc="今天随便聊聊日常", genre="romance",
                          opening_text="嗯那个就是然后", sensory=0.3,
                          signals_present=ALL)
        self.assertGreater(strong["hook_score"], weak["hook_score"] + 20)
        self.assertEqual(strong["onset_s"], 0.0)

    def test_sensory_alone_cannot_make_strong_hook(self):
        r = score_hook(desc="", genre="humor", opening_text="",
                       sensory=1.0, signals_present=["audio", "visual"],
                       signals_missing=["desc", "opening_asr"])
        self.assertLess(r["hook_score"], 40)
        self.assertIn(r["hook_type"], ("视觉异常", "无明确钩子"))

    def test_no_desc_ablation_drops_when_desc_carries_hook(self):
        r = score_hook(desc="最伤人的不是离开，是承诺只有听的人记得",
                       genre="romance", opening_text="大家好",
                       sensory=0.2, signals_present=ALL)
        self.assertLess(r["hook_score_no_desc"], r["hook_score"])

    def test_question_hook_type_and_onset_from_transcript(self):
        pairs = [("你", 0.2), ("为什么", 0.6), ("不", 1.0), ("说话", 1.4)]
        r = score_hook(desc=None, genre="humor",
                       opening_text="你为什么不说话", opening_pairs=pairs,
                       sensory=0.4, signals_present=["opening_asr", "audio"],
                       signals_missing=["desc", "visual"])
        self.assertEqual(r["hook_type"], "疑问悬念")
        self.assertIsNotNone(r["onset_s"])
        self.assertLessEqual(r["onset_s"], 3.0)

    def test_challenge_type(self):
        r = score_hook(desc="憋笑挑战，笑出声就输了", genre="humor",
                       opening_text="", sensory=0.5, signals_present=ALL)
        self.assertEqual(r["hook_type"], "挑战规则")

    def test_weak_opening_onset_null(self):
        r = score_hook(desc="#日常 #生活", genre="mixed",
                       opening_text="嗯啊哦", sensory=0.1,
                       signals_present=ALL)
        self.assertIsNone(r["onset_s"])
        self.assertEqual(r["hook_type"], "无明确钩子")

    def test_score_bounds_and_fields(self):
        r = score_hook(desc="3秒内敢不敢挑战？输了就离开！", genre="humor",
                       opening_text="敢不敢来挑战", sensory=0.9,
                       signals_present=ALL)
        self.assertTrue(0 <= r["hook_score"] <= 100)
        self.assertTrue(0 <= r["hook_score_no_desc"] <= 100)
        for v in r["subscores"].values():
            self.assertTrue(0 <= v <= 1)
        for v in r["penalties"].values():
            self.assertTrue(0 <= v <= 1)
        self.assertTrue(r["evidence"])

    def test_missing_signals_reported_not_zeroed(self):
        r = score_hook(desc=None, genre="romance", opening_text="",
                       sensory=None, signals_present=[],
                       signals_missing=["desc", "opening_asr", "audio", "visual"])
        self.assertEqual(r["confidence"], "low")
        self.assertEqual(len(r["signals_missing"]), 4)
        self.assertLess(r["hook_score"], 40)

    def test_truncate_segments_never_crosses_3s(self):
        segs = [{"start": 0.0, "end": 10.0, "text": "前三秒之后的内容",
                 "tokens": ["前", "三", "秒", "之", "后"],
                 "timestamps": [0.5, 1.5, 2.9, 3.5, 4.5]}]
        text, pairs = truncate_segments(segs)
        self.assertEqual(text, "前三秒")
        self.assertTrue(all(t <= 3.0 for _, t in pairs))

    def test_clean_desc_strips_hashtags(self):
        self.assertIn("憋笑挑战", clean_desc("#憋笑挑战"))

    # ---- v2 新增：隐含语义 / 数字条件化 / 无 desc 开场 ----
    def test_implicit_relation_identity_no_desc(self):
        r = score_hook(desc=None, genre="romance",
                       opening_text="你是我心尖尖上的人呐", sensory=0.3,
                       signals_present=["opening_asr", "audio", "visual"],
                       signals_missing=["desc"])
        self.assertGreaterEqual(r["hook_score_no_desc"], 40)
        self.assertIsNotNone(r["onset_s"])

    def test_relation_boundary_conflict(self):
        r = score_hook(desc="朋友而已，是我越界了", genre="romance",
                       opening_text="", sensory=0.3, signals_present=ALL)
        self.assertEqual(r["hook_type"], "冲突反差")
        self.assertGreaterEqual(r["hook_score"], 40)

    def test_pure_numbers_and_codes_not_specificity(self):
        r = score_hook(desc="798 798 798 #798穿搭FY681186 @someone123",
                       genre="humor", opening_text="", sensory=0.5,
                       signals_present=ALL)
        self.assertEqual(r["subscores"]["specificity"], 0.0)
        self.assertLess(r["hook_score"], 40)
        self.assertEqual(r["hook_type"], "无明确钩子")

    def test_meaningful_number_needs_context(self):
        bare = score_hook(desc="798", genre="humor", opening_text="",
                          sensory=0.3, signals_present=ALL)
        cond = score_hook(desc=None, genre="humor",
                          opening_text="再刷2万我就认输", sensory=0.3,
                          signals_present=ALL)
        self.assertGreater(cond["hook_score"], bare["hook_score"] + 30)

    def test_deviation_from_normal_is_conflict(self):
        r = score_hook(desc=None, genre="mixed",
                       opening_text="你平时也不这么穿啊", sensory=0.3,
                       signals_present=ALL)
        self.assertEqual(r["hook_type"], "冲突反差")
        self.assertGreaterEqual(r["hook_score_no_desc"], 40)

    def test_narrative_setup_unfinished_no_desc(self):
        r = score_hook(desc=None, genre="romance",
                       opening_text="我记得以前有个女的跟我直播播完之后",
                       sensory=0.3, signals_present=ALL)
        self.assertGreaterEqual(r["hook_score_no_desc"], 40)
        self.assertEqual(r["hook_type"], "延迟揭示")

    def test_lyrics_without_proposition_stay_low(self):
        r = score_hook(desc=None, genre="humor",
                       opening_text="有街头胭脂色是山白雪沾红",
                       sensory=0.8, signals_present=ALL)
        self.assertLess(r["hook_score"], 40)

    def test_filler_unfinished_not_hook(self):
        r = score_hook(desc="今天随便聊聊日常", genre="mixed",
                       opening_text="嗯那个就是然后", sensory=0.3,
                       signals_present=ALL)
        self.assertLess(r["hook_score"], 40)
        self.assertIsNone(r["onset_s"])

    def test_sensory_gating_with_weak_semantics(self):
        r = score_hook(desc=None, genre="humor", opening_text="大家好",
                       sensory=1.0, signals_present=ALL)
        self.assertLess(r["hook_score"], 40)

    def test_desc_opening_corroboration_boosts(self):
        alone = score_hook(desc="我不敢说我舍不得你离开", genre="romance",
                           opening_text="大家好欢迎", sensory=0.3,
                           signals_present=ALL)
        corr = score_hook(desc="我不敢说我舍不得你离开", genre="romance",
                          opening_text="我不敢说我舍不得", sensory=0.3,
                          signals_present=ALL)
        self.assertGreater(corr["hook_score"], alone["hook_score"])

    def test_hashtag_downweighted_vs_main_clause(self):
        tag = score_hook(desc="#憋笑挑战", genre="humor", opening_text="",
                         sensory=0.3, signals_present=ALL)
        main = score_hook(desc="憋笑挑战，笑出声就输了", genre="humor",
                          opening_text="", sensory=0.3, signals_present=ALL)
        self.assertLess(tag["hook_score"], main["hook_score"])

    # ---- v3 新增：去鸡汤 / humor 执行 / OCR / 存在阈值 ----
    def test_generic_soup_downweighted_vs_concrete_scene(self):
        soup = score_hook(
            desc="真正适合你的人，不是那个爱而不得的人，而是在你人生低谷的时候，还愿意陪着你一起走的人",
            genre="romance", opening_text="", sensory=0.3, signals_present=ALL)
        concrete = score_hook(
            desc="给杭州的朋友做了顿饭，他对我做的红烧肉赞不绝口",
            genre="romance", opening_text="", sensory=0.3, signals_present=ALL)
        self.assertGreater(soup["desc_genericity"], 0.5)
        self.assertLess(soup["subscores"]["specificity"], 0.4)
        self.assertLess(soup["hook_score"], concrete["hook_score"])

    def test_concrete_relation_scene_kept(self):
        r = score_hook(desc="陈泽老师冷静，他昨晚又不回消息了",
                       genre="romance", opening_text="", sensory=0.3,
                       signals_present=ALL)
        self.assertLess(r["desc_genericity"], 0.5)
        self.assertGreaterEqual(r["hook_score"], HOOK_PRESENT_THRESHOLD)
        self.assertTrue(r["hook_present"])

    def test_genericity_concrete_anchor_reduces(self):
        g1, c1 = genericity("真正适合你的人是愿意陪你走下去的人")
        g2, c2 = genericity("真正适合你的人，是昨晚在杭州陪你吃红烧肉的人")
        self.assertGreater(c2, c1)
        self.assertLess(g2, g1)

    def test_humor_execution_gated_by_challenge_clarity(self):
        base = score_hook(desc="憋笑挑战第二关，你能憋住吗", genre="humor",
                          opening_text="", sensory=0.3, signals_present=ALL,
                          execution={"audio_dynamics": 0.0, "visual_motion": 0.0})
        execd = score_hook(desc="憋笑挑战第二关，你能憋住吗", genre="humor",
                           opening_text="哈哈", sensory=0.3, signals_present=ALL,
                           execution={"audio_dynamics": 0.9, "visual_motion": 0.8,
                                      "laugh": 0.9})
        self.assertGreater(execd["hook_score"], base["hook_score"])
        self.assertGreater(execd["execution_signal"], base["execution_signal"])
        # 无规则命题时执行信号被门控压低，感官不能单独成钩
        self.assertLess(execution_signal({"audio_dynamics": 1.0}, 0.0),
                        execution_signal({"audio_dynamics": 1.0}, 1.0))
        no_rule = score_hook(desc="", genre="humor", opening_text="",
                             sensory=1.0, signals_present=ALL,
                             execution={"audio_dynamics": 1.0, "visual_motion": 1.0})
        self.assertLess(no_rule["hook_score"], HOOK_PRESENT_THRESHOLD)

    def test_challenge_clarity_levels(self):
        self.assertEqual(challenge_clarity("日常聊天"), 0.0)
        self.assertGreater(challenge_clarity("憋笑挑战，笑出声就输了"), 0.9)
        self.assertLess(challenge_clarity("挑战"), challenge_clarity("憋笑挑战不能笑"))

    def test_ocr_opening_semantics_and_no_desc(self):
        r = score_hook(desc=None, genre="romance", opening_text="大家好",
                       ocr_text="朋友而已，是我越界了",
                       ocr_pairs=[("朋友而已，是我越界了", 0.4)],
                       sensory=0.3, signals_present=ALL)
        self.assertGreaterEqual(r["hook_score_no_desc"], HOOK_PRESENT_THRESHOLD)
        self.assertEqual(r["onset_s"], 0.4)
        self.assertTrue(any("OCR" in e for e in r["evidence"]))

    def test_ocr_loader_filters_after_3s_and_dedupes(self):
        # v4 语义：load_opening_ocr 只返回命题段，重复帧去重，>3s 丢弃。
        row = {"sample_id": "x",
               "ocr_pairs": [["你为什么不回我消息", 0.5],
                             ["你为什么不回我消息", 1.0],
                             ["三秒后才出现的话", 3.5]]}
        text, pairs = load_opening_ocr(".", row)
        self.assertEqual(text, "你为什么不回我消息")
        self.assertEqual(pairs, [("你为什么不回我消息", 0.5)])

    def test_onset_type_consistency_and_present_flag(self):
        r = score_hook(desc="命题金句式开场你为什么不说话", genre="mixed",
                       opening_text="", sensory=0.3, signals_present=ALL)
        if r["hook_type"] != "无明确钩子":
            self.assertIsNotNone(r["onset_s"])
        self.assertEqual(r["hook_present"],
                         r["hook_score"] >= HOOK_PRESENT_THRESHOLD
                         and r["onset_s"] is not None)


class TestHookV4Mechanisms(unittest.TestCase):
    """v4：OCR 命题/噪声分类、中央标题、ASR 碎片门控、来源内校准。"""

    HUD = [
        {"text": "CNUID:184473713329740063492_20261221", "ts": 0.5, "region": "top"},
        {"text": "PLAYERID 4HID:184473713329740063492", "ts": 0.5, "region": "bottom"},
        {"text": "DICH-1战术头盔", "ts": 1.5, "region": "bottom"},
        {"text": "安全箱：7/9", "ts": 1.5, "region": "bottom"},
        {"text": "[世界]路人甲：有一起玩的吗？", "ts": 1.5, "region": "top"},
        {"text": "命中0次0伤害被击中2次86伤害剩0HP", "ts": 2.5, "region": "top"},
        {"text": "04:33/04:36", "ts": 2.5, "region": "top"},
        {"text": "528040 房间号", "ts": 2.5, "region": "top"},
        {"text": "开始游戏", "ts": 2.5, "region": "bottom"},
    ]

    def test_ocr_classifier_interface_noise(self):
        for seg in self.HUD:
            c = classify_ocr_segment(seg["text"], seg["region"])
            self.assertEqual(c["label"], "noise", seg)
        self.assertEqual(classify_ocr_segment("bilibili", "bottom")["label"], "noise")
        self.assertEqual(classify_ocr_segment("订阅走一走，幸福到永久", "top")["label"],
                         "noise")
        self.assertEqual(classify_ocr_segment("路人甲：监狱来一个", "top")["label"],
                         "noise")  # 聊天行
        self.assertEqual(
            classify_ocr_segment("你为什么不回我消息", "top", kind="danmaku")["label"],
            "noise")  # 类型元数据优先

    def test_ocr_classifier_proposition_and_center_title(self):
        self.assertEqual(
            classify_ocr_segment("你为什么不回我消息", "bottom")["label"],
            "proposition")
        self.assertEqual(
            classify_ocr_segment("我说：不让你开车", "bottom")["label"],
            "proposition")  # 带谓词冒号不是聊天行
        # 中央标题区：短标题也算命题（作者叠加），且标记 center。
        c = classify_ocr_segment("那些浪漫到骨子里的情话", "center")
        self.assertEqual((c["label"], c["center"]), ("proposition", True))
        c = classify_ocr_segment("祖师爷的撩妹语录", None, kind="title")
        self.assertEqual((c["label"], c["center"]), ("proposition", True))
        # 中央区硬噪声仍是噪声。
        self.assertEqual(
            classify_ocr_segment("CNUID:123456789012", "center")["label"], "noise")
        # 短名词短语不确定，不单独成命题。
        self.assertEqual(classify_ocr_segment("鱼腥草", "bottom")["label"],
                         "uncertain")

    def test_hud_ocr_cannot_push_specificity_or_clarity(self):
        r = score_hook(desc=None, genre="mixed", opening_text="",
                       ocr_segments=self.HUD, sensory=0.8, signals_present=ALL)
        self.assertEqual(r["ocr_classification"]["noise"], len(self.HUD))
        self.assertEqual(r["subscores"]["specificity"], 0.0)
        self.assertEqual(r["subscores"]["clarity"], 0.0)
        self.assertLess(r["hook_score"], HOOK_PRESENT_THRESHOLD)
        self.assertEqual(r["hook_type"], "无明确钩子")

    def test_interface_dominance_gate_and_center_exemption(self):
        line = {"text": "为何挽回要赶在冬天来之前", "ts": 0.5, "region": "bottom"}
        alone = score_hook(desc=None, genre="romance", opening_text="",
                           ocr_segments=[line], sensory=0.3, signals_present=ALL)
        buried = score_hook(desc=None, genre="romance", opening_text="",
                            ocr_segments=[line] + self.HUD, sensory=0.3,
                            signals_present=ALL)
        self.assertLess(buried["ocr_classification"]["gate_factor"], 0.6)
        self.assertLess(buried["hook_score"], alone["hook_score"])
        # 同一句放中央标题区：不受界面占比门控。
        centered = score_hook(
            desc=None, genre="romance", opening_text="",
            ocr_segments=[{**line, "region": "center"}] + self.HUD,
            sensory=0.3, signals_present=ALL)
        self.assertEqual(centered["ocr_classification"]["center"], 1)
        self.assertGreater(centered["hook_score"], buried["hook_score"])

    def test_center_title_counts_in_no_desc_ablation(self):
        r = score_hook(
            desc=None, genre="romance", opening_text="嗯啊",
            ocr_segments=[{"text": "朋友而已，是我越界了", "ts": 0.0,
                           "region": "center"}],
            sensory=0.3, signals_present=ALL)
        self.assertGreaterEqual(r["hook_score_no_desc"], HOOK_PRESENT_THRESHOLD)
        self.assertTrue(any("中央标题" in e for e in r["evidence"]))

    def test_asr_fragment_question_gated(self):
        for frag_text in ("什么意思啊？", "真想笑啊。", "我我很我"):
            r = score_hook(desc=None, genre="mixed", opening_text=frag_text,
                           opening_pairs=[(frag_text, 0.5)], sensory=0.8,
                           signals_present=ALL)
            self.assertTrue(r["asr_fragment"], frag_text)
            self.assertLess(r["hook_score"], HOOK_PRESENT_THRESHOLD, frag_text)
            self.assertNotEqual(r["hook_type"], "疑问悬念", frag_text)
        self.assertTrue(asr_fragment_info("什么意思啊")["fragment"])
        # 完整疑问句不门控。
        r = score_hook(desc=None, genre="romance",
                       opening_text="你为什么不回我消息",
                       opening_pairs=[("你为什么", 0.3), ("不回我消息", 1.0)],
                       sensory=0.3, signals_present=ALL)
        self.assertFalse(r["asr_question_gated"])
        self.assertGreaterEqual(r["hook_score"], HOOK_PRESENT_THRESHOLD)

    def test_asr_garbled_clarity_capped(self):
        f = text_features("我我我我我我我我", "mixed", source="asr")
        self.assertLessEqual(f["clarity"], 0.45)
        self.assertEqual(f["specificity"], 0.0)

    def test_loader_pairs_format_keeps_timestamps_and_region(self):
        # {sample_id,text,pairs} 聚合行：按 pairs 解析，整段不记 t=0。
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "opening-ocr.jsonl"
            p.write_text(json.dumps({
                "sample_id": "s1",
                "text": "聚合文本不应整段记零秒 朋友而已是我越界了",
                "pairs": [{"text": "朋友而已，是我越界了", "ts": 2.5,
                           "region": "center", "confidence": 0.95},
                          {"text": "CNUID:123456789012", "ts": 0.5,
                           "region": "top"}]}, ensure_ascii=False) + "\n",
                encoding="utf-8")
            row = {"sample_id": "s1", "ocr_paths": ["opening-ocr.jsonl"]}
            segs = load_opening_ocr_segments(td, row)
            self.assertEqual(len(segs), 2)
            self.assertEqual(segs[0]["ts"], 2.5)
            self.assertEqual(segs[0]["region"], "center")
            text, pairs = load_opening_ocr(td, row)
            self.assertEqual(text, "朋友而已，是我越界了")
            self.assertEqual(pairs, [("朋友而已，是我越界了", 2.5)])

    def test_no_source_parameter_or_bonus(self):
        # 来源内校准：score_hook 不接收 source，来源无法硬编码加分。
        self.assertNotIn("source", inspect.signature(score_hook).parameters)
        # desc 仅凭存在/弱文本不显著加分。
        kw = dict(genre="romance", opening_text="朋友而已，是我越界了",
                  sensory=0.3, signals_present=ALL)
        none = score_hook(desc=None, **kw)["hook_score"]
        weak = score_hook(desc="日常记录分享生活", **kw)["hook_score"]
        self.assertLess(abs(weak - none), 5)

    def test_within_source_percentile_batch(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [
                {"sample_id": "a1", "genre": "romance", "source": "src_a",
                 "desc": "朋友而已，是我越界了", "source_path": "x/a1.mp4"},
                {"sample_id": "a2", "genre": "romance", "source": "src_a",
                 "desc": "日常记录", "source_path": "x/a2.mp4"},
                {"sample_id": "b1", "genre": "romance", "source": "src_b",
                 "desc": "朋友而已，是我越界了", "source_path": "x/b1.mp4"},
            ]
            man = Path(td) / "manifest.jsonl"
            man.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                                     for r in rows) + "\n", encoding="utf-8")
            out = predict_manifest(td, str(man), str(Path(td) / "out.jsonl"))
            by_id = {r["sample_id"]: r for r in out}
            # 同内容跨来源原始分相同（无来源加分）。
            self.assertEqual(by_id["a1"]["hook_score"], by_id["b1"]["hook_score"])
            # 百分位只在来源批次内：a1 高于 a2，单条批次 b1 为 0.5。
            self.assertGreater(by_id["a1"]["within_source_percentile"],
                               by_id["a2"]["within_source_percentile"])
            self.assertEqual(by_id["b1"]["within_source_percentile"], 0.5)
            self.assertEqual(by_id["a1"]["source_group"], "src_a")

    def test_enumeration_and_reveal_promise(self):
        r = score_hook(desc=None, genre="romance", opening_text="",
                       ocr_segments=[
                           {"text": "2.发誓可以，发朋友圈不行", "ts": 0.5,
                            "region": "bottom"},
                           {"text": "3.买花要买塑料的，下次接着用", "ts": 1.5,
                            "region": "bottom"}],
                       sensory=0.3, signals_present=ALL)
        self.assertGreaterEqual(r["hook_score_no_desc"], HOOK_PRESENT_THRESHOLD)

    def test_dream_compound_not_emotion_predicate(self):
        dream = score_hook(desc="他说要追逐自己的梦想", genre="romance",
                           opening_text="", sensory=0.3, signals_present=ALL)
        miss = score_hook(desc="他说他真的想你了", genre="romance",
                          opening_text="", sensory=0.3, signals_present=ALL)
        self.assertLess(dream["hook_score"], miss["hook_score"])

    def test_no_sample_id_hardcoding(self):
        src = (Path(__file__).resolve().parents[1] / "editing" / "hook.py") \
            .read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"BV[0-9A-Za-z]{8,}", src))
        self.assertIsNone(re.search(r"(?<![\d.])\d{10,}(?![\d.])", src))


if __name__ == "__main__":
    unittest.main()
