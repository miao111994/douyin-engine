import unittest
from types import SimpleNamespace

from editing.title_templates import (STYLE_POOL, apply_to_spec,
                                     format_variants_md,
                                     render_title_variants, validate_title)

ROMANCE_SLOTS = {"原话": "我要嫁给那个人", "人物": "志龙", "她": "她",
                 "事件": "我妈二婚嫁给了爱情", "场景": "重组家庭",
                 "人": "爱人", "情绪词": "安全感", "时间": "在一起第五年",
                 "他": "他", "细节": "先给她剥虾", "tags": ["浪漫", "情侣日常"]}
HUMOR_SLOTS = {"反常细节": "没有小数点", "原话": "吃他个20个又能咋的",
               "否认": "不能吃辣", "真相": "辣椒油一口闷", "tags": ["搞笑日常"]}


class TitleTemplatesTest(unittest.TestCase):
    def test_romance_three_cross_hook(self):
        vs = render_title_variants("romance", ROMANCE_SLOTS)
        self.assertEqual(len(vs), 3)
        self.assertEqual(vs[0].role, "主推")
        self.assertGreaterEqual(len({v.hook for v in vs}), 2)
        self.assertEqual(len({v.style for v in vs}), 3)

    def test_humor_question_first(self):
        vs = render_title_variants("humor", HUMOR_SLOTS)
        self.assertEqual(vs[0].template_id, "H-A")
        self.assertIn("没有小数点吗", vs[0].cover)

    def test_prev_style_not_reused(self):
        prev = STYLE_POOL["romance"][0]
        vs = render_title_variants("romance", ROMANCE_SLOTS, prev_style=prev)
        self.assertNotEqual(vs[0].style, prev)

    def test_style_pool_no_colored_background(self):
        # 硬规矩：标题严禁颜色背景，无色块/贴纸底/渐变底
        banned = ("贴纸", "白底", "渐变", "霓虹", "色块", "粉白", "奶白")
        for genre, styles in STYLE_POOL.items():
            for s in styles:
                self.assertTrue(s.startswith("无色底"), (genre, s))
                self.assertFalse(any(b in s for b in banned), (genre, s))

    def test_missing_slots_raise_not_pad(self):
        with self.assertRaises(ValueError):
            render_title_variants("romance", {"原话": "我要嫁给那个人"})

    def test_length_and_compliance_block(self):
        ok, probs = validate_title("humor", "这是一个明显超过十三字上限的幽默封面标题啊")
        self.assertFalse(ok)
        ok, probs = validate_title("romance", "老婆不好意思脱")
        self.assertFalse(ok)
        self.assertTrue(any("脱" in p for p in probs))

    def test_apply_to_spec_and_md(self):
        spec = SimpleNamespace(title="", title_variants=[], title_variant_styles=[])
        vs = apply_to_spec(spec, "humor", HUMOR_SLOTS)
        self.assertEqual(len(spec.title_variants), 3)
        self.assertEqual(spec.title, vs[0].cover)
        md = format_variants_md("humor", vs)
        self.assertIn("标题三版", md)
        self.assertIn("不连用同式", md)


if __name__ == "__main__":
    unittest.main()
