# 金标样本来源（2026-12-24，D轨）

全部为标题带裁切 1080×180（原帧 y 90~270），JPEG q88。

## 正样本
- `pos_v6_t2.jpg`：798 v6 成片 `data/clips/798-primary-1136503564-v6.mp4`
  t=2s 帧标题区。标题「第一眼就是妖娆型？」白字+黄强调、蓝背景。
- `pos_v6_t12.jpg`：同成片 t=12s 帧标题区。亮白背景（字芯与背景
  同为近白，靠黑描边分隔，检验连通域过滤不被亮背景污染）。
- `pos_render_bold.jpg`：PIL + NotoSerifCJK-Bold 92px 真粗体渲染，
  白字 2px 黑描边、无色底、渐变加噪背景，对齐 hyperpack 标题
  CSS（font-weight:700、-webkit-text-stroke:2px、无色底）。

## 负样本（由 pos_v6_t2 构造，模拟历史缺陷）
- `neg_torn.jpg`：撕裂字。字芯掩膜外扩 5px 涂黑（描边膨胀）+
  字芯侵蚀 4px 并随机抹除 18%（断口），模拟 v5a 假粗合成+
  描边吃字芯。
- `neg_color_block.jpg`：黄色（255,210,63）矩形贴纸底覆盖
  x60~1020/y18~162，字芯改黑。模拟色块底标题（用户禁色底）。
- `neg_black_box.jpg`：黑矩形底同范围，字芯保留白/黄。
  模拟黑底盒。
- `neg_yellow_edge.jpg`：上下各 22px 黄条。模拟黄边装饰条。

## 标定结果
指标分离表见 `quality/golden_check.py` 模块 docstring。
正样本全过、负样本逐项被对应指标拦截，由
`tests/test_golden_check.py` 锁定。
