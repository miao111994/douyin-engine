# 抖音视频自动化引擎（douyin-engine）

低粉新号的短视频自动化生产引擎：热度嗅探 → 取源 → 对标学习 → 高光定位（v4 两段式判读转生产）→ 剪辑渲染 → 包装 → QC/观感门 → 确认包 → 人工一键确认、手动发布 → 数据回流。

- 目标：账号粉丝接近 0，3 个月内达到 1 万粉丝（2026-12-18 起，约至 2027-03-18）。
- 内容路线：娱乐 / 浪漫 / 幽默 / 反差；主播直播切片与公开短视频二创为主。
- 设计原则：把业务流融进工具工作流，靠引擎自动化周而复始产出；选题与切片是引擎的产出，不是人工先列选题再补工具。模仿复刻对标为先，热度增速验证为辅。
- 本仓库是引擎代码与文档快照，供审查与复现逻辑。完整技术论证、盲测数据与未决项见仓库内 `技术实现方案-审查版.md`；取源实测记录见 `SOURCING_PROOF.md`。

## 仓库包含什么、不包含什么

包含：

```
cli.py            统一命令行入口（19 个子命令，见下「运行」）
benchmark/        对标拆解库与 rea 深拆学习环（library.py / rea_loop.py）
candqueue/        候选队列、热度增速评分、发布登记与反馈校准
sourcing/         多平台取源适配器、路由、出口 IP 护栏、发现层
editing/          剪辑流水线、高光、钩子、转写、标题模板、BGM 适配、源音清理
quality/          源门、烧录预筛、preflight 前置门、成片 QC、合规词库、审美检查
publish/          确认包生成（主包/备包），质检不过拒绝打包
teardown/         rea-video 适配层（切镜/OCR 字幕/音频分离映射）
runtime/          跨进程 CPU 重任务锁（resource_lock.py）
hyperpack/        HyperFrames 包装层自有代码（hyperframes_wrap.py + CLI 版本锁定清单）
tests/            单元与集成测试（unittest，含合成样本夹具）
技术实现方案-审查版.md   架构、盲测、效率与未决项的完整论证
SOURCING_PROOF.md        取源路径实测记录
```

不包含（审查时请勿据此猜测其内容，缺失即证据缺失）：

- 源片、成片、封面等媒体文件与 `data/` 运行数据（候选、快照、影子日志、确认包）。
- 模型权重：SenseVoice、CLAP、GTCRN、YAMNet、faster-whisper 等均不入库，运行时按「依赖与模型」一节下载。
- HyperFrames 第三方运行件（npm CLI 本体与 node_modules、预置浏览器、GSAP、抽取的参考组件、帧缓存）：体积大且为第三方件，未入库；自有包装代码 `hyperpack/hyperframes_wrap.py` 与版本锁定清单已入库，`editing/pipeline.py` 中的接线代码可查。
- rea-video vendor 代码与隔离 venv、对标深拆证据产物（`benchmark/rea_evidence/`）。
- `config.json` 运行配置与一切凭据（API key、cookie、登录态）：仓库只描述配置结构，真实值只存在于本地。凭据永不入库。
- 目标管理、决策记录、任务状态等项目管理文件：与引擎逻辑无关，未入库；关键决策已摘录进本文「硬约束」与审查版方案。

## 总体架构

```
热度嗅探（candqueue：播放/赞评转藏增速差分与加速度）
  → 取源（sourcing：多路径路由 + IP 护栏 + 去重登记）
  → 源门（quality/source_gate：分辨率/码率 bpp/清晰度）+ 烧录预筛
  → 对标学习（benchmark + teardown：rea 深拆异步入学习环，聚合模板参数）
  → 高光定位（editing/highlight*：v4 两段式判读生产定秒，分歧/低置信回退 B1 基线）
  → 构图跟踪（editing/face_track.py：YuNet 人脸跟踪裁切/双人分屏，检出低回退静态）
  → 逐片调色（editing/color_grade.py：测裁切窗偏色/曝光/噪声/肤色生成专属参数，复测加强）
  → 剪辑渲染（editing/pipeline：FFmpeg 真 9:16 底片，浪漫/幽默双模板）
  → 包装（HyperFrames 标题/逐句字幕/关键词强调；运行件未入库，见上）
  → 音频（editing/audio_clean 源背景音清除 + editing/bgm_fit BGM 适配门）
  → QC（quality：preflight 前置三门 + 成片约 38 项 + 观感门）
  → 确认包（publish：主包+备包，status=awaiting_user_approval）
  → 人工一键确认、App 内手动发布（引擎不自动发布）
  → 数据回流（candqueue/publish_log + feedback：1/3/6/24 小时快照校准权重）

并发地基（runtime/resource_lock + sourcing/guard）：CPU 重任务跨进程全局串行，抖音请求跨进程串行记账，两把锁无交叉持有。
```

部署形态：混合部署。嗅探/取源/剪辑在云端运行，发布确认与关键数据在用户手里；模块化，可迁本地。日常工作全自动、小事不打扰用户逐项审核；标题等审美选择给多版本供挑。

## 模块说明

### candqueue/ 候选与热度

- 热度定义：短时间内浏览/转发/评论/点赞的增速（爆发），不是当日累计量。`heat_engine.py` 做增速差分与加速度，累计量只作封顶弱信号，不盖过增速。
- `candidates.py`：对标拆解 → 候选评分（层级/路线/拆解完整度/粉丝量级弱信号/源可用性）→ 模板建议、去重与 3 天冷却（同素材只用一次，同人/同题 3 天内至多一次，爆发例外需已验证加速度）、最低基数观察区、每日 1 主 1 备。
- `publish_log.py` + `feedback.py`：发布登记、1/3/6/24 小时快照排期、24 小时汇总校准评分权重；缺失数据记 null 不填 0。发布登记与对标库 JSONL 写入均为文件锁内检查+原子替换，多进程并发不重复、不写坏。
- 播放量快照走游客免登录详情接口拿真实 play_count；0/缺失记 null 不当 0。

### sourcing/ 取源与发现

- 数据源：抖音 / 虎牙 / B站 / 本地存量 / 用户分享链接。快手与小红书已放弃：2026-12-22 实测零付费无登录发现层被验证码/登录墙阻挡，绕过需打码、登录或干净 IP，超出本项目边界，不再投入。
- 路由：多路径适配器自动回退 + registry 去重。抖音主路径为签名模块独立运行（访客身份、cookie 自动重铸），分享页解析为紧急备份（默认不进路由，显式开关才启用）；其后虎牙素材、yt-dlp、无头浏览器、手动。
- `guard.py` 出口 IP 护栏：跨进程请求作用域锁串行完整请求生命周期（状态文件锁只保护读改写，固定锁序防死锁），串行 3–8 秒随机间隔、同作品快照 ≥15 分钟缓存、403/429/空返回/解析异常退避约 4 小时、请求记账（按取源操作计数，口径在代码 docstring 逐 kind 写明）；异常不手动清退避。`daily_budget` 为 null/≤0 时不启用每日预算，但串行与退避仍生效。
- 下载完整性：无头/虎牙路径先写 `.part.mp4` 暂存，校验非空、Content-Length 等长、可 probe、时长为正、完整解码后才原子替换正式文件；失败清理暂存并保留旧好文件，截断文件不再冒充缓存命中。
- 退避规则：任一平台遇 challenge/退避，立即并行启用备用源继续推进，退避重试只作兜底排程，不许整体进度停等退避解除。
- 实测结论：B站未登录锁 720p 横屏，1080p 须登录（未批准，不登录）；虎牙高码率靠集体活动日批次标题检索，未登录直播原画录制方案已设计未实施（持续监控须用户批准）；斗鱼匿名颜值/星秀实测 1080p、3.28–6.71 Mbps 过源门线，但无目标题材供给、浪漫命题未验证。

### quality/ 源门与质检

源门（`source_gate.py`）在选源前置执行，三档判定 pass / conditional（条件放行须帧面目检）/ reject（淘汰换素材，不放宽线）：

| 项 | FAIL（淘汰） | 警告（条件放行） |
|---|---|---|
| 9:16 裁切宽 | <540px（放大 >2.0x） | 540–719px（1080p 横屏裁切约 608px） |
| 码率（H.264 等效 bpp） | <0.016×放大倍数² | <0.024×放大倍数² |
| 裁切窗清晰度中位（360px 采样） | <100 或三段最低 <60 | <200 或三段最低 <100 |
| fps | <20 | 20–24 |
| 标称/实际码率比 | >2（疑截断） | >1.25 |

换算：1080p30 横屏 H.264 码率 FAIL <3.16 Mbps、警告 <4.74 Mbps；原生竖屏 1080×1920 FAIL <1.00 Mbps、警告 <1.49 Mbps。放大 >1.5x 且码率/清晰度双警告直接淘汰；码率 FAIL 不许被清晰度救回（弹幕贴字会灌满锐边、虚高清晰度）。阈值为单负例标定的 v1，须随标注样本复校。

- 烧录预筛（`burned_prescreen.py`）：烧录字幕/贴纸/浮层检测 + 帧面目检，无烧录才合格。选段窗 ≤30s 走 ffmpeg select 单进程抽帧（实测 8.04s→4.10s，逐帧 hash 与旧稀疏抽帧一致），长窗保留稀疏抽帧，旧版 ffmpeg 自动回退。
- preflight（`preflight.py`）：源门 + 烧录预筛 + BGM 适配门串联，reject/不完整以退出码 2 停渲染；CLAP 嵌入磁盘缓存（热缓存实测 166s→8s）；无 BGM 时跳过 BGM 门（实测 12.9s）。
- 成片 QC（`gate.py`、`aesthetic.py`、`compliance.py`）：约 38 项，含规格/完整解码/包装证据/无黑盒字幕/标题在场/字幕轨/响度/立体声 48kHz/源音清理/影子 diff 行/合规词/审美项（偏色、黄边、字幕对比度、清晰度、曝光）。无前置门证据必 FAIL；warnings 必须逐项处置；观感门（抽帧逐帧检查）未过拒绝打包。补证据只重跑 QC、不重渲（证据与渲染已解耦）。

### benchmark/ + teardown/ 对标学习

- 对标前 30 拆解结论：爆款多为 6–20s、单镜头零切、命题标题常驻、延迟揭示、悬念+疑问钩子；字幕底部白字黑描边无黑盒、关键词变色；特效单层，时机重于数量。
- rea-video（JuneYaooo/rea-video，Apache-2.0）做对标深拆：vendor 锁定版本、隔离 venv、`--no-vlm` 零付费运行，输出切镜、OCR 字幕样式与时间线、音频分离与 BGM tempo。定位是为对标学习供数，不进成片 QC。
- 学习环（`benchmark/rea_loop.py`）：入选对标只入队（毫秒级，不阻塞出片），异步抽查消费（单条约 350–700s，CPU 密集）；队列认领为文件锁内原子认领（running+started_at+worker_pid 落盘），执行与入库在锁外，遗留 running 按死 PID/超时 2 小时恢复；确定性字段 upsert 进拆解库，`learning_params` 聚合 tempo/镜长/字幕句长/样式。判定层（花字、命题等）只进证据文件待确认，绝不进学习参数。
- 截至 2026-12-23：拆解库 56 条，深拆 n_deep=20（浪漫 16 / 幽默 7，含双标签重叠），tempo 中位 126.9 BPM，平均镜长中位 6.075s，字幕句长中位 1.45s。样本小，不外推。

### editing/ 剪辑、高光、钩子、音频

- 模板：浪漫故事 15–30s（纯音乐 + 克制文字）；幽默反差口播 15–60s（保留原声 + 逐句字幕）。AI 旁白不在 v1。
- 画面：真 9:16（1080×1920）主体满幅为默认；横屏入竖屏容器仅在内容本身不适合竖屏时作备选，且须用户确认形态。禁模糊填充、禁黄边/装饰条、禁黑盒字幕、禁 AI 水印。源片糊是选材问题，不靠删段落破坏情节与口型来救。
- 字幕：Groq Whisper × 本地 SenseVoice 双路共识校准，分歧与幻觉标注，听不清降级跳过、不编造；关键词以 `**标记**` 强调。
- 标题（`title_templates.py`）：三版多钩子型供选；长度硬限浪漫 8–16 字、幽默 5–13 字；合规词拦截。无色底透明叠字（无色块/贴纸底/渐变底），白字黑描边阴影、关键词黄字；真粗体 700、描边 2px（假粗 900 合成 + 粗描边曾致字形撕裂，已修）。
- 包装：FFmpeg 出干净真 9:16 底片（裁切/调色/音频，不烧标题字幕防双层），HyperFrames（heygen-com/hyperframes，Apache-2.0，CLI 锁定 0.10.58）做标题/逐句字幕/关键词/高光脉冲，音轨渲染后回 mux；只本地 render，遥测禁用；包装失败明确报错并保留底片，不静默降级。自有包装代码已入库，第三方运行件未入库（见上）。2026-12-24 基准：包装单项约 185.7s、峰值内存约 1.49GB、占端到端约 76%，用户明确选择保留包装（质量优先，接受算力成本）。
- 高光（`highlight*.py`）：规则多路融合 v2.1 盲测 FAIL（n=44）；v3 漏斗+NMS+完整性门+LLM listwise 重排盲测 FAIL（n=42，判官稳健性败）；v4 子类型路由+span 候选+双判集成盲测 FAIL（n=60，唯一败门为双判未优于单判：双判 22/60、中位误差 2.70s，单判 23/60，规则基线 B1 6/60、中位 9.23s）。现状（2026-12-24 转生产）：两段式——`highlight-prepare` 出判读包（信号+B1 基线+候选池+双判 prompt+指纹），agent 判读后 `edit --highlight-context --highlight-ranking-a/b` 在渲染前定秒（`highlight_production.py` 决策、`highlight_signals.py` 峰值吸附），贴纸/BGM 卡点随定秒；双判分歧/低置信（<0.45）/弃权/无判读/指纹不一致回退 B1 并标 method/reason/low_confidence，manual `--highlight-at` 最高优先，`--no-highlight-v4` 可关。旧 shadow-* 命令仅历史记录审计。
- 情节钩子（`hook.py`）：v1–v5 盲测 FAIL；v6 字面 PASS 被判平台代理（平台内相关 0.249，平台指示变量 0.782 高于模型），禁用排序；v7 平台内口径+抖音样本盲测 PASS（n=72，平台内 Spearman 0.871、抖音 0.851，最佳基线 0.347）。定位只进影子记录与平台内排序候选，不进生产排序/筛选/QC 警告，不开 v8。真值与判读同为 LLM，PASS 不证明预测真实留存。
- 源背景音清除（`audio_clean.py`，2026-12-23 定版）：叠 BGM 前把源背景音（舞台音乐/人群底噪）清除干净、只留人声。GTCRN 人声增强（sherpa-onnx）+ 二级谱门控 + 句间扩展门，pipeline 默认开，失败明确报错、不回退未清理源音；实测句间背景降 17–29 dB、人声段约 -0.6 dB。输出立体声 48kHz 全链锁定。
- BGM（`bgm_fit.py`，2026-12-23 定版）：人声密集型默认无 BGM 纯人声（或无歌词极淡垫底），歌词 BGM 与口播不相容，带感靠人声节奏/笑声/卡点。非人声密时语义优先选曲，CLAP 语义余弦 + librosa 节拍/能量弧适配门（margin 门 0.08），强拍对齐高光 ±0.3s，侧链闪避，loudnorm 约 -14 LUFS；发布时在抖音曲库同曲替换须复核拍位。改 BGM 起点/音量/曲目只重混音轨（`remux-audio`，视频流 copy 不重渲）。

### publish/ 确认包

主包 + 备包各一：成片、标题三版、文案、标签、置顶评、建议发布时间（未实测的会标注）、音乐说明、QC 与 warnings 处置、影子 diff 行。状态 `awaiting_user_approval`；观感 pending 或 warnings 未处置拒绝打包。主备都被拒则当日停发并记录原因。引擎不自动发布，用户一键确认后在 App 内手动发布。

## 运行

环境：Python 3.12（代码以标准库为主，核心第三方依赖仅 numpy；其余为按需懒加载的可选依赖，见下节）、FFmpeg/ffprobe。以下命令在仓库根目录执行：

```bash
python3 cli.py --help                 # 全部子命令
python3 cli.py health                 # 各取源路径健康状态
python3 cli.py fetch <url>            # 多路径取源（自动回退 + 去重）
python3 cli.py discover --feed        # 推荐流扩池（另有 --hot 热榜词 / --hashtag-id 话题）
python3 cli.py snapshot <aweme_id>    # 播放+赞评转藏计数快照（15 分钟内走缓存）
python3 cli.py guard                  # IP 护栏状态：用量/退避
python3 cli.py benchmark              # 对标博主列表
python3 cli.py candidates --out data/candidates.json   # 候选队列评分
python3 cli.py rea-deep enqueue|process|params         # rea 深拆入队/消费/学习参数
python3 cli.py source-quality <源片> --start 30 --duration 20   # 源门判定
python3 cli.py burned-prescreen <源片> --start 30 --duration 20  # 烧录预筛
python3 cli.py transcribe <源>        # 双路转写（字幕校准用）
python3 cli.py highlight <源>         # 高光 B1 基线定秒
python3 cli.py highlight-prepare <源> # 出 v4 判读包 ctx.json（agent 判读后带 ranking 进 edit 渲染前定秒）
python3 cli.py bgm-fit --profile p.json --candidate 曲名=路径    # BGM 适配门
python3 cli.py preflight <源> --start 30 --duration 20 --bgm-profile p.json --bgm-candidate 曲名=路径
                                      # 前置三门串联，reject/不完整退出码 2
python3 cli.py edit <源> --template romantic --start 30 --duration 20 \
  --title 标题 --caption 文案 --preflight \
  --bgm-profile p.json --bgm-candidate 曲名=路径
                                      # 渲染（证据字段见 edit --help；自动存 <clip>.meta.json）
python3 cli.py quality <成片> --template romantic --meta meta.json
                                      # 成片 QC；只补证据时加 --*-checked 等参数，只重跑 QC 不重渲
python3 cli.py remux-audio <成片> --meta meta.json --bgm-start 3.05
                                      # 只重混音轨，视频流 copy
python3 cli.py shadow-pending --clip-id <id>            # 取旧 pending 判读 prompt（历史记录）
python3 cli.py shadow-complete --ranking-a r.json       # 补判旧 pending（历史审计）
python3 cli.py package <成片> --template romantic --title 标题 --caption 文案 \
  --tags 浪漫,反差 --meta meta.json --look-checked --look-detail "抽帧结论" \
  --warning-disposition 名=处置        # 生成确认包
PYTHONPATH=.:candqueue python3 -m unittest discover -s tests   # 全部测试
```

说明：`data/`、`config.json`、模型与 HyperFrames 第三方运行件不在仓库内（见上），克隆后需按下一节补齐才能端到端跑通；纯逻辑模块与多数测试不依赖它们。CPU 重任务（渲染、本地 ASR、GTCRN、rea 深拆）由 `runtime/resource_lock.py` 跨进程全局锁串行，纯 I/O 与网络等待不占锁；线程数可配置（SenseVoice/whisper 默认 2、GTCRN 默认 1，基准标定）。`cli.py` 入口自动把 `TMPDIR` 指向引擎目录下 `data/tmp`（显式设置不覆盖，建不了明确报错、不静默回退系统 `/tmp`）。

## 依赖与模型

核心：Python 3.12 标准库 + numpy + FFmpeg/ffprobe。按需可选依赖（懒加载，缺失时对应功能明确报错、不静默降级）：

| 用途 | 依赖/模型 | 获取方式 |
|---|---|---|
| 本地转写（主路） | SenseVoiceSmall int8（sherpa-onnx 本地 CPU） | sherpa-onnx 模型仓下载，放本地模型目录 |
| 转写交叉核对 | Groq whisper-large-v3 | Groq API，key 只放本地环境/配置，永不入库 |
| 本地转写回退 | faster-whisper small/medium | Hugging Face Systran 仓下载入缓存 |
| BGM 语义适配 | CLAP ONNX int8（LAION-AI/CLAP）+ librosa | 模型本地下载；librosa pip 安装 |
| 源音清理 | GTCRN（`gtcrn_simple.onnx`，sherpa-onnx） | 随 sherpa-onnx 模型下载 |
| 笑声检测 | YAMNet ONNX | 公开权重转换件本地放置 |
| 对标深拆 | rea-video（Apache-2.0）+ rapidocr/sherpa-onnx | 隔离 venv 安装 `rea-video[ocr,asr]`，`--no-vlm` 运行 |
| 包装层 | HyperFrames CLI 0.10.58（Apache-2.0）+ GSAP + Chromium | npm 本地安装锁定版，浏览器预置；只本地 render |
| 取源 | yt-dlp、Playwright + Chromium（无头路径） | 本地 venv 安装，非系统级 |

模型权重不入库的原因：单件几百 MB、超 GitHub 单文件上限且使仓库臃肿，第三方权重各有许可；正确做法是按上表运行时下载并锁定版本。审查代码逻辑不需要权重，看调用方式、阈值与失败处理即可。

免费算力组合（成本边界内）：Groq Whisper 转写、InstaBox 突发渲染、GitHub Codespaces 私有仓溢出位（120 core-hours/月）、Kaggle CPU 批量位；额度不足退回主云端。引擎转移到外部算力须用户明确发话，未发话不迁移。

## 硬约束

- 成本：只用 Muse 额度，零额外支出；严格不绑卡、不充值、不开自动续费。付费 API、打码服务不在选项内。
- 发布：引擎不自动发布；成片经用户一键确认后由用户手动发布。花钱、删文件、登录账号三条边界不因自动化放宽；登录任何平台账号须用户逐项批准。
- 定时任务：任何 cron/排程须先经用户同意，不私自下发。
- 质量：源门 reject 不放宽线凑数；字幕不编造；标题无色底；源背景音清除干净才叠 BGM；人声密默认无 BGM；失败明确报错，不静默降级、不静默丢数据。
- 影子纪律：钩子 v7 只影子记录，不进生产排序/筛选/QC 警告；高光 v4 已于 2026-12-24 经用户拍板转生产（双判分歧回退 B1 的弃权纪律保留）。盲测 FAIL 的版本不进生产，不在盲测集上调参。
- 工具选型：遇技术卡点先到 GitHub 找现成项目，审计实测后再下结论；选型看总星数、增长趋势与最近活跃；同名仓库行为有实质区别时先摆候选确认；AGPL 项目只借思路、不抄代码。
- 凭据：永不入库、永不写进文档；仓库内出现的一切 key/cookie 位置均为占位说明。

## 当前状态（2026-12-24）

- 效率：曾 41 分钟出一条 24.7s 片（同一条全量渲染 3 次占 67%、单轮编码 3–4 遍、CPU 并行抢算力）。已修复：证据/QC 与渲染解耦（补证据 8s 只跑 QC）、音频 remux（约 45s）、底片 veryfast（省约 62%）、fps=30 前置、二压预判合并、影子信号与 CLAP 缓存。复测单轮渲染 11 分钟→128s，理想单程约 5 分钟/条。
- 外部审查修复（2026-12-24）：P0 护栏跨进程串行 + CPU 重任务全局锁，P1 rea 队列原子认领 + 下载暂存校验 + JSONL 原子去重，P2 TMPDIR 落点 + 烧录预筛单进程抽帧，全部完成并经监工核验，完整测试集当时 434 项全过（五块优化后 635 项，见下）。基准（24.7s 样片热缓存）：preflight 8.39s、底片 35.30s、HyperFrames 包装 185.65s、QC 11.05s，端到端约 243s（旧烧录路径约 57s）。
- 首包：798 题材首包 v6 已产出送审（纯人声、标题字形修复后），待用户眼耳判定后手动发布；尚未发布。MVP 连续 3 天全闭环验收未启动；持续推进处于暂停，定向工作逐项授权执行。
- 未决：浪漫口播命题的合格源仍为 0（虎牙原画录制探针 / B站登录 / 用户分享链接待拍板）；钩子影子接口接入；影子日志存量测试污染归档；Popost 改造安装待批准；HyperFrames frames-cache 与 `data/tmp` 清理口径待定。
- 已知短板：无听觉通道，BGM 带感与人声自然度靠代理指标 + 用户耳判；出镜身份认定靠取源报告、帧面不能独立证人；对标参数样本 n 小；CLAP 适配门在画像弱时可能全挂，画像模板不是过门保证；源门阈值单负例标定待复校。

## 审查重点建议

1. 闭环架构是否成立，单点瓶颈在哪。
2. 高光/钩子盲测方法论与影子转生产门槛是否合理。
3. 源门阈值与取源路线是否可持续。
4. 渲染链（FFmpeg 底片 + HyperFrames 包装）的性价比，是否应换 drawtext 一次过。
5. 音频清理 + BGM 策略对留存的影响假设。
6. 修复后约 5 分钟/条是否支撑日更与 MVP 验收。
7. 代码质量：失败处理、缓存失效、证据字段可信度（自证布尔值的风险）。

## 2026-12-24 五块优化落地（选段/构图/调色/质检/音频）

完整测试集 635 项全过，监工终验 PASS。单条新增耗时约 20–28s（798 全链开/关对照 19.7s）。

1. **选段**：高光 v4 转生产（见上 editing 段）。落点 ±1.5s 吸附笑声/RMS 峰值 + 句界小幅对齐；输入校验防 NaN/越界静默进生产。
2. **构图跟踪**（`editing/face_track.py`）：YuNet ONNX（opencv_zoo face_detection_yunet_2023mar，约 233KB，模型文件未入库、需自行下载到 `.models/yunet/`）2–4fps 检测，主主体轨迹平滑+死区限速，横屏默认逐帧 crop 跟随；双人持续共存且双轨有运动量才上下分屏（防海报脸误判）；检出率 <0.5/竖屏/模型缺失回退静态 focus_x 并留痕；`--no-face-track` 可关，手动 `--focus-x` 优先。798 源检出率 93.2%。
3. **调色**（`editing/color_grade.py`）：逐片测实际裁切窗偏色/曝光/噪声/肤色生成专属参数，正常片与旧固定配方逐字一致；蓝色舞台光肤色感知不强洗；噪声高才轻降噪后锐化；复测超标加强一轮、再超标 QC 硬项拦截；`--no-color-grade` 可关。
4. **质检**（`quality/golden_check.py`）：金标回归集像素级检查标题字形完整度/色块底/黄边/黑底盒（真实撕裂标题帧被拦、正常帧过），均匀背景/小字号只警告防误拦；字幕与人声起音对齐检查；基线指标退步报警；`--no-golden-check` 可关。金标样本图为二进制文件，快照同步不支持，未入库（`tests/fixtures/golden/SOURCE.md` 记录来源与构造方法，克隆后相关测试会因缺样本跳过/需按 SOURCE 重建）。
5. **音频**：源背景音清理默认纯清理只留人声，笑声段局部保护（句间笑声不再被压扁），全程干湿混合默认关、显式开启才混；BGM 语义门分模板校准（humor_contrast margin 门 0.08→0.03，stage_game 无正例样本不硬校准）。
