# 抖音自动化剪辑引擎

目标：账号粉丝接近 0，3 个月内到 1 万（约至 2027-03-18）。路线娱乐/浪漫/幽默/反差。
策略：模仿复刻为先（对标高粉博主），增速快照作辅助验证。成本上限：仅 Muse 额度，无额外支出。
完整决策见 `../GOAL.md`（grill-with-docs 29 条），术语见 `../GLOSSARY.md`，架构见 `../docs/adr/`。

## 架构（全闭环）

```
benchmark/   对标拆解库：高粉博主作品拆解（钩子/标题/封面/音乐/评论触发），模板参数来源；
             rea_loop.py 把 rea 深拆接进学习环（见下「rea 深拆→对标学习环」）
teardown/    rea-video 三模块适配层（切镜/OCR字幕/分离，判定层只作待确认）
sourcing/    取源与发现：DTK原生签名模块独立运行为主（访客身份，IP护栏内）→ iesdouyin分享页备份（默认不进路由，紧急开关才加入） → 虎牙素材 → yt-dlp → 无头 → DTK后备 → 手动；发现层=话题列表+推荐流+热榜词；guard.py 出口IP护栏
candqueue/       候选队列评分 + 学习环（热度嗅探引擎 v0.2 并入：增速差分、加速度、权重校准）
editing/     自建剪辑流水线，两个模板：浪漫故事 15–30s / 幽默反差口播 30–60s（竖屏9:16；横屏源真9:16主体焦点裁切，禁模糊填充/4:5降级）
quality/     源片质量门（source_gate.py：裁切宽/放大倍数×码率bpp/裁切窗清晰度，选源前置）+ 质检关：机器项（分辨率/黑帧/响度/可解码/体积）+ 审美监察（偏色警告/黄边FAIL/字幕WCAG对比度/BorderStyle3禁用/清晰度/曝光/迭代SSIM防退步，aesthetic.py）+ 观感项待判
publish/     确认包：成片+标题+文案+标签+音乐+建议时间，用户一键确认、App 内手动发布；质检不过拒绝打包
data/sources 取源落盘与 registry.jsonl 去重记录
```

混合部署：嗅探/取源/剪辑在云端，发布确认与关键数据在用户手里。模块化，可迁本地。

## 怎么跑

```bash
cd ~/workspace/goals/3-1/engine
python3 cli.py health                      # 各取源路径健康状态
python3 cli.py fetch <url>                 # 多路径取源（自动回退+去重）
python3 cli.py benchmark                   # 对标博主列表
python3 cli.py candidates --out data/candidates.json  # 对标拆解→候选队列（可选 --snapshots/--history）
python3 cli.py discover --hashtag-id <id>  # 话题发现（种子id从分享页text_extra提取，过护栏）
python3 cli.py discover --feed|--hot       # 推荐流扩池 / 热榜词信号
python3 cli.py snapshot <aweme_id>         # 计数快照:播放+赞评转藏(amemv aid=392139,15分钟内返回缓存,落data/snapshots.jsonl)
python3 cli.py guard                       # IP护栏状态：今日用量/预算/退避
PYTHONPATH=.:candqueue python3 -m unittest discover -s tests   # 全部测试
python3 candqueue/heat_engine.py candqueue/sample_snapshots.jsonl  # 候选队列评分（示例数据）
python3 candqueue/feedback.py candqueue/sample_published.jsonl     # 学习环权重校准（示例数据）
python3 cli.py preflight <源> --start 30 --duration 20 --bgm-profile p.json --bgm-candidate 曲名=路径  # 前置三门串联:源门+烧录预筛+BGM门,reject/incomplete退出码2
python3 cli.py edit <源> --template romantic --start 30 --duration 20 --title 标题 --caption 文案 --preflight --bgm-profile p.json --bgm-candidate 曲名=路径  # 渲染前必跑前置门;证据字段--*-checked/--title-variant/--internal-iterations等见--help
python3 cli.py quality <成片> --template romantic --meta meta.json  # 带meta才验硬项(含preflight_gates,无前置门证据必FAIL);edit自动存<clip>.meta.json
python3 cli.py quality <成片> --meta meta.json --ai-watermark-checked --bgm-beat 18.0 --meta-out meta.json  # 增量:只补证据/标注只重跑QC,绝不重渲
python3 cli.py remux-audio <成片> --meta meta.json --bgm-start 3.05 --bgm-beat 18.0  # 增量:改BGM起点/音量/曲目只重混音轨(视频copy);只改--bgm-beat标注零ffmpeg
# 源背景音清除默认开(2026-12-23):叠BGM前GTCRN+谱门控清源只留人声,edit/remux-audio均适用,--no-audio-clean可关;人声居中升混立体声,BGM保持立体声,输出统一48kHz立体声(QC audio_stereo_48k/source_audio_clean硬项)
python3 cli.py source-quality <源片> --start 30 --duration 20  # 源片质量门:pass/conditional/reject
python3 cli.py shadow-pending --clip-id <id>  # 取影子pending判读prompt
python3 cli.py shadow-complete --ranking-a r.json [--ranking-b r2.json]  # ranking文件补判影子
python3 cli.py package <成片> --template romantic --title 标题 --caption 文案 --tags 浪漫,反差 --meta meta.json --look-checked --look-detail "抽帧/试听结论" --warning-disposition 名=处置  # 观感pending或warnings未处置拒绝打包
python3 cli.py burned-prescreen <源片> --start 30 --duration 20  # 烧录字幕/浮层预筛（前置三门之一，单跑入口）
python3 cli.py transcribe <源> [--backend groq|local]  # 转写（Groq/SenseVoice双路，字幕校准用）
python3 cli.py highlight <源> [--transcript t.json]  # 高光定秒B1生产口径（v4影子另见shadow-*）
python3 cli.py bgm-fit --profile p.json --candidate 曲名=路径  # BGM适配门（语义/BPM/能量弧，单跑入口）
```

依赖：Python 3 标准库；yt-dlp 装在 `.venv/`（workspace 内，非系统级）；
无头浏览器复用 `~/workspace/video-edit/pw-venv` 的 Playwright + Chromium；ffmpeg/ffprobe 系统已有。

## Phase 状态

- **Phase 1（本期）**：引擎骨架、配置、对标拆解库（schema+模块+真实调研种子）、
  多路径取源适配器与路由/去重、取源实测、测试。
  已知边界：DTK 服务未运行（VM 更换后 PostgreSQL/Redis 栈已失），适配器只做健康检查并干净报错，
  本期不重建 DTK 数据库栈；对标粉丝数多为报道数（2021–2026 不等），已逐条标注来源与日期，
  未知字段留空不编造。
- **Phase 2（2026-12-21 推进）**：剪辑流水线 + 质检关 + 确认包已落地并实测
  （虎牙横屏源 → 浪漫模板 20s → 1080x1920 分层构图 → 质检机器项全过，抽帧验标题锐利、
  主体清晰）；无头浏览器代理隧道已修通（`sourcing/fwd_proxy.py`），抖音首页可达、
  访客 cookie 可铸，但视频详情仍卡签名、yt-dlp+访客 cookie 仍 403。
  测试 23 个全过。待办：转写/选句（FunClip 借用）、抖音取源签名路径
  （重建 DTK 栈需先备 Docker/Postgres/Redis 运行时）。
- **Phase 2 续（2026-12-21）**：候选队列接线落地（`candqueue/candidates.py` + CLI `candidates`）：
  对标拆解 → 候选评分（层级/路线/拆解完整度/粉丝量级弱信号/源可用性，增速验证加成封顶）→
  模板建议、去重与 3 天冷却（爆发例外需已验证加速度）、最低基数观察区、每日 1 主 1 备
  （换 IP 家族+换模板）。真实库跑出 15 条候选：5 条抖音视频链接（取源阻塞已标注）、
  10 条仅参考页（next_action=find_material_from_reference），**0 条可立即推进**——
  下一步关键是给参考条目找可取素材（虎牙 video/play 等）或打通抖音签名取源。
  虎牙素材页（material/play）实测 yt-dlp 不支持、无头空响应，已记 known_blockers。
  测试 29 个全过。产物：`data/candidates.json`。
- **Phase 2 续2（2026-12-21）**：虎牙素材库直链取源打通（素材页 HTML 嵌 mp4/m3u8 直链，
  `HuyaMaterialAdapter`），童锦程798名场面（62s）与志龙798时场（306s）实测取源成功入
  拆解库，候选队列首次 daily=ready、actionable=2。转写选句模块落地
  （`editing/transcribe.py`，faster-whisper small CPU + 高光窗选句，CLI `transcribe`）；
  本地包 `queue/` 改名 `candqueue/` 避标准库遮蔽。测试 34 个。
- **Phase 2 续3（2026-12-21 今日死目标达成）**：虎牙素材库搜索打通
  （`/material/search?w=关键词`，结果含 material/play id，搜索模糊须按标题过滤），
  798 素材可按关键词发现；新取源志龙名场面 1136887084、童锦程夸妆名场面
  1136916740。逐句字幕烧录落地（ASS，`--transcript/--subtitles-json`），
  faster-whisper medium 模型入缓存与 small 双转写互校、含糊句宁缺毋错。
  首日确认包产出：主包「这个妆可以焊在脸上」39s/11.96MB、备选
  「我真的不是很能吃辣」52s/17.51MB，均 1080x1920、质检机器项全过、
  抽帧验标题/字幕/主体清晰，待用户一键确认后手动发布。测试 36 个全过。
- **Phase 3**：学习回写、连续 3 天 MVP 验收（引擎日产候选队列+过质检成片、
  用户确认发布、数据回写）。
- **Phase 2 续4（2026-12-21 12:25 复验纠错）**：抽帧复验发现首日确认包为
  上下模糊填充、主体只占中间三分之一，违反决策12。流水线改横屏4:5主体
  焦点裁切（--focus-x），质检关接受9:16/4:5并标注降档；主/备重剪为
  1080x1350、13.09/17.82MB，质检全过、抽帧主体满幅，已替换确认包。
- **Phase 2 续5（2026-12-21 12:50 驳回诊断）**：首日主备被用户驳回，按决策21
  今日停发。诊断假设（原因待用户说明）：主备同为童锦程/同幽默模板、无浪漫线、
  标题白字压亮背景对比弱、主包说话人不在画面。改进：标题/文案加半透明底衬
  粗描边（实渲染抽帧验可读、质检全过）；`pick_daily` 同IP备选显式
  diversity_warning；驳回源登记 `data/history.jsonl` 并设为 candidates 默认
  history（复跑：被驳回源进 excluded、同人物冷却生效）；新取源 12.19画画游戏
  与12.18 KTV唱歌两条名场面，转写/抽帧判钩子弱/音乐风险，入观察池不硬凑。
  测试 37 个全过。明日须换IP或浪漫模板，不再同IP同模板送确认。
- **Phase 2 续6（2026-12-21 13:05 抖音取源打通）**：路线A抽取DTK原生签名
  （纯Python a_bogus/websign）+抖音适配器独立运行（`sourcing/douyin_standalone.py`，
  DTK venv执行），绕开Postgres/Redis/Docker完整栈；路线B无头浏览器铸访客
  cookie作身份层（`sourcing/mint_guest.py`→`data/guest.json`，失效自动重铸）。
  验收：7409401330432757031原片与12-18版md5一致（1080x1920），对标两条
  详情/原片成功，引擎`fetch`端到端4.58秒。模板按用户驳回反馈升级：
  横屏真9:16主体裁切（删4:5）、标题设计元素、BGM混音+卡点标注、
  高光强调章、字幕关键词强调；质检新增真9:16/无模糊填充/标题设计/
  BGM/高光硬项。重剪验证片质检全过、抽帧确认（hidden_files/run-2026-12-21-1305/）。

- **Phase 2 续7（2026-12-21 13:25 分享页+发现层接入引擎）**：路由优先级
  改为 douyin_share（主）→ douyin_standalone（备份）→ 虎牙 → yt-dlp →
  无头 → DTK（后备）→ 手动。新增 `sourcing/guard.py` 出口 IP 硬护栏
  （日预算 150、串行 3–8 秒随机间隔、同作品快照 ≥15 分钟、403/429/
  空返回/解析异常退避 4 小时、请求记账 data/douyin_guard.json；护栏上线
  前今日调研请求保守预记 80 次）与 `sourcing/douyin_guest.py`
  （分享页结构化解析 desc/作者/BGM/计数/hashtag 种子、话题/推荐流/热榜
  发现、快照落 data/snapshots.jsonl 供热度差分、原片本地缓存零请求）。
  对标拆解库扩字段：bgm_title/artist/mood_curve/beat、title_design、
  subtitle_style、highlight_effect、hook_first3s、aspect_ratio、
  stats_snapshot、template_params。实测（护栏内仅 2 次请求）：话题
  #志龙798 发现 15 条新作品入 data/discovered.jsonl；7637126555069064628
  快照成功（赞240652/评3874/转118367/藏10029），15 分钟内复调走缓存。
  测试 51 个全过。下一步：发现池接候选队列评分、拆解回填新字段、
  按新标准重剪产出下一确认包（今日停发不变）。
- **Phase 2 续8（2026-12-21 13:45 拆解落模板+路由纠正）**：路由纠正为
  DTK签名主路径、分享页备份默认不进路由（`--allow-share-emergency`
  紧急开关）。拆解参数落模板（命题黄字/贴纸标题、字幕5%高、BGM三分法、
  钩子三型、高光区间、卡点±0.3s），质检无meta证据不过+钩子/卡点硬项，
  高光五信号（`editing/highlight.py`，CLI `highlight`），拆解库回填26条。
  测试59个全过，本轮零抖音请求。详见 `../hidden_files/run-2026-12-21-1345.md`。
- **Phase 2 续9（2026-12-21 14:25 同源结论落地）**：幽默模板下限
  30→15s（爆款6–20s）、短片(<25s)字幕80px、高光章84→64px单层小贴纸；
  质检收紧：bgm_present 必须有真实音频文件（只有曲名不过）、
  highlight 区间容差收回拆解原值。测试64个全过；同源v2重剪机器质检
  15/15全过（hidden_files/run-2026-12-21-1425/）。今日停发不变。
- **Phase 2 续10（2026-12-21 15:05 护栏记账+反馈质检）**：standalone 主路径
  接 guard 记账（acquire/重试记账/异常退避/缓存零请求），护栏拒绝时 router
  不绕道；素材池轮 6 次未入账补记，账面 90/150。质检新增六项硬证据：
  无源标识字、字幕对嘴型、BGM 情绪匹配、无装饰边框、BGM 单轨、内部迭代≥3。
  全量测试 66 个全过。详见 `../hidden_files/run-2026-12-21-1505.md`。

## 白嫖四件套迁移第一阶段（2026-12-21）
转写切 Groq：`editing/transcribe.py` 双路，config `transcription.backend=groq` 默认 Groq whisper-large-v3 逐词时间戳，失败回退本地 faster-whisper；CLI `transcribe --backend groq|local`。验证主包25秒：Groq 2.08s vs 本地medium 139.2s，句起差多≤0.1s，满足对嘴型。

- **嗅探升级（2026-12-21 播放量接入）**：快照切 `api.amemv.com` 详情
  aid=392139（GitHub jiuhunwl/short_videos 经验，游客免登录/免 Cookie/
  免签名实测真实 play_count），记账名 `amemv_detail` 单独退避、共享
  日预算/串行随机间隔/快照 15 分钟缓存；异常不自动回退分享页。
  play_count 0/缺失（图集/分享页）记 null 不当 0。增速正式含播放
  增速+赞/评/转/藏对新增播放转化比；候选分加播放量级（封顶 0.9）+
  赞藏量级（封顶 0.6），累计量不盖过增速；最低基数门槛单快照亦生效；
  修快照 raw id 与候选 canonical id 匹配。短板：非官方接口只实测
  2 条，长期稳定性/限流阈值未验，改版可能失效。
- **学习环接线（2026-12-21 19:05 轮）**：`candqueue/publish_log.py`
  落发布登记（work_id/发布时间/发布前粉丝必填、重复拒绝、score_parts
  抄入选时数据）、1/3/6/24 小时快照排期与到期清单、24 小时汇总成
  `feedback.py` 校准输入（views/followers_gained 缺失 null 不填 0、
  跳过写明原因；候选 score_parts 与校准指标键不同套，登记带
  velocity_parts 才分摊指标权重，否则仅路线加成并标注）。成功快照
  同作品同检查点不许覆盖，异常记录可重试追加。本模块不发请求，
  实际抓取仍走护栏内 snapshot 主路径。用法：
  `python3 candqueue/publish_log.py register '<json>'` /
  `snapshot '<json>'` / `due` / `calibration --out data/published.jsonl`，
  默认落 `data/publish_registry.jsonl` 与 `data/publish_snapshots.jsonl`。
  测试 `tests/test_publish_log.py` 5 项。短板：首条未发布，尚无真实
  登记/快照数据验证；播放量仍依赖 amemv 快照或用户报数。

## 源片质量门（2026-12-21，quality/source_gate.py）

教训：1920x1080/2.64Mbps/30fps 横屏裁 9:16 只剩 608px 宽、放大 1.78x，成片糊；
旧门槛只看分辨率会放行。新门三档判定 pass/conditional（条件放行须目检）/reject（淘汰换素材）：

| 项 | FAIL（淘汰） | 警告（条件放行） | 过 |
|---|---|---|---|
| 裁切宽（9:16） | <540px（放大>2.0x） | 540-719px（1080p横屏=608） | >=720px |
| 码率 H.264等效bpp | <0.016×放大² | <0.024×放大² | >=警告线 |
| 裁切窗清晰度中位（360px采样） | <100 或三段最低<60 | <200 或三段最低<100 | >=200 |
| fps | <20 | 20-24 | >=24 |
| 标称/实际码率比 | >2（疑截断） | >1.25 | <=1.25 |

换算：1080p30 横屏 H.264 码率 FAIL <3.16Mbps、警告 <4.74Mbps；竖屏 1080x1920 原生
FAIL <1.00Mbps、警告 <1.49Mbps。放大>1.5x 且码率/清晰度双警告直接淘汰；
码率 FAIL 不许被清晰度救回（教训源清晰度实测 1960，弹幕贴字灌满锐边）。
裁底部字幕带会收窄裁切宽（--crop-bottom-ratio 计入）。全池实测（probe-only）：
虎牙 14 条可探源全 reject（横屏低码率路线基本封死，须换高码率/竖屏源），
抖音 40 条 21 conditional / 19 reject。阈值 v1 单负例标定，须随标注样本复校。

## HyperFrames 包装层（2026-12-22 装入，hyperpack/，原 packaging/ 因遮蔽 PyPI packaging 于 2026-12-22 改名）

按 2026-12-21 审计结论只抽包装层：`hyperpack/hyperframes_wrap.py` 输入 ffmpeg 链
已出的真 9:16 底片（裁切/调色/BGM 已完成）+ 标题 + 逐句字幕（文本以双路校准为准），
输出标题动效/字幕关键词强调/高光章包装成片，音轨渲染后 ffmpeg 回 mux。
CLI 锁 `hyperframes@0.10.58`（`hyperpack/hyperframes_cli/`，npm 本地包），
references（captions/overlays/motion/vertical）+ 3 个 caption registry 组件抽取件在
`hyperpack/hyperframes_refs/`（Apache-2.0），GSAP 本地化 `hyperpack/vendor/`，
浏览器预置 `hyperpack/browser/`（291MB，不入库）。硬边界写死在模块内：
只本地 render（cloud/Studio/auth 无入口）、遥测/更新禁用、剔除 HEYGEN_*、
TMPDIR/帧缓存指工作区磁盘。渲染约 5–6 倍实时，只做包装不做全片剪辑。
验证：6s 1080x1920 本地素材渲染 30.9s、完整解码、抽帧目检过，单测
`tests/test_hyperframes_wrap.py` 10 项。详见
`../hidden_files/rea-hyperframes-audit/install-hyperframes.md`。

**已接 pipeline 并默认启用（2026-12-22 用户拍板）**：`render_clip`
默认 `use_hyperframes=True`——ffmpeg 出干净底片（`*.base.mp4` 保留，
不烧标题/字幕防双层），再走 HyperFrames 标题/逐句字幕包装出成片；
`config.json packaging.hyperframes_enabled` 与 CLI `--no-hyperframes`
可关（关后回旧 drawtext/ASS 烧录），`--packaging-style/--title-accent`
可选。包装失败明确报错并保留未包装底片，不静默降级。QC 新增
packaging_hyperframes/no_black_box/title_present/subtitle_track 四项，
无包装证据不过、显式关闭挂警告。详见
`../hidden_files/rea-hyperframes-audit/pipeline-hyperframes.md`。

## rea 深拆 → 对标学习环（2026-12-22，benchmark/rea_loop.py）

rea 深度拆解的定位是**对标学习准备**，不是成片审计/QC：对标样本
入选后 `enqueue_selected(meta, video_path)` 只入队（毫秒级，不阻塞
出片流水线）；`process_queue(limit=1)` 由独立调用/排程抽查消费
（单条约 350s），经 `teardown/rea_adapter` 映射后 upsert 进
`benchmark/teardowns.jsonl`（切镜→shot_structure/pacing_cuts、
OCR字幕→subtitle_style+rea_deep.subtitle_timeline、分离→
rea_deep.bgm_tempo_bpm/bgm_beat_s）；模板/参数学习用
`learning_params(lib, route_tag)` 读聚合（tempo/平均镜长/字幕句长
中位、字幕样式分布）。判定层（实拍/AI、TTS、花字）只进
`benchmark/rea_evidence/<id>.json` 待确认，绝不进学习参数；
失败记账不写半成品。CLI：`python3 cli.py rea-deep enqueue|process|params`。
详见 `../hidden_files/rea-hyperframes-audit/rea-benchmark-loop.md`。
