# 取源实测记录（Phase 1，2026-12-21）

环境：云端 VM，经 egress 代理出网；DTK 服务未运行；未使用用户账号凭据。

| 平台 | 目标 | 路径结果 | 画质/时长 | 耗时 |
|---|---|---|---|---|
| 虎牙 | huya.com/video/play/1133042328.html（志龙闪闪上海见面切片） | DTK down → **yt-dlp 成功** | 1920x1080，200.2s，67MB | 148.7s |
| 抖音 | douyin.com/video/7409401330432757031（闪电龙特别版） | DTK down → yt-dlp 失败（需 fresh cookies，访客 cookie 不够）→ 无头浏览器失败（Chromium 经代理 CONNECT 隧道失败 ERR_TUNNEL_CONNECTION_FAILED）→ 手动兜底 | — | 5.9s / 0.8s |
| B站 | bilibili.com/video/BV1RKsW6XE1m（同一切片） | DTK down → yt-dlp 失败（HTTP 412，B站 WAF 拦代理出口 IP，换 UA/Referer 无效，api.bilibili.com 同样被拦）→ 无头浏览器同上隧道失败 → 手动兜底 | — | 1.7s / 2.9s |
| 手动兜底 | 已有抖音原片 douyin-source.mp4（此前 DTK 取得，1080x1920） | **manual 路径成功**，复制入 data/sources 并 ffprobe 验证 | 1080x1920，251.1s | 0.13s |

结论与 phase 2 待办：
- 虎牙路径已通畅（yt-dlp），但耗时 148s 偏慢，phase 2 优化格式选择/分片并发。
- 抖音自动取源当前卡在访客身份：yt-dlp 需要 JS 生成的 fresh cookies，无头 Chromium 又过不了代理隧道。
  phase 2 选项：重建 DTK 栈（其访客身份铸造此前已验证可取抖音原片）、或修通无头浏览器代理、或两者都做。
- B站被 WAF 拦代理 IP，自动路径暂不可用；虎牙同素材可替代，手动链接兜底。
- 水印状态：虎牙成片未做水印检测，记 unknown；抖音已有原片此前确认为无水印版。

## 2026-12-21 续测：无头浏览器隧道已修通，抖音详情仍卡签名
- 根因确认：Chromium 过不了 egress 代理的带鉴权 CONNECT 隧道。已把本地转发代理固化为 `sourcing/fwd_proxy.py`（127.0.0.1:18080，无鉴权监听、服务端注入环境代理凭据，不打印/不落盘），无头取源优先走它，适配器自动拉起。
- 实测：经转发代理 curl 抖音首页 200；无头 Chromium 打开抖音首页 200、访客 cookie 可铸造（含 ttwid 等）；视频详情页停在「视频数据加载中」，详情接口未返回媒体。
- yt-dlp + 刚铸造的访客 cookie 仍 403（缺 a_bogus 类签名），与 phase 1 结论一致：抖音自动取源的下一步是重建 DTK 栈（其签名/身份池此前已验证）或等价签名路径。本机无 Docker/Postgres/Redis/uv，重建需先备齐运行时。
- 当前可用取源：虎牙 yt-dlp（已通）、手动链接兜底。剪辑/质检/确认包已可在这两条源上跑通（见 README phase 2）。
- 虎牙素材页 material/play/1133835692（童锦程798名场面，62s）：yt-dlp 报 can not extract the room info，无头浏览器 ERR_EMPTY_RESPONSE；素材页不等于 video/play 页，后者此前已通。已写入 config known_blockers.huya_material。

## 2026-12-21 续测：虎牙素材库直链取源打通（本轮突破）
- 发现：虎牙素材页（huya.com/material/play/<id>）是服务端渲染，HTML 里直接嵌媒体直链
  （mp4 形如 .../source.mp4，录播形如 .../*.m3u8），普通 HTTP 抓取即可，
  不需要 yt-dlp（素材页报 can not extract room info）也不需要无头浏览器（空响应）。
- 已固化为 `sourcing/adapters.py` 的 `HuyaMaterialAdapter`（优先级 DTK → huya_material
  → yt-dlp → 无头 → 手动；非素材页秒退；m3u8 走 ffmpeg -c copy 落盘）。
  素材页相关素材链接可作发现入口（`extract_related_material_ids`），但相关项多为同上传者近作，
  目标博主素材仍以搜索素材页为主。
- 实测：童锦程798名场面 material/1133835692 → 1280x720、62.2s、13.6s 取源成功；
  志龙798时场 material/1135115286 → 1280x720、306.1s、110.3s（m3u8）成功。
  两条已入对标拆解库，候选队列首次 daily=ready、actionable=2。
- 边界：素材为 720p 横屏（非原画竖屏），剪辑走分层重构图；水印未检测，记 unknown。
  抖音自动取源仍卡签名/DTK 未重建，不变。
