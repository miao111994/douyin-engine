"""Engine CLI. Usage:
  python3 cli.py fetch <url> [--force]     multi-path sourcing
  python3 cli.py health                    adapter health summary
  python3 cli.py benchmark                 list benchmark creators
  python3 cli.py edit <source> --template romantic --start 0 --duration 20 --title T --caption C
  python3 cli.py quality <clip> [--template romantic]
  python3 cli.py source-quality <source> [--start S --duration D --focus-x F --crop-bottom-ratio R] [--burned-prescreen]  源片质量门(选源前置)
  python3 cli.py burned-prescreen <source> [--start S --duration D]  烧录文字/贴纸预筛(只分档强制目检,不判死不放行)
  python3 cli.py package <clip> --template romantic --title T --caption C --tags a,b [--role backup]
  python3 cli.py candidates [--snapshots s.jsonl] [--history h.jsonl] [--out data/candidates.json]
  python3 cli.py discover --hashtag-id ID | --feed | --hot   抖音发现层(过IP护栏)
  python3 cli.py snapshot <aweme_id>      计数快照:播放+赞评转藏(amemv aid=392139,15分钟内返回缓存)
  python3 cli.py guard                    出口IP护栏状态(今日用量/退避)
  python3 cli.py bgm-fit --profile p.json --candidate 曲名=音频路径 [--candidate ...]
                                          BGM适配确认门(CLAP语义+librosa节拍,选曲前置)
  python3 cli.py preflight <source> --bgm-profile p.json --bgm-candidate 曲名=路径
                                          前置三门串联(源门+烧录预筛+BGM门)出verdict JSON
  python3 cli.py edit ... --preflight --bgm-profile p.json --bgm-candidate 曲名=路径
                                          渲染前必跑前置三门,reject直接停;证据字段见--help
  python3 cli.py highlight-prepare <source> --start S --duration D --template humor
                                          --subtitles-json subs.json --out ctx.json
                                          高光判读包:信号+B1基线+v4候选池+双判prompt+指纹
  python3 cli.py edit ... --highlight-context ctx.json --highlight-ranking-a r.json
                                          [--highlight-ranking-b r2.json]
                                          渲染前v4判读定秒(分歧/低置信/无判读回退B1留痕)
  python3 cli.py shadow-pending [--clip-id ID]   取旧pending判读prompt(转生产后仅历史记录)
  python3 cli.py shadow-complete --ranking-a r.json [--ranking-b r2.json]
                                          用ranking文件补判旧pending(历史审计)
  python3 cli.py package ... --look-checked --look-detail "..." --warning-disposition 名=处置
                                          观感门证据+warnings处置齐才打包(P0拦截)
  增量路径(效率修复A,2026-12-23):只补checked/look/hook证据走
  quality/package注入重跑QC,不重渲;只改BGM卡点标注同理;改BGM
  起点/音量/曲目走 remux-audio 只重混音轨(视频流copy),不重渲画面。
  python3 cli.py quality <clip> --meta m.json --ai-watermark-checked ... --meta-out m.json
  python3 cli.py remux-audio <clip> --meta m.json --bgm-start 3.05 --bgm-beat 18.0
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

from benchmark.library import TeardownLibrary
from sourcing.adapters import DTKAdapter
from sourcing.router import SourcingRouter, default_adapters

ENGINE_DIR = Path(__file__).resolve().parent


def _ensure_tmpdir(engine_dir=None):
    """TMPDIR 落引擎 data/tmp（P2-1）：目标机 /tmp 仅 512MB，临时
    音频/子进程临时文件不得默认进系统 /tmp。

    用户已显式设置 TMPDIR 时不覆盖（只确保目录存在）；未设置或
    为空时指向 <engine>/data/tmp 并创建。子进程（ffmpeg 等）靠
    环境变量继承，本进程 tempfile 可能已缓存旧目录，须重置
    tempfile.tempdir 使 gettempdir() 按新环境重新解析。
    返回 gettempdir() 实际解析结果。目录建不了直接抛 OSError，
    不静默回退 /tmp 掩盖问题。
    """
    explicit = os.environ.get("TMPDIR")
    if explicit:
        tmp = Path(explicit).expanduser()
        if not tmp.is_absolute():
            tmp = (Path.cwd() / tmp).resolve()
    else:
        tmp = Path(engine_dir or ENGINE_DIR) / "data" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    if not (tmp.stat().st_mode & 0o222) or not os.access(tmp, os.W_OK | os.X_OK):
        raise OSError(f"TMPDIR 不可写: {tmp}")
    os.environ["TMPDIR"] = str(tmp)
    tempfile.tempdir = None
    resolved = tempfile.gettempdir()
    if Path(resolved).resolve() != tmp.resolve():
        raise OSError(f"TMPDIR 解析不一致: {tmp} -> {resolved}")
    return resolved


def load_config():
    return json.loads((ENGINE_DIR / "config.json").read_text(encoding="utf-8"))


def _cpu_lock_path(cfg):
    """CPU 重任务锁路径：环境变量 ENGINE_CPU_LOCK_PATH >
    cfg runtime.cpu_lock_path（相对按引擎目录）> 默认
    data/locks/cpu-heavy.lock。与 resource_lock 解析顺序一致。"""
    import os
    from runtime.resource_lock import resolve_cpu_lock_path
    if os.environ.get("ENGINE_CPU_LOCK_PATH"):
        return resolve_cpu_lock_path()
    value = ((cfg or {}).get("runtime") or {}).get("cpu_lock_path")
    return resolve_cpu_lock_path(value if isinstance(value, str)
                                 and value.strip() else None)


def _command_needs_cpu_lock(args):
    """CLI 入口统一拿 CPU 重任务锁的命令（P0-2）。

    edit 全程持锁（含 preflight/FFmpeg/GTCRN/HyperFrames，内部
    GTCRN 同进程计数重入不死锁）；rea-deep process 持锁消费。
    其余命令不在 CLI 层拿锁：fetch/guard/discover/snapshot 是
    网络等待，candidates/benchmark/rea enqueue/params 是纯 I/O，
    transcribe 只在本地 ASR 入口内部拿锁（Groq 网络等待不占），
    remux-audio 只在真重混时由 remix_audio 内部拿锁（只改标注
    不拿）。"""
    if args.cmd == "edit":
        return True
    if args.cmd == "rea-deep" and args.action == "process":
        return True
    return False


def _add_evidence_args(p, *, checked_help):
    """QC 证据字段参数（P0-1）：edit/package 共用同一组，避免两处漂移。
    checked 类证据只能在观感门抽帧/试听后填，参数存在不等于可预填。"""
    p.add_argument("--source-identifier-checked", action="store_true",
                   help=checked_help)
    p.add_argument("--subtitle-sync-checked", action="store_true",
                   help=checked_help)
    p.add_argument("--decorative-border-checked", action="store_true",
                   help=checked_help)
    p.add_argument("--bgm-single-track-checked", action="store_true",
                   help=checked_help)
    p.add_argument("--ai-watermark-checked", action="store_true",
                   help=checked_help)
    p.add_argument("--internal-iterations", type=int, default=0,
                   help="内部迭代轮次（须>=3才送验收）")
    p.add_argument("--title-variant", action="append", default=[],
                   help="标题版本（可重复，须>=3个互异）")
    p.add_argument("--title-variant-style", action="append", default=[],
                   help="标题版本风格（可重复，须>=2种）")
    p.add_argument("--subtitle-text", default="",
                   help="字幕全文（合规审查；空=由字幕派生）")
    p.add_argument("--bgm-mood-match", default="",
                   help="BGM情绪匹配判定文本（试听后填）")
    p.add_argument("--pinned-comment", default="",
                   help="置顶评（合规审查）")


def _add_look_args(p):
    """观感门证据参数（package/quality/remux-audio 共用）。"""
    p.add_argument("--look-checked", action="store_true",
                   help="观感门已完成（抽帧+试听），pending不许打包")
    p.add_argument("--look-detail", default="",
                   help="观感判定结论（清晰/MV质感/封面/字幕对嘴等）")
    p.add_argument("--look-by", default="", help="观感判定人（agent/用户）")
    p.add_argument("--look-frame", action="append", default=[],
                   help="观感抽帧图路径（可重复，留痕）")


def _add_meta_override_args(p):
    """纯标注字段覆盖（不改变画面/音频本身）：改这些只重跑QC，
    绝不重渲。default=None 表示未显式给，不覆盖 meta。"""
    p.add_argument("--hook-type", default=None,
                   help="钩子型标注覆盖（只改meta+重跑QC）")
    p.add_argument("--highlight-at", type=float, default=None,
                   help="高光点秒标注覆盖（只改meta+重跑QC）")
    p.add_argument("--bgm-beat", type=float, default=None,
                   help="BGM卡点秒标注覆盖（只改meta+重跑QC；"
                        "改卡点实际位置用 remux-audio --bgm-start）")


def evidence_from_args(args):
    """CLI 证据参数 -> meta/EditSpec 字段 dict（纯函数可测）。"""
    return {
        "source_identifier_checked": args.source_identifier_checked,
        "subtitle_sync_checked": args.subtitle_sync_checked,
        "decorative_border_checked": args.decorative_border_checked,
        "bgm_single_track_checked": args.bgm_single_track_checked,
        "ai_watermark_checked": args.ai_watermark_checked,
        "internal_iterations": args.internal_iterations,
        "title_variants": list(args.title_variant),
        "title_variant_styles": list(args.title_variant_style),
        "subtitle_text": args.subtitle_text,
        "bgm_mood_match": args.bgm_mood_match,
        "pinned_comment": args.pinned_comment,
    }


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("url")
    f.add_argument("--force", action="store_true")
    f.add_argument("--allow-share-emergency", action="store_true",
                   help="分享页备份紧急兜底(默认关;主路径失效且确有必要才开,用后记录)")
    sub.add_parser("health")
    sub.add_parser("benchmark")
    e = sub.add_parser("edit"); e.add_argument("source")
    e.add_argument("--template", default="romantic")
    e.add_argument("--start", type=float, default=0.0)
    e.add_argument("--duration", type=float, default=20.0)
    e.add_argument("--title", default=""); e.add_argument("--caption", default="")
    e.add_argument("--output", default="")
    e.add_argument("--crf", type=int, default=19)
    e.add_argument("--focus-x", type=float, default=None,
                   help="人工静态裁切焦点(源宽比例)；显式给出时优先于"
                        "人脸跟踪，不给则横屏默认跟踪、回退焦点0.5")
    e.add_argument("--no-face-track", action="store_true",
                   help="关闭人脸跟踪构图（默认开：横屏跟随主主体/"
                        "双人分屏，失败回退静态focus_x并在meta留痕）")
    e.add_argument("--kicker", default="")
    e.add_argument("--bgm", default="", help="背景音乐文件路径")
    e.add_argument("--bgm-title", default="")
    e.add_argument("--bgm-volume", type=float, default=0.16)
    e.add_argument("--bgm-start", type=float, default=0.0)
    e.add_argument("--bgm-beat", type=float, default=-1.0)
    e.add_argument("--no-audio-clean", action="store_true",
                   help="关闭源背景音清除（默认开：叠BGM前GTCRN+谱门控"
                        "只留人声；输出恒立体声48kHz）")
    e.add_argument("--audio-clean-model", default="",
                   help="GTCRN模型路径（空=editing/models/gtcrn_simple.onnx）")
    e.add_argument("--audio-mix-ratio", type=float, default=None,
                   help="源音干湿混合清理占比0-1（默认纯清理1.0，硬规矩"
                        "清干净只留人声；显式<1才开全程混合，meta留痕）")
    e.add_argument("--no-laugh-protect", action="store_true",
                   help="关闭笑声保护（默认开：笑声段局部保能量）")
    e.add_argument("--no-color-grade", action="store_true",
                   help="关闭逐片自适应调色（默认开：测实际裁切窗→"
                        "专属参数→复测；关后旧固定配方）")
    e.add_argument("--grade", default="",
                   help="人工调色滤镜串（优先于自适应调色）")
    e.add_argument("--no-golden-check", action="store_true",
                   help="关闭金标质检（默认开：标题撕裂/色块像素检查"
                        "+字幕起音对齐，gate分级判定）")
    e.add_argument("--highlight-at", type=float, default=-1.0)
    e.add_argument("--highlight-text", default="")
    e.add_argument("--hook-type", default="")
    e.add_argument("--title-style", default="")
    e.add_argument("--crop-bottom-ratio", type=float, default=0.0,
                   help="裁掉源底部烧录字幕带比例(0-0.2),防双层字幕")
    e.add_argument("--transcript", default="",
                   help="转写 JSON（源时间轴 segments），自动裁成逐句字幕")
    e.add_argument("--subtitles-json", default="",
                   help="校对后字幕 JSON 列表（成片相对秒），优先于 --transcript")
    e.add_argument("--no-hyperframes", action="store_true",
                   help="关闭 HyperFrames 包装层（默认开；关后回旧 drawtext/ASS 烧录）")
    e.add_argument("--packaging-style", default="highlight",
                   choices=["highlight", "editorial", "kinetic"])
    e.add_argument("--title-accent", default="", help="标题强调词")
    e.add_argument("--no-highlight-v4", "--no-highlight-shadow",
                   dest="no_highlight_v4", action="store_true",
                   help="关闭高光v4生产定秒（默认开；关后纯B1/manual旧行为，"
                        "不判读不落日志）")
    e.add_argument("--highlight-context", default="",
                   help="highlight-prepare 产物 ctx.json（指纹校验后用其"
                        "候选池/B1基线定秒）")
    e.add_argument("--highlight-ranking-a", default="",
                   help="agent A 判读 ranking JSON（单判定秒）")
    e.add_argument("--highlight-ranking-b", default="",
                   help="agent B 判读 ranking JSON（双判分歧回退B1）")
    e.add_argument("--shadow-log", default="",
                   help="高光决策日志JSONL路径（空=data/highlight_shadow.jsonl）")
    e.add_argument("--shadow-desc", default="",
                   help="高光判读desc证据（空=用标题）")
    e.add_argument("--tags", default="", help="发布标签，逗号分隔（合规审查）")
    _add_evidence_args(
        e, checked_help="观感门抽帧/试听证据（渲染后判定，勿预填冒充）")
    e.add_argument("--preflight", action="store_true",
                   help="渲染前串联前置三门（源门+烧录预筛+BGM门），"
                        "reject/incomplete直接停不渲染")
    e.add_argument("--bgm-profile", default="",
                   help="preflight用BGM内容画像JSON")
    e.add_argument("--bgm-candidate", action="append", default=[],
                   help="preflight用BGM候选 曲名=音频路径（可重复）")
    e.add_argument("--bgm-template", default="",
                   help="preflight画像模板 humor_contrast/sassy_teasing/"
                        "romance/stage_game（弱画像补齐提示）")
    e.add_argument("--no-bgm", action="store_true",
                   help="人声密集无BGM纯人声：preflight跳过BGM语义门")
    e.add_argument("--preflight-json", default="",
                   help="已有preflight结果JSON文件（与--preflight二选一）")
    e.add_argument("--meta-out", default="",
                   help="meta落盘路径（空=成片旁 <clip>.meta.json；"
                        "后续补证据走quality/package注入，不重渲）")
    q = sub.add_parser("quality"); q.add_argument("clip")
    q.add_argument("--template", default=None)
    q.add_argument("--meta", default="",
                   help="edit输出meta JSON（带template时硬项证据）")
    _add_evidence_args(
        q, checked_help="观感门后证据注入（只重跑QC，不重渲）")
    _add_look_args(q)
    _add_meta_override_args(q)
    q.add_argument("--warning-disposition", action="append", default=[],
                   help="warnings处置 名=处置文本（可重复，写入meta）")
    q.add_argument("--meta-out", default="",
                   help="合并证据后的meta落盘路径（供package直接用）")
    sq = sub.add_parser("source-quality"); sq.add_argument("source")
    sq.add_argument("--start", type=float, default=0.0)
    sq.add_argument("--duration", type=float, default=0.0)
    sq.add_argument("--focus-x", type=float, default=0.5)
    sq.add_argument("--crop-bottom-ratio", type=float, default=0.0)
    sq.add_argument("--no-clarity", action="store_true",
                    help="只查分辨率/码率/fps(清晰度未测只能条件放行)")
    sq.add_argument("--burned-prescreen", action="store_true",
                    help="附带烧录预筛(suspect/watch 只降条件放行强制目检)")
    bp = sub.add_parser("burned-prescreen"); bp.add_argument("source")
    bp.add_argument("--start", type=float, default=0.0)
    bp.add_argument("--duration", type=float, default=0.0)
    pk = sub.add_parser("package"); pk.add_argument("clip")
    pk.add_argument("--template", default="romantic")
    pk.add_argument("--title", required=True); pk.add_argument("--caption", default="")
    pk.add_argument("--tags", default=""); pk.add_argument("--music", default="")
    pk.add_argument("--time", default=""); pk.add_argument("--role", default="primary")
    pk.add_argument("--meta", default="", help="edit输出的meta JSON文件,质检硬项证据")
    _add_evidence_args(
        pk, checked_help="观感门后证据（覆盖meta同名字段）")
    _add_look_args(pk)
    _add_meta_override_args(pk)
    pk.add_argument("--meta-out", default="",
                    help="合并证据后的meta落盘路径")
    pk.add_argument("--warning-disposition", action="append", default=[],
                    help="warnings处置 名=处置文本（可重复，未处置不许打包）")
    pk.add_argument("--preflight-json", default="",
                    help="preflight结果JSON（覆盖meta.preflight）")
    pk.add_argument("--shadow-log", default="",
                    help="影子日志JSONL（打包时自动附最新补判记录）")
    pk.add_argument("--shadow-clip-id", default="",
                    help="影子clip_id（空=取meta.highlight_shadow.clip_id）")
    cd = sub.add_parser("candidates")
    cd.add_argument("--snapshots", default="")
    cd.add_argument("--history", default="data/history.jsonl")
    cd.add_argument("--out", default="")
    cd.add_argument("--top", type=int, default=20)
    tr = sub.add_parser("transcribe"); tr.add_argument("source")
    tr.add_argument("--model", default="small")
    tr.add_argument("--backend", default="", help="consensus/sensevoice/groq/local，空=读config")
    tr.add_argument("--min-s", type=float, default=30)
    tr.add_argument("--max-s", type=float, default=60)
    tr.add_argument("--out", default="")
    tr.add_argument("--prompt", default="")
    dv = sub.add_parser("discover")
    dv.add_argument("--hashtag-id", default="")
    dv.add_argument("--feed", action="store_true")
    dv.add_argument("--hot", action="store_true")
    sn = sub.add_parser("snapshot"); sn.add_argument("aweme_id")
    sub.add_parser("guard")
    hl = sub.add_parser("highlight"); hl.add_argument("source")
    hl.add_argument("--transcript", default="")
    hl.add_argument("--duration", type=float, default=0.0)
    hl.add_argument("--no-frame-diff", action="store_true")
    bf = sub.add_parser("bgm-fit")
    bf.add_argument("--template", default="",
                    help="画像模板（给模板时--profile可只填scene_en等）")
    bf.add_argument("--profile", default="",
                    help="内容画像JSON(scene_en/transcript_en/emotion_en/"
                         "positive_prompts/negative_prompts/highlight_sec/"
                         "duration_sec/bpm_range)")
    bf.add_argument("--candidate", action="append", required=True,
                    help="曲名=音频路径,可重复")
    rd = sub.add_parser("rea-deep",
                        help="rea深拆->对标学习环(异步抽查,不阻塞出片)")
    rd.add_argument("action", choices=["enqueue", "process", "params"])
    rd.add_argument("--meta", default="",
                    help="enqueue: 对标样本meta JSON(creator/tier/route_tags/"
                         "work_title/source_url/aweme_id)")
    rd.add_argument("--video", default="", help="enqueue: 本地原片路径")
    rd.add_argument("--breakdown", default="",
                    help="enqueue: 已有breakdown.json(干跑/复用,免重跑350s)")
    rd.add_argument("--limit", type=int, default=1,
                    help="process: 本轮消费上限(默认1,抽查)")
    rd.add_argument("--route-tag", default="", help="params: 按路线过滤")
    pf = sub.add_parser("preflight",
                        help="前置三门串联：源门+烧录预筛+BGM适配门")
    pf.add_argument("source")
    pf.add_argument("--start", type=float, default=0.0)
    pf.add_argument("--duration", type=float, default=0.0)
    pf.add_argument("--focus-x", type=float, default=0.5)
    pf.add_argument("--crop-bottom-ratio", type=float, default=0.0)
    pf.add_argument("--bgm-profile", default="",
                    help="BGM内容画像JSON（不给则BGM门not_run，verdict incomplete）")
    pf.add_argument("--bgm-candidate", action="append", default=[],
                    help="BGM候选 曲名=音频路径（可重复）")
    pf.add_argument("--bgm-template", default="",
                    help="画像模板 humor_contrast/sassy_teasing/romance/"
                         "stage_game（与--bgm-profile合并，显式字段优先）")
    pf.add_argument("--no-bgm", action="store_true",
                    help="人声密集无BGM纯人声：跳过BGM语义门")
    pf.add_argument("--out", default="", help="结果JSON落盘路径")
    hp = sub.add_parser(
        "highlight-prepare",
        help="高光判读包：信号+B1基线+v4候选池+双判prompt+指纹 -> ctx.json")
    hp.add_argument("source")
    hp.add_argument("--start", type=float, default=0.0)
    hp.add_argument("--duration", type=float, default=20.0)
    hp.add_argument("--template", default="humor")
    hp.add_argument("--title", default="")
    hp.add_argument("--shadow-desc", default="",
                    help="判读desc证据（空=用标题）")
    hp.add_argument("--transcript", default="",
                    help="转写 JSON（源时间轴 segments），自动裁成逐句字幕")
    hp.add_argument("--subtitles-json", default="",
                    help="校对后字幕 JSON 列表（成片相对秒），优先于 --transcript")
    hp.add_argument("--clip-id", default="")
    hp.add_argument("--out", default="",
                    help="ctx.json 落盘路径（空=stdout 打印完整 ctx）")
    sp = sub.add_parser("shadow-pending",
                        help="取旧pending判读prompt（转生产后正常流程不再产生，仅历史记录）")
    sp.add_argument("--clip-id", default="")
    sp.add_argument("--shadow-log", default="")
    sc = sub.add_parser("shadow-complete",
                        help="用ranking JSON文件补判旧pending（历史审计）")
    sc.add_argument("--ranking-a", required=True,
                    help="A判读ranking JSON文件（单判定影子秒）")
    sc.add_argument("--ranking-b", default="",
                    help="B判读ranking JSON文件（只出双判分歧信号）")
    sc.add_argument("--clip-id", default="")
    sc.add_argument("--shadow-log", default="")
    ra = sub.add_parser(
        "remux-audio",
        help="只改BGM起点/音量/曲目时重混音轨（视频流copy不重渲）；"
             "只改--bgm-beat标注则不跑ffmpeg、只更新meta+重跑QC")
    ra.add_argument("clip")
    ra.add_argument("--meta", required=True,
                    help="edit输出meta JSON（须含source/start_s/duration_s/"
                         "bgm_path；旧meta缺bgm_start_s/bgm_volume时"
                         "显式给--bgm-start/--bgm-volume）")
    ra.add_argument("--template", default=None)
    ra.add_argument("--bgm", default=None, help="新BGM文件（换曲才给）")
    ra.add_argument("--bgm-title", default=None)
    ra.add_argument("--bgm-start", type=float, default=None,
                    help="BGM曲内起始秒（卡点实际位置由此决定）")
    ra.add_argument("--bgm-volume", type=float, default=None)
    ra.add_argument("--no-audio-clean", action="store_true",
                    help="重混时不清除源背景音（默认清：GTCRN+谱门控"
                         "只留人声再叠BGM，输出立体声48kHz）")
    ra.add_argument("--audio-clean-model", default="",
                    help="GTCRN模型路径（空=默认模型）")
    ra.add_argument("--audio-mix-ratio", type=float, default=None,
                    help="源音干湿混合清理占比0-1（默认纯清理1.0）")
    ra.add_argument("--no-laugh-protect", action="store_true",
                    help="关闭笑声保护（默认开）")
    ra.add_argument("--output", default="",
                    help="输出成片（空=原地替换clip，视频流copy）")
    ra.add_argument("--meta-out", default="",
                    help="更新后meta落盘（空=写回--meta路径）")
    _add_evidence_args(
        ra, checked_help="观感门后证据注入（随remux一并合并）")
    _add_look_args(ra)
    _add_meta_override_args(ra)
    return parser


def _bgm_candidates(items):
    cands = {}
    for item in items or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise ValueError(f"BGM候选格式须为 曲名=音频路径，got {item!r}")
        cands[name] = path
    return cands


def _run_preflight_cli(source, start, duration, focus_x, crop_bottom_ratio,
                       bgm_profile_path, bgm_candidate_items,
                       bgm_template="", no_bgm=False):
    from quality.preflight import run_preflight
    profile = None
    if bgm_profile_path:
        profile = json.loads(Path(bgm_profile_path)
                             .read_text(encoding="utf-8"))
    if bgm_template:
        profile = dict(profile or {}, template=bgm_template)
    return run_preflight(
        source, start_s=start, duration_s=duration or None,
        focus_x=focus_x, crop_bottom_ratio=crop_bottom_ratio,
        bgm_profile=profile,
        bgm_candidates=_bgm_candidates(bgm_candidate_items) or None,
        no_bgm=no_bgm)


def edit_spec_from_args(args, cfg, subtitles, preflight=None,
                        voice_onsets=None):
    """CLI edit 参数 -> EditSpec（纯组装可测，证据字段全注入）。"""
    from editing.pipeline import EditSpec
    ev = evidence_from_args(args)
    highlight_context = {}
    if getattr(args, "highlight_context", ""):
        try:
            highlight_context = json.loads(
                Path(args.highlight_context).read_text(encoding="utf-8"))
            if not isinstance(highlight_context, dict):
                raise ValueError("ctx 不是 JSON 对象")
        except Exception as exc:
            # ctx 读不了不阻断渲染：决策层按 context_mismatch 回退 B1 留痕
            highlight_context = {"_load_error":
                                 f"{type(exc).__name__}: {exc}"}
    prod_cfg = cfg.get("highlight_production") or {}
    legacy_cfg = cfg.get("highlight_shadow") or {}
    return EditSpec(
        source=args.source, template=args.template, start_s=args.start,
        duration_s=args.duration, title=args.title, caption=args.caption,
        output=args.output, subtitles=subtitles, crf=args.crf,
        focus_x=(args.focus_x if getattr(args, "focus_x", None)
                 is not None else 0.5),
        face_track_enabled=(
            not getattr(args, "no_face_track", False)
            and cfg.get("face_track", {}).get("enabled", True)),
        face_track_manual=getattr(args, "focus_x", None) is not None,
        face_track_min_detect_rate=float(
            cfg.get("face_track", {}).get("min_detect_rate", 0.5)),
        kicker=args.kicker, bgm_path=args.bgm,
        bgm_title=args.bgm_title, bgm_volume=args.bgm_volume,
        bgm_start_s=args.bgm_start, bgm_beat_s=args.bgm_beat,
        audio_clean_enabled=(
            not args.no_audio_clean
            and cfg.get("audio_clean", {}).get("enabled", True)),
        audio_clean_model=args.audio_clean_model,
        audio_clean_alpha=cfg.get("audio_clean", {}).get("alpha", 2.0),
        audio_clean_floor=cfg.get("audio_clean", {}).get("floor", 0.05),
        audio_clean_gate_floor=cfg.get("audio_clean", {}).get(
            "gate_floor", 0.22),
        audio_mix_ratio=getattr(args, "audio_mix_ratio", None),
        audio_laugh_protect=(
            not getattr(args, "no_laugh_protect", False)
            and cfg.get("audio_clean", {}).get("laugh_protect", True)),
        color_grade_enabled=(
            not getattr(args, "no_color_grade", False)
            and cfg.get("color_grade", {}).get("enabled", True)),
        color_grade_manual=getattr(args, "grade", "") or "",
        quality_golden_enabled=(
            not getattr(args, "no_golden_check", False)
            and cfg.get("quality_golden", {}).get("enabled", True)),
        voice_onsets=list(voice_onsets or []),
        highlight_at_s=args.highlight_at,
        highlight_text=args.highlight_text, hook_type=args.hook_type,
        crop_bottom_ratio=args.crop_bottom_ratio,
        title_style=args.title_style,
        use_hyperframes=(not args.no_hyperframes
                         and cfg.get("packaging", {}).get(
                             "hyperframes_enabled", True)),
        packaging_style=args.packaging_style,
        title_accent=args.title_accent,
        highlight_shadow_enabled=(
            not args.no_highlight_v4
            and prod_cfg.get("enabled",
                             legacy_cfg.get("enabled", True))),
        highlight_v4_enabled=(
            not args.no_highlight_v4
            and prod_cfg.get("enabled",
                             legacy_cfg.get("enabled", True))),
        highlight_shadow_log=args.shadow_log or prod_cfg.get("log", "")
        or legacy_cfg.get("log", ""),
        highlight_context=highlight_context,
        highlight_ranking_a=getattr(args, "highlight_ranking_a", ""),
        highlight_ranking_b=getattr(args, "highlight_ranking_b", ""),
        highlight_manual=args.highlight_at >= 0,
        highlight_min_confidence=float(
            prod_cfg.get("min_confidence", 0.45)),
        shadow_desc=args.shadow_desc,
        shadow_segments=subtitles,
        tags=[t for t in args.tags.split(",") if t],
        preflight=preflight or {},
        **ev)


def meta_from_args(args, meta):
    """证据/观感/标注覆盖合并进 meta（quality/package/remux 共用）。

    效率修复A：checked/look/hook/highlight/bgm_beat 都是纯证据或
    标注，注入后只重跑 QC，绝不触发重渲。只覆盖 CLI 显式给的
    值，未给的参数不许把 meta 里已有证据清掉。"""
    meta = dict(meta or {})
    ev = evidence_from_args(args)
    for key, val in ev.items():
        if val not in (False, 0, "", []):
            meta[key] = val
    # 纯标注覆盖：None=未显式给，不动 meta
    for attr, key in (("hook_type", "hook_type"),
                      ("highlight_at", "highlight_at_s"),
                      ("bgm_beat", "bgm_beat_s")):
        val = getattr(args, attr, None)
        if val is not None:
            meta[key] = val
    if getattr(args, "tags", ""):
        meta["tags"] = [t for t in args.tags.split(",") if t]
    if getattr(args, "preflight_json", ""):
        meta["preflight"] = json.loads(
            Path(args.preflight_json).read_text(encoding="utf-8"))
    if getattr(args, "look_checked", False):
        meta["look_checked"] = True
        meta["look_check_detail"] = args.look_detail
        meta["look_checked_by"] = args.look_by
        meta["look_frames"] = list(args.look_frame)
    disposition = dict(meta.get("warnings_disposition") or {})
    for item in getattr(args, "warning_disposition", []) or []:
        name, _, text = item.partition("=")
        if not name or not text:
            raise ValueError(
                f"warning处置格式须为 名=处置文本，got {item!r}")
        disposition[name] = text
    if disposition:
        meta["warnings_disposition"] = disposition
    shadow = meta.get("highlight_shadow") or {}
    if (shadow.get("shadow") or {}).get("status") == "pending_judge":
        from editing.highlight_shadow import latest_shadow_record
        clip_id = getattr(args, "shadow_clip_id", "") or shadow.get("clip_id")
        latest = latest_shadow_record(
            getattr(args, "shadow_log", "") or None, clip_id)
        if latest and (latest.get("shadow") or {}).get(
                "status") != "pending_judge":
            latest["enabled"] = shadow.get("enabled", True)
            meta["highlight_shadow"] = latest
    return meta


def package_meta_from_args(args, meta):
    """兼容旧名：package 证据合并 = meta_from_args。"""
    return meta_from_args(args, meta)


def enrich_edit_meta(result, args):
    """edit 结果补齐增量路径所需字段（cli层，不碰pipeline）：
    bgm_start_s/bgm_volume 供 remux-audio 判断是否真需重混。"""
    result = dict(result)
    result.setdefault("bgm_start_s", args.bgm_start)
    result.setdefault("bgm_volume", args.bgm_volume)
    result.setdefault("focus_x", args.focus_x
                      if getattr(args, "focus_x", None) is not None
                      else 0.5)
    return result


def write_meta(meta, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return str(path)


def plan_audio_remux(meta, bgm=None, bgm_start=None, bgm_volume=None):
    """判断音频变更是否真需重混（纯函数可测）。

    只改 bgm_beat 标注不在此列（meta_from_args 已处理）。
    显式给的新值与 meta 现值相同 -> annotation_only，不跑 ffmpeg。
    meta 缺现值（旧meta）时显式给值一律按需重混处理，不猜。"""
    changes = {}
    for key, new in (("bgm_path", bgm), ("bgm_start_s", bgm_start),
                     ("bgm_volume", bgm_volume)):
        if new is None:
            continue
        old = meta.get(key)
        if old is None or old != new:
            changes[key] = {"old": old, "new": new}
    return {"remix": bool(changes), "changes": changes}


def remix_audio(clip, meta, out, bgm_path, bgm_start_s, bgm_volume,
                audio_clean_enabled=True, audio_clean_model="",
                audio_clean_alpha=2.0, audio_clean_floor=0.05,
                audio_clean_gate_floor=0.22, audio_clean_num_threads=None,
                cpu_lock_path=None, evidence_out=None,
                audio_mix_ratio=None, audio_laugh_protect=True):
    """只重混音轨：视频流 copy（零重编码）。叠 BGM 前默认清除源
    背景音（GTCRN+谱门控只留人声，2026-12-23 硬规矩），人声居中
    升混立体声、BGM 保持立体声，最终统一 48kHz 立体声输出。
    无 BGM 时只做原声 loudnorm+淡出（仍锁立体声 48kHz）。
    真重混是 CPU 重任务（ffmpeg+GTCRN）：持跨进程锁，内部
    clean_source_audio 同锁计数重入。只改标注的路径不进这里。"""
    from runtime.resource_lock import cpu_heavy_lock
    with cpu_heavy_lock(cpu_lock_path):
        return _remix_audio_locked(
            clip, meta, out, bgm_path, bgm_start_s, bgm_volume,
            audio_clean_enabled=audio_clean_enabled,
            audio_clean_model=audio_clean_model,
            audio_clean_alpha=audio_clean_alpha,
            audio_clean_floor=audio_clean_floor,
            audio_clean_gate_floor=audio_clean_gate_floor,
            audio_clean_num_threads=audio_clean_num_threads,
            cpu_lock_path=cpu_lock_path, evidence_out=evidence_out,
            audio_mix_ratio=audio_mix_ratio,
            audio_laugh_protect=audio_laugh_protect)


def _remix_audio_locked(clip, meta, out, bgm_path, bgm_start_s, bgm_volume,
                        audio_clean_enabled=True, audio_clean_model="",
                        audio_clean_alpha=2.0, audio_clean_floor=0.05,
                        audio_clean_gate_floor=0.22,
                        audio_clean_num_threads=None, cpu_lock_path=None,
                        evidence_out=None, audio_mix_ratio=None,
                        audio_laugh_protect=True):
    import subprocess
    duration = float(meta["duration_s"])
    fade_out_start = max(duration - 0.5, 0)
    stereo48 = "aresample=48000,aformat=channel_layouts=stereo"
    inputs = ["-i", str(clip),
              "-ss", str(meta.get("start_s", 0.0)), "-t", str(duration),
              "-i", str(Path(meta["source"]).expanduser())]
    voice_idx = 1
    if bgm_path and audio_clean_enabled:
        from editing.audio_clean import clean_source_audio
        voice_wav, evidence = clean_source_audio(
            str(Path(meta["source"]).expanduser()),
            float(meta.get("start_s", 0.0)), duration,
            speech_segments=meta.get("subtitle_track") or [],
            model_path=audio_clean_model or None,
            alpha=audio_clean_alpha, floor=audio_clean_floor,
            gate_floor=audio_clean_gate_floor,
            num_threads=audio_clean_num_threads,
            cpu_lock_path=cpu_lock_path, mix_ratio=audio_mix_ratio,
            laugh_protect=audio_laugh_protect,
            cache_dir=str(ENGINE_DIR / "data" / "audio_clean_cache"))
        inputs += ["-i", voice_wav]
        voice_idx = 2
        if evidence_out is not None:
            evidence_out.update(evidence)
    elif evidence_out is not None:
        evidence_out.update({"enabled": False, "method": None,
                             "output_sample_rate": 48000,
                             "output_channels": 2})
    if bgm_path:
        bgm_idx = voice_idx + 1
        inputs += ["-stream_loop", "-1", "-ss", str(bgm_start_s),
                   "-t", str(duration), "-i",
                   str(Path(bgm_path).expanduser())]
        fc = (f"[{voice_idx}:a]highpass=f=80,{stereo48},"
              f"loudnorm=I=-14:TP=-1.5:LRA=11,asplit=2[orig][key];"
              f"[{bgm_idx}:a]{stereo48},volume={bgm_volume},"
              f"afade=t=out:st={fade_out_start}:d=0.5[bgmraw];"
              f"[bgmraw][key]sidechaincompress=threshold=0.02:ratio=8:"
              f"attack=20:release=300[bgm];"
              f"[orig][bgm]amix=inputs=2:duration=first:"
              f"dropout_transition=0:normalize=0,"
              f"loudnorm=I=-14:TP=-1.5:LRA=11,{stereo48},"
              f"afade=t=out:st={fade_out_start}:d=0.5[a]")
    else:
        fc = (f"[1:a]loudnorm=I=-14:TP=-1.5:LRA=11,{stereo48},"
              f"afade=t=out:st={fade_out_start}:d=0.5[a]")
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs,
           "-filter_complex", fc, "-map", "0:v", "-c:v", "copy",
           "-map", "[a]", "-c:a", "aac", "-b:a", "160k",
           "-ac", "2", "-ar", "48000",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"remux-audio ffmpeg failed: {proc.stderr[-800:]}")
    return str(out)


def main(argv=None):
    _ensure_tmpdir()  # 重活前先定 TMPDIR（P2-1），--help 亦然
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config()
    if _command_needs_cpu_lock(args):
        # CPU 重任务在 CLI 入口统一取得跨进程锁（P0-2）：edit 内
        # GTCRN、rea process 内消费都同锁计数重入，不重复 flock。
        # 异常/SystemExit 时上下文管理器释放；进程被终止时内核释放。
        from runtime.resource_lock import cpu_heavy_lock
        with cpu_heavy_lock(_cpu_lock_path(cfg)):
            return _dispatch(args, cfg, parser)
    return _dispatch(args, cfg, parser)


def _dispatch(args, cfg, parser):
    if args.cmd == "fetch":
        router = SourcingRouter(
            default_adapters(cfg, allow_share_emergency=args.allow_share_emergency),
            ENGINE_DIR / cfg["sourcing"]["output_dir"],
            ENGINE_DIR / cfg["sourcing"]["registry"])
        result = router.fetch(args.url, force=args.force)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.cmd == "health":
        up, detail = DTKAdapter(cfg["sourcing"]["dtk_base_url"]).health()
        print(json.dumps({
            "dtk": {"up": up, "detail": detail},
            "yt_dlp_bin_exists": (ENGINE_DIR / ".venv/bin/yt-dlp").exists(),
            "playwright_python_exists":
                Path(cfg["sourcing"]["playwright_python"]).expanduser().exists(),
        }, ensure_ascii=False, indent=2))
    elif args.cmd == "edit":
        from editing.pipeline import clip_subtitles, render_clip
        from quality.gate import check_clip
        subtitles = []
        voice_onsets = []
        if args.transcript:
            # 转写分句起音作字幕对齐真值（字幕可被校对版覆盖，
            # 起音仍以转写为准，不只喂笑声 onset）
            segs = json.loads(Path(args.transcript)
                              .read_text(encoding="utf-8"))["segments"]
            voice_onsets = [s["start"] for s in clip_subtitles(
                segs, args.start, args.duration)]
            if not args.subtitles_json:
                subtitles = clip_subtitles(segs, args.start, args.duration)
        if args.subtitles_json:
            subtitles = json.loads(Path(args.subtitles_json)
                                   .read_text(encoding="utf-8"))
        # 前置三门串联（P0-2）：--preflight 现跑或 --preflight-json
        # 引用已有结果；reject/incomplete 直接停，不渲染不凑数。
        preflight = None
        if args.preflight and args.preflight_json:
            parser.error("--preflight 与 --preflight-json 二选一")
        if args.preflight:
            preflight = _run_preflight_cli(
                args.source, args.start, args.duration,
                args.focus_x if args.focus_x is not None else 0.5,
                args.crop_bottom_ratio, args.bgm_profile,
                args.bgm_candidate, bgm_template=args.bgm_template,
                no_bgm=args.no_bgm)
        elif args.preflight_json:
            preflight = json.loads(Path(args.preflight_json)
                                   .read_text(encoding="utf-8"))
        if preflight is not None and preflight.get("verdict") not in (
                "pass", "conditional"):
            print(json.dumps({"preflight": preflight,
                              "error": "前置门未过，停止渲染"},
                             ensure_ascii=False, indent=2))
            raise SystemExit(2)
        result = enrich_edit_meta(render_clip(edit_spec_from_args(
            args, cfg, subtitles, preflight=preflight,
            voice_onsets=voice_onsets)), args)
        result["quality"] = check_clip(result["clip"], args.template,
                                       meta=result)
        # meta 自动落盘：后续补证据/改标注走 quality/package 注入，
        # 改音频走 remux-audio，都不再重渲整片。
        meta_path = args.meta_out or str(
            Path(result["clip"]).with_suffix(".meta.json"))
        result["meta_path"] = write_meta(result, meta_path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.cmd == "source-quality":
        from quality.source_gate import check_source
        print(json.dumps(check_source(
            args.source, start_s=args.start,
            duration_s=args.duration or None, focus_x=args.focus_x,
            crop_bottom_ratio=args.crop_bottom_ratio,
            measure_clarity=not args.no_clarity,
            burned_prescreen=args.burned_prescreen),
            ensure_ascii=False, indent=2))
    elif args.cmd == "burned-prescreen":
        from quality.burned_prescreen import prescreen_source
        print(json.dumps(prescreen_source(
            args.source, start_s=args.start,
            duration_s=args.duration or None),
            ensure_ascii=False, indent=2))
    elif args.cmd == "quality":
        # 增量路径：证据/标注注入后只重跑QC，绝不重渲。
        from quality.gate import check_clip
        meta = (json.loads(Path(args.meta).read_text(encoding="utf-8"))
                if args.meta else {})
        meta = meta_from_args(args, meta)
        template = args.template or meta.get("template")
        quality = check_clip(args.clip, template, meta=meta)
        out = {"quality": quality, "rerendered": False}
        if args.meta_out:
            out["meta_path"] = write_meta(meta, args.meta_out)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.cmd == "package":
        from publish.package import build_package
        from quality.gate import check_clip
        meta = json.loads(Path(args.meta).read_text(encoding='utf-8')) if args.meta else {}
        meta = package_meta_from_args(args, meta)
        if args.meta_out:
            write_meta(meta, args.meta_out)
        quality = check_clip(args.clip, args.template, meta=meta)
        pkg = build_package(
            {**meta, "clip": args.clip, "template": args.template}, quality,
            title=args.title, caption=args.caption,
            tags=[t for t in args.tags.split(",") if t],
            music=args.music, suggested_time=args.time, role=args.role,
            out_dir=str(ENGINE_DIR / "data/packages"))
        print(json.dumps(pkg, ensure_ascii=False, indent=2))
    elif args.cmd == "benchmark":
        lib = TeardownLibrary(ENGINE_DIR / cfg["benchmark"]["teardowns"])
        print(json.dumps(lib.creators(), ensure_ascii=False, indent=2))
    elif args.cmd == "transcribe":
        from editing.transcribe import (save_transcript, select_highlight,
                                        transcribe)
        tcfg = cfg.get("transcription") or {}
        result = transcribe(
            args.source, model_size=args.model,
            prompt=args.prompt or None, backend=args.backend or None,
            cpu_lock_path=_cpu_lock_path(cfg),
            sensevoice_num_threads=tcfg.get("sensevoice_num_threads"),
            whisper_cpu_threads=tcfg.get("whisper_cpu_threads"),
            whisper_num_workers=tcfg.get("whisper_num_workers"))
        result["highlight"] = select_highlight(
            result["segments"], min_s=args.min_s, max_s=args.max_s)
        if args.out:
            save_transcript(result, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.cmd == "highlight":
        from editing.highlight import (audio_rms_series, frame_diff_series,
                                       score_highlights)
        from editing.pipeline import probe_size
        dur = args.duration or probe_size(args.source)[2]
        segs = []
        if args.transcript:
            data = json.loads(Path(args.transcript).read_text(encoding="utf-8"))
            segs = data.get("segments", data)
        result = score_highlights(
            dur, segments=segs, audio_rms=audio_rms_series(args.source),
            frame_diff=None if args.no_frame_diff else frame_diff_series(args.source))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.cmd in ("discover", "snapshot", "guard"):
        from sourcing.douyin_guest import DouyinGuestClient
        from sourcing.guard import DouyinGuard, GuardDenied
        gcfg = cfg["sourcing"].get("douyin_guard", {})
        guard = DouyinGuard(
            ENGINE_DIR / gcfg.get("state", "data/douyin_guard.json"),
            daily_budget=gcfg.get("daily_budget", 150),
            min_interval_s=gcfg.get("min_interval_s", 3),
            max_interval_s=gcfg.get("max_interval_s", 8),
            snapshot_interval_s=gcfg.get("snapshot_interval_min", 15) * 60,
            backoff_s=gcfg.get("backoff_hours", 4) * 3600)
        client = DouyinGuestClient(guard)
        try:
            if args.cmd == "guard":
                print(json.dumps(guard.status(), ensure_ascii=False, indent=2))
            elif args.cmd == "snapshot":
                snap = client.snapshot(args.aweme_id)
                if not snap.get("cached"):
                    out = ENGINE_DIR / gcfg.get("snapshots", "data/snapshots.jsonl")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with out.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(snap, ensure_ascii=False) + "\n")
                print(json.dumps(snap, ensure_ascii=False, indent=2))
            else:
                if args.hashtag_id:
                    found = client.discover_challenge(args.hashtag_id)
                    mode = f"challenge:{args.hashtag_id}"
                elif args.feed:
                    found = client.discover_feed()
                    mode = "feed"
                elif args.hot:
                    print(json.dumps({"mode": "hot",
                                      "words": client.hot_words()},
                                     ensure_ascii=False, indent=2))
                    return
                else:
                    parser.error("discover 需要 --hashtag-id / --feed / --hot")
                out = ENGINE_DIR / gcfg.get("discovered", "data/discovered.jsonl")
                out.parent.mkdir(parents=True, exist_ok=True)
                seen = set()
                if out.exists():
                    for line in out.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            seen.add(json.loads(line).get("aweme_id"))
                new = [f for f in found if f["aweme_id"] not in seen]
                with out.open("a", encoding="utf-8") as fh:
                    for f in new:
                        fh.write(json.dumps(f, ensure_ascii=False) + "\n")
                print(json.dumps({
                    "mode": mode, "found": len(found), "new": len(new),
                    "route_matched_new": sum(1 for f in new if f["route_tags"]),
                    "guard": guard.status(),
                    "items": [{"aweme_id": f["aweme_id"],
                               "desc": f["desc"][:60],
                               "route_tags": f["route_tags"],
                               "hashtags": f["hashtags"]}
                              for f in new[:15]],
                }, ensure_ascii=False, indent=2))
        except GuardDenied as denied:
            print(json.dumps({"guard_denied": denied.reason,
                              "retry_after_s": denied.retry_after_s,
                              "guard": guard.status()},
                             ensure_ascii=False, indent=2))
    elif args.cmd == "bgm-fit":
        from editing.bgm_fit import gate_report, profile_from_dict, rank_candidates
        raw = (json.loads(Path(args.profile).read_text(encoding="utf-8"))
               if args.profile else {})
        if args.template:
            raw = dict(raw, template=args.template)
        profile = profile_from_dict(raw)
        cands = {}
        for item in args.candidate:
            name, _, path = item.partition("=")
            cands[name] = path
        scores = rank_candidates(profile, cands)
        print(json.dumps(gate_report(profile, scores),
                         ensure_ascii=False, indent=2))
    elif args.cmd == "candidates":
        from candqueue.candidates import build_candidates, load_jsonl, pick_daily
        lib = TeardownLibrary(ENGINE_DIR / cfg["benchmark"]["teardowns"])
        snapshots = None
        if args.snapshots:
            from candqueue.heat_engine import load_snapshots
            snapshots = load_snapshots(args.snapshots)
        registry_path = ENGINE_DIR / cfg["sourcing"]["registry"]
        # 本地缓存原片认账（文件名 douyin_<id>.mp4 / huya_<id>.mp4），
        # 避免已缓存还报 fetch_source 重复取源（护栏：缓存不重复取）。
        local_ids = set()
        for f in registry_path.parent.glob("*.mp4"):
            for prefix in ("douyin_", "huya_"):
                if f.name.startswith(prefix) and f.stem[len(prefix):].isdigit():
                    local_ids.add(f"{prefix[:-1]}:{f.stem[len(prefix):]}")
        result = build_candidates(
            lib.load(), snapshots=snapshots,
            history=load_jsonl(str(ENGINE_DIR/args.history)) if args.history and (ENGINE_DIR/args.history).exists() else [],
            registry=load_jsonl(str(registry_path)) if registry_path.exists() else [],
            cooldown_days=cfg["queue"].get("cooldown_days", 3),
            min_base_views=cfg["queue"].get("min_base_views", 1000),
            known_blockers=cfg["sourcing"].get("known_blockers"),
            local_source_ids=local_ids)
        result["queue"] = result["queue"][:args.top]
        result["daily"] = pick_daily(result["queue"])
        result["summary"] = {
            lane: len(result[lane]) for lane in ("queue", "observation", "excluded")}
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            out = Path(args.out)
            if not out.is_absolute():
                out = ENGINE_DIR / out
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text + "\n", encoding="utf-8")
            print(json.dumps({"summary": result["summary"],
                              "daily_primary": (result["daily"]["primary"] or {}).get("creator"),
                              "daily_backup": (result["daily"]["backup"] or {}).get("creator"),
                              "out": str(out)}, ensure_ascii=False, indent=2))
        else:
            print(text)
    elif args.cmd == "rea-deep":
        from benchmark.rea_loop import (enqueue_selected, learning_params,
                                        process_queue)
        if args.action == "enqueue":
            meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
            print(json.dumps(enqueue_selected(
                meta, args.video,
                breakdown_path=args.breakdown or None),
                ensure_ascii=False, indent=2))
        elif args.action == "process":
            # CLI 入口已持 CPU 锁；同路径传入 process_queue 计数重入
            print(json.dumps(process_queue(
                limit=args.limit, cpu_lock_path=_cpu_lock_path(cfg)),
                ensure_ascii=False, indent=2))
        else:
            lib = TeardownLibrary(ENGINE_DIR / cfg["benchmark"]["teardowns"])
            print(json.dumps(learning_params(
                lib, route_tag=args.route_tag or None),
                ensure_ascii=False, indent=2))
    elif args.cmd == "preflight":
        result = _run_preflight_cli(
            args.source, args.start, args.duration, args.focus_x,
            args.crop_bottom_ratio, args.bgm_profile, args.bgm_candidate,
            bgm_template=args.bgm_template, no_bgm=args.no_bgm)
        if args.out:
            Path(args.out).write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get("verdict") not in ("pass", "conditional"):
            raise SystemExit(2)
    elif args.cmd == "highlight-prepare":
        from editing.pipeline import build_highlight_context, clip_subtitles
        subtitles = []
        if args.subtitles_json:
            subtitles = json.loads(Path(args.subtitles_json)
                                   .read_text(encoding="utf-8"))
        elif args.transcript:
            segs = json.loads(Path(args.transcript)
                              .read_text(encoding="utf-8"))["segments"]
            subtitles = clip_subtitles(segs, args.start, args.duration)
        ctx = build_highlight_context(
            args.source, start_s=args.start, duration_s=args.duration,
            template=args.template, segments=subtitles,
            desc=args.shadow_desc or None, title=args.title,
            clip_id=args.clip_id)
        if args.out:
            Path(args.out).write_text(
                json.dumps(ctx, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
            print(json.dumps({
                "ctx": args.out, "clip_id": ctx["clip_id"],
                "fingerprint": ctx["fingerprint"],
                "b1_at_s": ctx["b1"]["at_s"],
                "pool_size": ctx["v4"]["pool_size"],
                "subtype": ctx["v4"]["subtype"],
                "peak_times_s": ctx["peak_times_s"],
                "next": "agent 读 ctx 的 prompt_a/prompt_b 判读，"
                        "ranking 写文件后 edit --highlight-context "
                        f"{args.out} --highlight-ranking-a <file> "
                        "[--highlight-ranking-b <file>]",
            }, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(ctx, ensure_ascii=False, indent=2))
    elif args.cmd == "shadow-pending":
        from editing.highlight_shadow import pending_shadow_record
        rec = pending_shadow_record(args.shadow_log or None,
                                    args.clip_id or None)
        if rec is None:
            print(json.dumps({"pending": None,
                              "error": "无 pending_judge 记录"},
                             ensure_ascii=False, indent=2))
            raise SystemExit(2)
        pend = rec.get("_pending") or {}
        print(json.dumps({
            "clip_id": rec.get("clip_id"), "status": "pending_judge",
            "prompt": pend.get("prompt"), "packet": pend.get("packet"),
            "next": "agent判读后把ranking JSON写文件，跑 "
                    "shadow-complete --ranking-a <file> [--ranking-b <file>]",
        }, ensure_ascii=False, indent=2))
    elif args.cmd == "shadow-complete":
        from editing.highlight_shadow import (complete_pending_shadow,
                                              judge_from_ranking_file)
        record = complete_pending_shadow(
            log_path=args.shadow_log or None,
            clip_id=args.clip_id or None,
            judge_a=judge_from_ranking_file(args.ranking_a),
            judge_b=(judge_from_ranking_file(args.ranking_b)
                     if args.ranking_b else None))
        print(json.dumps(record, ensure_ascii=False, indent=2))
    elif args.cmd == "remux-audio":
        # 增量路径：音频变更只重混音轨（视频copy），标注变更零ffmpeg。
        from quality.gate import check_clip
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
        plan = plan_audio_remux(meta, bgm=args.bgm,
                                bgm_start=args.bgm_start,
                                bgm_volume=args.bgm_volume)
        audio_clean_enabled = (
            not args.no_audio_clean
            and cfg.get("audio_clean", {}).get("enabled", True))
        # 清理开关与 meta 现状不一致也须真重混（旧成片未清源时，
        # 默认开 remux 即补清，不许只改标注冒充已清）
        if (meta.get("bgm_path") or args.bgm) and \
                bool((meta.get("audio_clean") or {}).get("enabled")) \
                != audio_clean_enabled:
            plan = {"remix": True, "changes": {
                **plan["changes"],
                "audio_clean_enabled": {
                    "old": bool((meta.get("audio_clean") or {})
                                .get("enabled")),
                    "new": audio_clean_enabled}}}
        meta = meta_from_args(args, meta)
        clip_out = args.clip
        if plan["remix"]:
            for field in ("source", "duration_s"):
                if not meta.get(field):
                    parser.error(f"remux-audio 需要 meta.{field}（旧meta缺失，"
                                 "须全量edit一次生成新meta）")
            bgm_path = args.bgm if args.bgm is not None else meta.get("bgm_path", "")
            bgm_start = (args.bgm_start if args.bgm_start is not None
                         else meta.get("bgm_start_s", 0.0))
            bgm_volume = (args.bgm_volume if args.bgm_volume is not None
                          else meta.get("bgm_volume", 0.16))
            clip_out = args.output or args.clip
            tmp_out = str(Path(clip_out).with_suffix(".remux-tmp.mp4"))
            clean_evidence = {}
            remix_audio(
                args.clip, meta, tmp_out, bgm_path, bgm_start, bgm_volume,
                audio_clean_enabled=audio_clean_enabled,
                audio_clean_model=args.audio_clean_model,
                audio_clean_alpha=cfg.get("audio_clean", {}).get(
                    "alpha", 2.0),
                audio_clean_floor=cfg.get("audio_clean", {}).get(
                    "floor", 0.05),
                audio_clean_gate_floor=cfg.get("audio_clean", {}).get(
                    "gate_floor", 0.22),
                audio_clean_num_threads=cfg.get("audio_clean", {}).get(
                    "num_threads"),
                cpu_lock_path=_cpu_lock_path(cfg),
                evidence_out=clean_evidence,
                audio_mix_ratio=getattr(args, "audio_mix_ratio", None),
                audio_laugh_protect=(
                    not getattr(args, "no_laugh_protect", False)
                    and cfg.get("audio_clean", {}).get(
                        "laugh_protect", True)))
            Path(tmp_out).replace(clip_out)
            meta.update({"clip": clip_out, "bgm_path": bgm_path,
                         "bgm_start_s": bgm_start,
                         "bgm_volume": bgm_volume,
                         "audio_clean": clean_evidence,
                         "audio_clean_enabled": audio_clean_enabled,
                         "audio_sample_rate": 48000, "audio_channels": 2})
            if args.bgm_title is not None:
                meta["bgm_title"] = args.bgm_title
        template = args.template or meta.get("template")
        quality = check_clip(clip_out, template, meta=meta)
        meta_path = write_meta(meta, args.meta_out or args.meta)
        print(json.dumps({
            "clip": clip_out, "remixed": plan["remix"],
            "changes": plan["changes"], "rerendered": False,
            "meta_path": meta_path, "quality": quality,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
