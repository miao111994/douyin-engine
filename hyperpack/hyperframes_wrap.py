"""HyperFrames 包装层适配（抖音引擎）。

分工（2026-12-21 审计结论）：
- ffmpeg 流水线继续管底片：取源、真 9:16 裁切、调色、BGM 混音、字幕文本双路校准。
- 本模块只做标题/逐句字幕/高光强调的 HTML 动效包装渲染，文本以我方校准为准，
  HyperFrames 只吃时间戳做呈现。

硬边界（写死，不可由调用方放宽）：
- CLI 锁版本 hyperframes@0.10.58，装在 hyperpack/hyperframes_cli/（npm 本地包）。
- 只调用本地 `render`；cloud / Studio / auth / publish 命令在本模块不存在入口。
- 遥测与更新检查写死禁用：HYPERFRAMES_NO_TELEMETRY=1、DO_NOT_TRACK=1、
  HYPERFRAMES_NO_UPDATE_CHECK=1；环境中任何 HEYGEN_* 变量一律剔除。
- GSAP 本地化（hyperpack/vendor/gsap.min.js），composition 不引用任何 CDN/外网。
- 浏览器二进制预置在 hyperpack/browser/（chrome-headless-shell），不运行时下载；
  TMPDIR 与帧缓存指工作区磁盘（/tmp 仅 512MB tmpfs，审计实测会撞低磁盘门）。
- media-use 不抽、不用；references/registry 组件抽取件在 hyperpack/hyperframes_refs/
  （Apache-2.0，含 LICENSE；来源 heygen-com/hyperframes v0.10.58）。

用法：
    from hyperpack.hyperframes_wrap import wrap_video
    wrap_video("base.mp4", "out.mp4", title="她等的人来了", title_accent="来了",
               subtitles=[{"start": 0.3, "end": 2.0, "text": "我都不好意思了",
                           "keywords": ["不好意思"]}],
               highlight_at=4.0)
"""
from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

PACKAGING_DIR = Path(__file__).resolve().parent
ENGINE_DIR = PACKAGING_DIR.parent
CLI_BIN = PACKAGING_DIR / "hyperframes_cli" / "node_modules" / ".bin" / "hyperframes"
BROWSER_BIN = (
    PACKAGING_DIR / "browser" / "chrome-headless-shell-linux64" / "chrome-headless-shell"
)
GSAP_JS = PACKAGING_DIR / "vendor" / "gsap.min.js"
RUNTIME_DIR = PACKAGING_DIR / ".runtime"  # TMPDIR/帧缓存/渲染工作区（工作区磁盘）

PINNED_VERSION = "0.10.58"
WIDTH, HEIGHT, FPS = 1080, 1920, 30

# 成片体积默认（2026-12-22 本地实验，见 hidden_files/rea-hyperframes-audit/hyperframes-size.md）：
# HyperFrames 直出约 14Mbps（15s=26.57MB）。包装后二次压制 libx264 veryfast CRF22：
# 15s=9.42MB、SSIM 0.9892、标题/字幕抽帧与原片无可见差。预算 10MB/15s≈0.667MB/s，
# 超预算（复杂画面）才兜底重压 CRF22+maxrate5M，保证体积不失控。
ENCODE_PRESET = "veryfast"
ENCODE_CRF = 22
SIZE_BUDGET_BYTES_PER_S = 10_000_000 / 15
FALLBACK_MAXRATE = "5M"
FALLBACK_BUFSIZE = "10M"


def encode_video_args(*, capped: bool = False) -> list:
    args = ["-c:v", "libx264", "-preset", ENCODE_PRESET, "-crf", str(ENCODE_CRF)]
    if capped:
        args += ["-maxrate", FALLBACK_MAXRATE, "-bufsize", FALLBACK_BUFSIZE]
    return args + ["-pix_fmt", "yuv420p"]


def size_budget_bytes(duration_s: float) -> int:
    return int(SIZE_BUDGET_BYTES_PER_S * duration_s)


# 二压预判（效率审计B）：底片 CRF22 码率是画面复杂度的代理。
# 实测样本：底片 0.815MB/s→成片未触发兜底(0.468MB/s)；
# 底片 1.77MB/s→成片触发 capped。阈值取 1.0MB/s，预判命中直接
# capped 一遍压，省掉先压一遍再丢弃的整片重压；预判未命中但
# 实际超预算时仍走兜底重压（正确性不依赖预判）。
PREDICT_CAP_BYTES_PER_S = 1_000_000


def predict_capped(base_bytes: int, duration_s: float) -> bool:
    if duration_s <= 0:
        return False
    return base_bytes / duration_s > PREDICT_CAP_BYTES_PER_S

# 字幕呈现样式：对应审计选定的三个 registry 组件的呈现语义（源码在 hyperframes_refs/registry/）。
STYLES = ("highlight", "editorial", "kinetic")


@dataclass
class Subtitle:
    start: float
    end: float
    text: str
    keywords: list = field(default_factory=list)

    @classmethod
    def coerce(cls, item):
        if isinstance(item, cls):
            return item
        return cls(
            start=float(item["start"]),
            end=float(item["end"]),
            text=str(item["text"]),
            keywords=list(item.get("keywords") or []),
        )


def _accent_html(text: str, accent: str | None, css_class: str) -> str:
    """转义后把 accent/关键词包成强调 span；找不到就原样返回（不硬凑）。"""
    if not accent or accent not in text:
        return html.escape(text)
    before, _, after = text.partition(accent)
    return (
        f"{html.escape(before)}"
        f'<span class="{css_class}">{html.escape(accent)}</span>'
        f"{html.escape(after)}"
    )


def _subtitle_html(sub: Subtitle) -> str:
    out = html.escape(sub.text)
    for kw in sub.keywords:
        if kw and kw in sub.text:
            out = out.replace(html.escape(kw), f'<span class="kw">{html.escape(kw)}</span>', 1)
    return out


def build_composition_html(
    *,
    title: str,
    title_accent: str | None,
    subtitles: list,
    duration: float,
    highlight_at: float | None = None,
    style: str = "highlight",
    width: int = WIDTH,
    height: int = HEIGHT,
    fps: int = FPS,
) -> str:
    """生成 HyperFrames composition（index.html 内容）。纯函数，可单测。

    规则来源：hyperframes_refs/references/{captions,overlays,motion}.md 与
    types/vertical.md——首帧即钩子不黑场、标题/字幕无颜色背景（透明叠字+描边投影，2026-12-22 用户硬规矩）、
    竖屏安全区（标题 top 150px、字幕 bottom 300px）、中文大字号。
    """
    if style not in STYLES:
        raise ValueError(f"style 必须是 {STYLES} 之一，收到 {style!r}")
    if duration <= 0:
        raise ValueError("duration 必须 > 0")
    subs = [Subtitle.coerce(s) for s in subtitles]
    for s in subs:
        if s.end <= s.start:
            raise ValueError(f"字幕 end<=start: {s!r}")
        if s.start < 0 or s.end > duration + 0.001:
            raise ValueError(f"字幕时间超出片长 {duration}: {s!r}")

    sub_divs = []
    tweens = []
    for i, s in enumerate(subs):
        sid = f"s{i + 1}"
        sub_divs.append(
            f'<div class="sub clip" id="{sid}" data-start="{s.start:.3f}" '
            f'data-duration="{s.end - s.start:.3f}" data-track-index="2">'
            f"{_subtitle_html(s)}</div>"
        )
        ease = "back.out(2)" if style != "kinetic" else "power4.out"
        y = 36 if style != "kinetic" else 90
        if s.start < 0.05:  # 首帧即封面：首句字幕第一帧可见，不淡入
            tweens.append(
                f'tl.fromTo("#{sid}",{{opacity:1,y:0,scale:1}},'
                f'{{opacity:1,y:0,scale:1,duration:.01}},{s.start:.3f});'
            )
        else:
            tweens.append(
                f'tl.fromTo("#{sid}",{{opacity:0,y:{y},scale:.96}},'
                f'{{opacity:1,y:0,scale:1,duration:.22,ease:"{ease}"}},{s.start:.3f});'
            )
    highlight_tween = ""
    if highlight_at is not None and 0 <= highlight_at < duration:
        highlight_tween = (
            f'tl.to("#title",{{scale:1.04,duration:.18,ease:"power2.out",'
            f"yoyo:true,repeat:1}},{highlight_at:.3f});"
        )
    title_html = _accent_html(title, title_accent, "accent")
    # 长标题均衡断行（无底版样图口径）：优先在强调词前断，其次中点断，避免孤字行
    if len(title) > 9 and title_accent and title_accent in title:
        cut = title.index(title_accent)
        if 3 <= cut <= len(title) - 3:
            title_html = (_accent_html(title[:cut], None, "accent") + "<br/>"
                          + _accent_html(title[cut:], title_accent, "accent"))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"/>
<meta name="viewport" content="width={width}, height={height}"/>
<script src="gsap.min.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{width:{width}px;height:{height}px;overflow:hidden;background:#101418}}
#root{{position:relative;width:100%;height:100%;font-family:"Noto Sans CJK SC",sans-serif}}
#bg{{position:absolute;inset:0;width:{width}px;height:{height}px;object-fit:cover}}
#title{{position:absolute;top:120px;left:0;width:{width}px;text-align:center;color:#fff;font-size:96px;font-weight:700;line-height:1.15;padding:0 48px;-webkit-text-stroke:2px #000;paint-order:stroke fill;text-shadow:0 3px 0 #000,0 8px 24px rgba(0,0,0,.55)}}
#title .accent{{color:#ffd23f}}
.sub{{position:absolute;bottom:300px;left:60px;width:{width - 120}px;text-align:center;color:#fff;font-size:76px;font-weight:700;line-height:1.25;-webkit-text-stroke:1.5px #000;paint-order:stroke fill;text-shadow:0 3px 0 #000,0 8px 22px rgba(0,0,0,.6)}}
.sub .kw{{color:#ffd23f}}
</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{duration:.3f}" data-width="{width}" data-height="{height}" data-fps="{fps}">
<video id="bg" class="clip" src="bg.mp4" data-start="0" data-duration="{duration:.3f}" data-track-index="0" muted playsinline></video>
<h1 id="title" class="clip" data-start="0" data-duration="{duration:.3f}" data-track-index="1">{title_html}</h1>
{chr(10).join(sub_divs)}
</div>
<script>
const tl=gsap.timeline({{paused:true}});
tl.fromTo("#title",{{opacity:1,y:0,scale:1}},{{opacity:1,y:0,scale:1,duration:.01}},0);
{highlight_tween}
{chr(10).join(tweens)}
window.__timelines["main"]=tl; tl.seek(0);
</script></body></html>
"""


def build_env(runtime_dir: Path = RUNTIME_DIR) -> dict:
    """渲染环境：遥测/更新写死禁用、剔除 HEYGEN_*、临时与缓存指工作区磁盘。"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HEYGEN_")}
    tmp = runtime_dir / "tmp"
    cache = runtime_dir / "frames-cache"
    tmp.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "HYPERFRAMES_NO_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "HYPERFRAMES_NO_UPDATE_CHECK": "1",
            "HYPERFRAMES_BROWSER_PATH": str(BROWSER_BIN),
            "TMPDIR": str(tmp),
            "HYPERFRAMES_EXTRACT_CACHE_DIR": str(cache),
        }
    )
    for name, var in (("ffmpeg", "HYPERFRAMES_FFMPEG_PATH"), ("ffprobe", "HYPERFRAMES_FFPROBE_PATH")):
        path = shutil.which(name)
        if path:
            env[var] = path
    return env


def check_install() -> dict:
    """核查装入状态：CLI 版本必须等于锁版本，浏览器/GSAP 必须在工作区内。"""
    result = {
        "cli_bin": str(CLI_BIN),
        "cli_exists": CLI_BIN.exists(),
        "browser_bin": str(BROWSER_BIN),
        "browser_exists": BROWSER_BIN.exists(),
        "gsap": str(GSAP_JS),
        "gsap_exists": GSAP_JS.exists(),
        "pinned_version": PINNED_VERSION,
        "cli_version": None,
    }
    if result["cli_exists"]:
        proc = subprocess.run(
            [str(CLI_BIN), "--version"],
            capture_output=True, text=True, env=build_env(), timeout=60,
        )
        result["cli_version"] = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else None
    result["ok"] = bool(
        result["cli_exists"] and result["browser_exists"] and result["gsap_exists"]
        and result["cli_version"] == PINNED_VERSION
    )
    return result


def _probe(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_type,width,height,r_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 失败 {path}: {proc.stderr[-500:]}")
    return json.loads(proc.stdout)


def wrap_video(
    base_video: str | Path,
    output: str | Path,
    *,
    title: str,
    subtitles: list,
    title_accent: str | None = None,
    highlight_at: float | None = None,
    style: str = "highlight",
    duration: float | None = None,
    workers: int = 1,
    keep_workdir: bool = False,
) -> dict:
    """底片（ffmpeg 链已出：真 9:16/调色/BGM）+ 标题字幕包装 → 成片。

    底片音轨（原声+BGM 混音）在 composition 中静音，渲染后用 ffmpeg 回 mux，
    不经 Chromium 音频链。返回渲染证据 dict（规格/耗时/命令），供质检与报告引用。
    """
    import time

    base = Path(base_video).resolve()
    out = Path(output).resolve()
    if not base.exists():
        raise FileNotFoundError(f"底片不存在: {base}")
    install = check_install()
    if not install["ok"]:
        raise RuntimeError(f"HyperFrames 装入不完整: {install}")
    probe = _probe(base)
    vstreams = [s for s in probe["streams"] if s["codec_type"] == "video"]
    if not vstreams:
        raise ValueError(f"底片无视频流: {base}")
    w, h = int(vstreams[0]["width"]), int(vstreams[0]["height"])
    if (w, h) != (WIDTH, HEIGHT):
        raise ValueError(
            f"底片必须是真 9:16 {WIDTH}x{HEIGHT}（ffmpeg 链负责裁切），收到 {w}x{h}"
        )
    base_duration = float(probe["format"]["duration"])
    dur = float(duration) if duration is not None else base_duration
    if dur > base_duration + 0.05:
        raise ValueError(f"包装时长 {dur} 超过底片 {base_duration}")
    has_audio = any(s["codec_type"] == "audio" for s in probe["streams"])

    work = RUNTIME_DIR / f"job-{os.getpid()}-{int(time.time() * 1000)}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        # 底片进 composition 目录（硬链接优先，避免大文件复制）
        bg = work / "bg.mp4"
        try:
            os.link(base, bg)
        except OSError:
            shutil.copy2(base, bg)
        shutil.copy2(GSAP_JS, work / "gsap.min.js")
        (work / "index.html").write_text(
            build_composition_html(
                title=title, title_accent=title_accent, subtitles=subtitles,
                duration=dur, highlight_at=highlight_at, style=style,
            ),
            encoding="utf-8",
        )
        wrapped = work / "wrapped.mp4"
        cmd = [
            str(CLI_BIN), "render", str(work),
            "-o", str(wrapped),
            "-w", str(workers), "--low-memory-mode",
            "--frames-cache-dir", str(RUNTIME_DIR / "frames-cache"),
            "--strict",
        ]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=build_env(), timeout=3600)
        render_s = time.time() - t0
        if proc.returncode != 0 or not wrapped.exists():
            raise RuntimeError(
                f"HyperFrames 本地渲染失败 rc={proc.returncode}\n"
                f"stdout尾: {proc.stdout[-1500:]}\nstderr尾: {proc.stderr[-1500:]}"
            )
        out.parent.mkdir(parents=True, exist_ok=True)

        def finalize(capped: bool) -> None:
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(wrapped)]
            if has_audio:
                cmd += ["-i", str(base), "-map", "0:v:0", "-map", "1:a:0"]
            cmd += encode_video_args(capped=capped)
            if has_audio:
                # 立体声 48kHz 硬口径（v3 单声道 96kHz 教训）
                cmd += ["-c:a", "aac", "-b:a", "160k",
                        "-ac", "2", "-ar", "48000"]
            cmd += ["-t", f"{dur:.3f}", "-movflags", "+faststart", str(out)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if proc.returncode != 0:
                raise RuntimeError(f"成片压制/mux 失败: {proc.stderr[-500:]}")

        predicted_capped = predict_capped(base.stat().st_size, dur)
        finalize(capped=predicted_capped)
        size_capped = predicted_capped
        if not predicted_capped and out.stat().st_size > size_budget_bytes(dur):
            finalize(capped=True)
            size_capped = True
        out_probe = _probe(out)
        ov = [s for s in out_probe["streams"] if s["codec_type"] == "video"][0]
        return {
            "output": str(out),
            "width": int(ov["width"]), "height": int(ov["height"]),
            "duration_s": float(out_probe["format"]["duration"]),
            "size_bytes": out.stat().st_size,
            "has_audio": has_audio,
            "render_s": round(render_s, 1),
            "cli_version": install["cli_version"],
            "style": style,
            "encode": {"preset": ENCODE_PRESET, "crf": ENCODE_CRF,
                       "size_budget_bytes": size_budget_bytes(dur),
                       "size_capped_fallback": size_capped,
                       "predicted_capped": predicted_capped},
            "workdir": str(work) if keep_workdir else None,
        }
    finally:
        if not keep_workdir:
            shutil.rmtree(work, ignore_errors=True)
