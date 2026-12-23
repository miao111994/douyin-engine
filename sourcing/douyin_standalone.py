"""抖音独立取源（路线A，2026-12-21实测打通）：抽取DTK原生签名+抖音适配器
独立运行，绕开PostgreSQL/Redis/Docker完整栈。DTK的.venv与src仍在
~/workspace/video-edit/douyin-api，访客cookie由无头浏览器铸（mint_guest.py），
不登录用户账号。用法（DTK venv的python）:
  douyin_standalone.py <aweme_id> <dest.mp4> <guest.json> [detail_out.json]
stdout只打一行JSON摘要（不含cookie值、不含带签名直链）。
exit 3 = 访客身份失效，需重铸；exit 1 = 其他失败。
"""
import asyncio
import json
import os
import ssl
import sys
from pathlib import Path
from urllib.parse import urlparse

DTK_SRC = Path.home() / "workspace/video-edit/douyin-api/src"


def parse_aweme_id(url):
    import re
    m = re.search(r"(?:video/|modal_id=|aweme_id=)(\d{10,})", url or "")
    return m.group(1) if m else None


def _tier_bucket(short_side):
    """短边分桶优先级：1080 档最优（码率/像素比最高），720 次之，
    >1080 的 adapt 档（1440/4K 低码率拉伸）再次，<720 最后。
    2026-12-21 缓存实测：旧逻辑按短边最大选档，1440x2560 adapt 档
    仅 0.78-1.28Mbps，反而比 1080x1920 normal_1080 档更糊。"""
    if 1000 <= short_side <= 1200:
        return 3
    if 700 <= short_side < 1000:
        return 2
    if short_side > 1200:
        return 1
    return 0


def select_best_tier(video):
    """选最高画质档：先比短边分桶（1080>720>>1080adapt><720），
    桶内比码率。返回(url_list, gear, w, h)。"""
    cands = []
    for b in video.get("bit_rate") or []:
        pa = b.get("play_addr") or {}
        urls = pa.get("url_list") or []
        if urls:
            short = min(pa.get("width") or 0, pa.get("height") or 0)
            cands.append((_tier_bucket(short), b.get("bit_rate") or 0,
                          urls, b.get("gear_name"),
                          pa.get("width"), pa.get("height")))
    if cands:
        cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
        _, _, urls, gear, w, h = cands[0]
        return urls, gear, w, h
    pa = video.get("play_addr") or {}
    return pa.get("url_list") or [], "play_addr", video.get("width"), video.get("height")


def tier_data_sizes(video):
    """全部档位 data_size 集合（缓存完整性比对用）。"""
    sizes = set()
    for b in video.get("bit_rate") or []:
        ds = (b.get("play_addr") or {}).get("data_size")
        if ds:
            sizes.add(int(ds))
    ds = (video.get("play_addr") or {}).get("data_size")
    if ds:
        sizes.add(int(ds))
    return sizes


def selected_tier_size(video, gear):
    for b in video.get("bit_rate") or []:
        if b.get("gear_name") == gear:
            ds = (b.get("play_addr") or {}).get("data_size")
            return int(ds) if ds else None
    ds = (video.get("play_addr") or {}).get("data_size")
    return int(ds) if ds else None


async def _fetch_detail(aweme_id, cookies, ua):
    sys.path.insert(0, str(DTK_SRC))
    import httpx
    from dtk.core.types import Platform
    from dtk.platforms.douyin.adapter import ADAPTER
    from dtk.signing.base import RequestSpec as SignSpec
    from dtk.signing.base import SigningSession, StaticFingerprint
    from dtk.signing.native.signer import NativeSigner
    raw = ADAPTER.build_request("douyin.content_detail", aweme_id=aweme_id)
    spec = SignSpec.of(raw) if isinstance(raw, dict) else raw
    signed = await NativeSigner(Platform.DOUYIN).sign(
        spec,
        StaticFingerprint(user_agent=ua, browser_platform="Win32",
                          screen_width=1920, screen_height=1080),
        SigningSession(cookies=cookies))
    headers = {"User-Agent": ua, "Referer": "https://www.douyin.com/",
               "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=30, follow_redirects=True,
                                 trust_env=False, verify=False,
                                 proxy=os.environ.get("https_proxy")) as c:
        r = await c.get(signed.signed_url(spec.url), headers=headers,
                        cookies=cookies)
    return r


def _download(urls, dest, ua, expected_size=None, opener=None,
              max_resume=3):
    """完整下载：.part 落盘，逐段核 Content-Length 与档位 data_size，
    截断时 Range 续传，全部核对通过才原子改名。任一不完整明确抛错，
    绝不把残片当成功（2026-12-22 实测 urllib 系统性截断约60%）。"""
    import urllib.request
    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    open_url = opener or (lambda req: urllib.request.urlopen(
        req, timeout=180, context=ctx))
    last = None
    for u in urls:
        try:
            part.unlink(missing_ok=True)
            got = 0
            for _attempt in range(max_resume + 1):
                headers = {"User-Agent": ua,
                           "Referer": "https://www.douyin.com/"}
                if got:
                    headers["Range"] = f"bytes={got}-"
                req = urllib.request.Request(u, headers=headers)
                with open_url(req) as r:
                    status = getattr(r, "status", 200)
                    clen = r.headers.get("Content-Length")
                    clen = int(clen) if clen else None
                    if got and status == 200:
                        got = 0  # 服务器忽略 Range，从头来
                    mode = "ab" if got else "wb"
                    written = 0
                    with open(part, mode) as fh:
                        while True:
                            chunk = r.read(1 << 20)
                            if not chunk:
                                break
                            fh.write(chunk)
                            written += len(chunk)
                    if clen is not None and written != clen:
                        got += written
                        last = (f"truncated: got {written} of "
                                f"Content-Length {clen}")
                        continue
                    got += written
                if expected_size and got < expected_size:
                    last = f"truncated: {got} of data_size {expected_size}"
                    continue
                break
            if expected_size and got != expected_size:
                raise RuntimeError(
                    f"size mismatch: {got} != data_size {expected_size}")
            if got == 0:
                raise RuntimeError("empty download")
            os.replace(part, dest)
            return urlparse(u).hostname
        except Exception as exc:  # 换下一条直链
            last = f"{type(exc).__name__}: {exc}"[:200]
            part.unlink(missing_ok=True)
    raise RuntimeError(f"all media urls failed: {last}")


def verify_decode(path):
    """全片解码校验：ffmpeg 解到 null，任一错误即 False。
    ffmpeg 缺失返回 None（无法判定，不冒充通过）。"""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        return None
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True, timeout=600)
    return proc.returncode == 0 and not proc.stderr.strip()

def main():
    aweme_id, dest, guest_path = sys.argv[1], sys.argv[2], sys.argv[3]
    detail_out = sys.argv[4] if len(sys.argv) > 4 else ""
    guest = json.loads(Path(guest_path).read_text(encoding="utf-8"))
    cookies, ua = guest["cookies"], guest["ua"]
    r = asyncio.run(_fetch_detail(aweme_id, cookies, ua))
    if r.status_code in (401, 403):
        print(json.dumps({"ok": False, "need_remint": True,
                          "error": f"detail HTTP {r.status_code}"}))
        return 3
    try:
        d = r.json()
    except Exception:
        print(json.dumps({"ok": False, "error": f"non-json HTTP {r.status_code}"}))
        return 1
    detail = d.get("aweme_detail") or {}
    if d.get("status_code") != 0 or not detail:
        print(json.dumps({"ok": False, "need_remint": True,
                          "error": f"status_code={d.get('status_code')} "
                                   f"{str(d.get('status_msg'))[:80]}"}))
        return 3
    if detail_out:
        Path(detail_out).write_text(json.dumps(d, ensure_ascii=False),
                                     encoding="utf-8")
    video = detail.get("video") or {}
    urls, gear, w, h = select_best_tier(video)
    if not urls:
        print(json.dumps({"ok": False, "error": "no play urls in detail"}))
        return 1
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    try:
        host = _download(urls, dest, ua,
                         expected_size=selected_tier_size(video, gear))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"download: {exc}"[:300]}))
        return 1
    if verify_decode(dest) is False:
        print(json.dumps({"ok": False,
                          "error": "downloaded file fails full decode"}))
        return 1
    stats = detail.get("statistics") or {}
    music = detail.get("music") or {}
    print(json.dumps({
        "ok": True, "aweme_id": aweme_id, "gear": gear, "width": w,
        "height": h, "media_host": host,
        "size": Path(dest).stat().st_size,
        "desc": str(detail.get("desc"))[:120],
        "author": (detail.get("author") or {}).get("nickname"),
        "duration_ms": detail.get("duration"),
        "digg": stats.get("digg_count"), "comment": stats.get("comment_count"),
        "share": stats.get("share_count"), "collect": stats.get("collect_count"),
        "music_title": music.get("title"), "music_author": music.get("author"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
