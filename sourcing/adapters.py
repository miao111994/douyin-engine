"""Multi-path sourcing adapters, priority order per decision 28:
DTK -> yt-dlp (GitHub public project) -> headless browser -> manual link.
"""
import json
import math
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from .base import Adapter, FetchResult, canonical_id, probe
from . import fwd_proxy

ENGINE_DIR = Path(__file__).resolve().parent.parent


def _part_path(path):
    """正式路径同目录暂存文件：<stem>.part.mp4（保留 .mp4 供 probe）。"""
    return path.with_name(path.stem + ".part.mp4")


def _download_http(url, part, headers, timeout_s):
    """流式下载到暂存文件，返回 Content-Length（响应未给则 None）。

    实际字节数与 Content-Length 不符抛 RuntimeError；调用方负责
    清理暂存文件。无 Content-Length 时完整性靠发布前完整解码校验。
    """
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as r, \
            part.open("wb") as fh:
        clen = r.headers.get("Content-Length") if r.headers else None
        try:
            expected = int(clen) if clen else None
        except ValueError:
            expected = None
        written = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            written += len(chunk)
    if expected is not None and written != expected:
        raise RuntimeError(
            f"truncated download: got {written} of "
            f"Content-Length {expected}")
    return expected


def _verify_staged(part, expected_size=None):
    """暂存文件完整性校验，返回 (resolution, duration_s, error)。

    非空、与 Content-Length 等长（有则核）、可 probe、时长为正有限、
    完整解码通过，缺一不可：faststart 截断文件可 probe 且时长报满，
    只有长度/解码能拦。ffmpeg 缺失无法解码校验时 fail-closed，
    不冒充通过。
    """
    if not part.exists() or part.stat().st_size == 0:
        return None, None, "downloaded file empty"
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        return None, None, (f"truncated download: got {size} of "
                            f"Content-Length {expected_size}")
    res, dur = probe(part)
    if res is None:
        return None, None, "downloaded file not probeable as video"
    if dur is None or not math.isfinite(dur) or dur <= 0:
        return None, None, f"downloaded file has unreasonable duration: {dur}"
    from .douyin_standalone import verify_decode
    decoded = verify_decode(part)
    if decoded is not True:
        return None, None, ("downloaded file fails full decode"
                            if decoded is False else
                            "full decode check unavailable (ffmpeg missing)")
    return res, dur, None


def _publish_staged(part, path, expected_size=None):
    """校验全部通过才 os.replace 到正式路径；失败清理暂存、
    保留已有正式文件不覆盖。返回 (resolution, duration_s, error)。"""
    try:
        res, dur, error = _verify_staged(part, expected_size)
        if error:
            return None, None, error
        os.replace(part, path)
        return res, dur, None
    finally:
        part.unlink(missing_ok=True)


def _guard_from_cfg(cfg):
    from .guard import DouyinGuard
    cfg = cfg or {}
    state = Path(cfg.get("state", "data/douyin_guard.json"))
    if not state.is_absolute():
        state = ENGINE_DIR / state
    return DouyinGuard(
        state, daily_budget=cfg.get("daily_budget", 150),
        min_interval_s=cfg.get("min_interval_s", 3),
        max_interval_s=cfg.get("max_interval_s", 8),
        snapshot_interval_s=cfg.get("snapshot_interval_min", 15) * 60,
        backoff_s=cfg.get("backoff_hours", 4) * 3600)


class DTKAdapter(Adapter):
    """Douyin_TikTok_Download_API via its local service/MCP.

    Phase 1: health-check only. The DTK stack (PostgreSQL/Redis) is down
    after VM replacement; report that cleanly instead of crashing.
    """
    name = "dtk"

    def __init__(self, base_url="http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    def health(self, timeout_s=2):
        try:
            with urllib.request.urlopen(self.base_url + "/", timeout=timeout_s) as r:
                return True, f"HTTP {r.status}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"[:200]

    def fetch(self, url, dest_dir, timeout_s=240):
        def go():
            up, detail = self.health()
            if not up:
                return FetchResult(False, self.name, url,
                                   error=f"DTK service down ({detail}); "
                                         "stack not rebuilt in phase 1")
            return FetchResult(False, self.name, url,
                               error="DTK service up but MCP fetch not wired in phase 1")
        return self._timed(go)


class YtDlpAdapter(Adapter):
    name = "yt_dlp"

    def __init__(self, bin_path=None):
        self.bin = str(bin_path or (ENGINE_DIR / ".venv/bin/yt-dlp"))

    def fetch(self, url, dest_dir, timeout_s=240):
        def go():
            if not Path(self.bin).exists() and not shutil.which(self.bin):
                return FetchResult(False, self.name, url,
                                   error=f"yt-dlp not found at {self.bin}")
            dest = Path(dest_dir)
            dest.mkdir(parents=True, exist_ok=True)
            template = str(dest / f"{canonical_id(url).replace(':', '_')}.%(ext)s")
            cmd = [self.bin, "--no-playlist", "--no-warnings",
                   "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                   "--merge-output-format", "mp4", "-o", template, url]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return FetchResult(False, self.name, url,
                                   error=f"yt-dlp timed out after {timeout_s}s")
            files = sorted(dest.glob(canonical_id(url).replace(":", "_") + ".*"))
            files = [f for f in files if f.suffix in (".mp4", ".mkv", ".webm")]
            if proc.returncode != 0 or not files:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()
                return FetchResult(False, self.name, url,
                                   error="yt-dlp failed: " + (tail[-1][:300] if tail else "no file"))
            path = files[0]
            res, dur = probe(path)
            return FetchResult(True, self.name, url, file_path=str(path),
                               resolution=res, duration_s=dur)
        return self._timed(go)


class HeadlessAdapter(Adapter):
    name = "headless"

    def __init__(self, playwright_python="~/workspace/video-edit/pw-venv/bin/python"):
        self.python = str(Path(playwright_python).expanduser())
        self.script = str(Path(__file__).parent / "headless_extract.py")

    def fetch(self, url, dest_dir, timeout_s=240):
        def go():
            if not Path(self.python).exists():
                return FetchResult(False, self.name, url,
                                   error=f"playwright python not found: {self.python}")
            fwd_proxy.ensure_running(ENGINE_DIR)
            try:
                proc = subprocess.run([self.python, self.script, url],
                                      capture_output=True, text=True,
                                      timeout=min(timeout_s, 120))
                data = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception as exc:
                return FetchResult(False, self.name, url,
                                   error=f"headless extract failed: {exc}"[:300])
            if data.get("error"):
                return FetchResult(False, self.name, url, error=data["error"])
            media = [u for u in data.get("media_urls", [])
                     if u.split("?")[0].endswith(".mp4")]
            if not media:
                return FetchResult(False, self.name, url,
                                   error="no direct .mp4 media URL found on page "
                                         f"({len(data.get('media_urls', []))} media urls seen)")
            dest = Path(dest_dir)
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / (canonical_id(url).replace(":", "_") + ".mp4")
            part = _part_path(path)
            try:
                expected = _download_http(
                    media[0], part,
                    {"User-Agent": "Mozilla/5.0", "Referer": url},
                    timeout_s=120)
            except Exception as exc:
                part.unlink(missing_ok=True)
                return FetchResult(False, self.name, url,
                                   error=f"media download failed: {exc}"[:300])
            res, dur, error = _publish_staged(part, path, expected)
            if error:
                return FetchResult(False, self.name, url, error=error)
            return FetchResult(True, self.name, url, file_path=str(path),
                               resolution=res, duration_s=dur)
        return self._timed(go)


class ManualAdapter(Adapter):
    """Last resort: user supplies a link or local file. Never logs in."""
    name = "manual"

    def fetch(self, url, dest_dir, timeout_s=240):
        def go():
            p = Path(url).expanduser()
            if p.exists() and p.is_file():
                dest = Path(dest_dir)
                dest.mkdir(parents=True, exist_ok=True)
                target = dest / p.name
                if p.resolve() != target.resolve():
                    shutil.copyfile(p, target)
                res, dur = probe(target)
                return FetchResult(True, self.name, url, file_path=str(target),
                                   resolution=res, duration_s=dur)
            return FetchResult(False, self.name, url,
                               error="manual fallback: awaiting user-supplied "
                                     "link or local file")
        return self._timed(go)


import gzip
import re

_HUYA_MATERIAL_RE = re.compile(r"huya\.com/material/play/(\d+)")
_MEDIA_URL_RE = re.compile(r"https?://[^\s\"'\\<>]+\.(?:mp4|m3u8)(?:\?[^\s\"'\\<>]*)?")
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


def extract_huya_material_media(html):
    """虎牙素材页 HTML 里直接嵌媒体直链（2026-12-21 实测）：
    mp4 形如 .../source.mp4，录播形如 .../*.m3u8。
    返回去重后的直链列表，mp4（原文件）优先于 m3u8。纯函数，可测。"""
    urls = list(dict.fromkeys(_MEDIA_URL_RE.findall(html or "")))
    return sorted(urls, key=lambda u: (".m3u8" in u.split("?")[0], u))


def extract_related_material_ids(html, exclude=None):
    """素材页带相关素材链接，可作 798 素材发现的图扩展入口。"""
    ids = list(dict.fromkeys(_HUYA_MATERIAL_RE.findall(html or "")))
    return [i for i in ids if i != exclude]


def huya_material_search_url(keyword):
    """虎牙素材库搜索（2026-12-21 实测：/material/search?w=关键词，
    结果页服务端渲染、含 material/play id；搜索较模糊，798 会混入
    台球等无关时场，须按标题再过滤「名场面/主播名」）。"""
    import urllib.parse
    return ("https://www.huya.com/material/search?w="
            + urllib.parse.quote(keyword))


def extract_material_title(html):
    m = re.search(r"<title>(.*?)</title>", html or "", re.S)
    if not m:
        return ""
    return m.group(1).strip().split("_")[0].strip()


class HuyaMaterialAdapter(Adapter):
    """虎牙素材库直链取源：抓素材页 HTML → 提取嵌的 mp4/m3u8 直链 → 落盘。

    此前 yt-dlp 对素材页报 can not extract room info、无头浏览器空响应；
    页面本身是服务端渲染且嵌直链，普通 HTTP 抓取即可（2026-12-21 实测）。
    非素材页 URL 直接干净报错，不拖慢其他路径。无登录、无账号凭据。
    """
    name = "huya_material"

    def _get_html(self, url, timeout_s=30):
        req = urllib.request.Request(url, headers={
            "User-Agent": _UA, "Accept-Encoding": "gzip",
            "Referer": "https://www.huya.com/material/"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            raw = r.read()
            if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
        return raw.decode("utf-8", errors="ignore")

    def fetch(self, url, dest_dir, timeout_s=240):
        def go():
            m = _HUYA_MATERIAL_RE.search(url or "")
            if not m:
                return FetchResult(False, self.name, url,
                                   error="not a huya material page; skipped")
            try:
                html = self._get_html(url)
            except Exception as exc:
                return FetchResult(False, self.name, url,
                                   error=f"material page fetch failed: {exc}"[:300])
            media = extract_huya_material_media(html)
            if not media:
                return FetchResult(False, self.name, url,
                                   error="no embedded mp4/m3u8 direct link on material page")
            dest = Path(dest_dir)
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / (canonical_id(url).replace(":", "_") + ".mp4")
            part = _part_path(path)
            direct = media[0]
            expected = None
            try:
                if ".m3u8" in direct.split("?")[0]:
                    proc = subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-headers",
                         f"User-Agent: {_UA}\r\nReferer: {url}\r\n",
                         "-i", direct, "-c", "copy",
                         "-movflags", "+faststart", str(part)],
                        capture_output=True, text=True, timeout=timeout_s)
                    if proc.returncode != 0:
                        part.unlink(missing_ok=True)
                        return FetchResult(False, self.name, url,
                                           error=f"ffmpeg m3u8 copy failed: {proc.stderr[-300:]}")
                else:
                    expected = _download_http(
                        direct, part,
                        {"User-Agent": _UA, "Referer": url},
                        timeout_s=timeout_s)
            except Exception as exc:
                part.unlink(missing_ok=True)
                return FetchResult(False, self.name, url,
                                   error=f"direct media download failed: {exc}"[:300])
            res, dur, error = _publish_staged(part, path, expected)
            if error:
                return FetchResult(False, self.name, url, error=error)
            return FetchResult(True, self.name, url, file_path=str(path),
                               resolution=res, duration_s=dur)
        return self._timed(go)


class DouyinStandaloneAdapter(Adapter):
    """抖音独立取源（路线A，2026-12-21实测打通）：DTK原生签名模块独立运行，
    绕开Postgres/Redis完整栈。访客cookie失效时无头浏览器重铸（路线B身份层）
    后重试一次。不登录用户账号；非抖音URL秒退。"""
    name = "douyin_standalone"
    DTK_PYTHON = "~/workspace/video-edit/douyin-api/.venv/bin/python"
    PW_PYTHON = "~/workspace/video-edit/pw-venv/bin/python"
    LEGACY_GUEST = "~/workspace/video-edit/dtk-run/guest.json"

    def __init__(self, guard=None, guard_cfg=None):
        self._guard = guard
        self._guard_cfg = guard_cfg or {}

    def _get_guard(self):
        if self._guard is None:
            self._guard = _guard_from_cfg(self._guard_cfg)
        return self._guard

    def _guest_path(self):
        own = ENGINE_DIR / "data/guest.json"
        if own.exists():
            return own
        legacy = Path(self.LEGACY_GUEST).expanduser()
        return legacy if legacy.exists() else own

    def _run_once(self, aweme_id, dest, guest, detail_out, timeout_s):
        script = Path(__file__).parent / "douyin_standalone.py"
        proc = subprocess.run(
            [str(Path(self.DTK_PYTHON).expanduser()), str(script),
             aweme_id, str(dest), str(guest), str(detail_out)],
            capture_output=True, text=True, timeout=timeout_s)
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        data = json.loads(lines[-1]) if lines else {}
        return proc.returncode, data, (proc.stderr or "")[-300:]

    def _remint(self, timeout_s=120):
        fwd_proxy.ensure_running(ENGINE_DIR)
        own = ENGINE_DIR / "data/guest.json"
        own.parent.mkdir(parents=True, exist_ok=True)
        script = Path(__file__).parent / "mint_guest.py"
        proc = subprocess.run(
            [str(Path(self.PW_PYTHON).expanduser()), str(script), str(own)],
            capture_output=True, text=True, timeout=timeout_s)
        return own if proc.returncode == 0 and own.exists() else None

    def fetch(self, url, dest_dir, timeout_s=240):
        def go():
            from .douyin_standalone import parse_aweme_id
            aweme_id = parse_aweme_id(url)
            if not aweme_id:
                return FetchResult(False, self.name, url,
                                   error="not a douyin video url; skipped")
            if not Path(self.DTK_PYTHON).expanduser().exists():
                return FetchResult(False, self.name, url,
                                   error="DTK venv python missing")
            dest_dir_p = Path(dest_dir)
            dest_dir_p.mkdir(parents=True, exist_ok=True)
            dest = dest_dir_p / f"douyin_{aweme_id}.mp4"
            detail_out = dest_dir_p / f"douyin_{aweme_id}.detail.json"
            if dest.exists() and dest.stat().st_size > 0:
                res, dur = probe(dest)
                # 缓存完整性：与已落盘 detail 时长比对，截断文件不算命中
                # （旧逻辑只看可 probe，截断残片污染缓存，2026-12-21 实测）
                expected_ms, tier_sizes = None, set()
                if detail_out.exists():
                    try:
                        detail_c = (json.loads(detail_out.read_text(
                            encoding="utf-8")).get("aweme_detail") or {})
                        expected_ms = detail_c.get("duration")
                        from .douyin_standalone import tier_data_sizes
                        tier_sizes = tier_data_sizes(
                            detail_c.get("video") or {})
                    except Exception:
                        expected_ms, tier_sizes = None, set()
                from .source_gate import duration_matches
                # 缓存命中须时长确证 + 体积精确命中某档位 data_size；
                # 无法判定（detail 缺失/无 data_size）不冒充命中，
                # 截断残片（约60%体积）由此被挡（2026-12-22 实测）
                size_ok = dest.stat().st_size in tier_sizes
                if not size_ok and tier_sizes:
                    # 非档位体积（手动/其他路线落盘）：全片解码通过才算完整
                    from .douyin_standalone import verify_decode
                    size_ok = verify_decode(dest) is True
                if res is not None \
                        and duration_matches(dur, expected_ms) is True \
                        and size_ok:
                    return FetchResult(True, self.name, url,
                                       file_path=str(dest), resolution=res,
                                       duration_s=dur,
                                       watermark="none_play_addr_cached")
            guest = self._guest_path()
            from .guard import GuardDenied
            guard = self._get_guard()
            try:
                # 请求作用域包住子进程完整生命周期（跨进程串行）。
                # 记账单位（见 guard 模块 docstring）：fetch_detail =
                # 1 次子进程取源操作 +1，子进程内详情 API GET + 媒体
                # 下载（多直链/Range 续传子 HTTP）不逐个计数；
                # fetch_detail_retry = 重铸 + 第二次子进程另 +1，
                # 作用域准入后即使重铸失败也已计数。
                with guard.request_scope(self.name, "fetch_detail",
                                         aweme_id=aweme_id):
                    code, data, err = self._run_once(
                        aweme_id, dest, guest, detail_out, timeout_s)
                if code == 3:  # 访客失效:重铸再试一次（重试操作同样记账）
                    with guard.request_scope(self.name, "fetch_detail_retry",
                                             aweme_id=aweme_id):
                        fresh = self._remint()
                        if fresh:
                            code, data, err = self._run_once(
                                aweme_id, dest, fresh, detail_out, timeout_s)
            except GuardDenied as denied:
                return FetchResult(False, self.name, url,
                                   error=f"guard: {denied.reason}"[:300])
            except Exception as exc:
                return FetchResult(False, self.name, url,
                                   error=f"standalone failed: {exc}"[:300])
            if code != 0 or not data.get("ok"):
                err_text = str(data.get("error") or err)
                if code == 3 or "403" in err_text or "429" in err_text:
                    # 重铸后仍失效/被限流：停该路径退避，不轰炸不换马甲
                    guard.report_anomaly(self.name, err_text[:80])
                return FetchResult(False, self.name, url,
                                   error=f"standalone: {data.get('error') or err}"[:300])
            res, dur = probe(dest)
            if res is None:
                return FetchResult(False, self.name, url,
                                   error="downloaded file not probeable")
            from .source_gate import duration_matches, size_matches
            if duration_matches(dur, data.get("duration_ms")) is False:
                # 截断下载：不报成功、不进缓存命中；残片留盘待下轮覆盖重取
                return FetchResult(
                    False, self.name, url,
                    error=f"truncated download: probe {dur:.1f}s vs "
                          f"detail {data.get('duration_ms')}ms")
            # 体积完整性：与所选档位码率*时长比对（时长对但体积残缺）
            tier_bps = None
            try:
                detail = (json.loads(detail_out.read_text(
                    encoding="utf-8")).get("aweme_detail") or {})
                tiers = [b.get("bit_rate") or 0 for b in
                         (detail.get("video") or {}).get("bit_rate") or []
                         if b.get("gear_name") == data.get("gear")]
                tier_bps = max(tiers) if tiers else None
            except Exception:
                tier_bps = None
            from .douyin_standalone import selected_tier_size, verify_decode
            exact_size = None
            try:
                exact_size = selected_tier_size(
                    detail.get("video") or {}, data.get("gear"))
            except Exception:
                exact_size = None
            if exact_size and dest.stat().st_size != exact_size:
                return FetchResult(
                    False, self.name, url,
                    error=f"truncated download: size "
                          f"{dest.stat().st_size} != data_size {exact_size}")
            if verify_decode(dest) is False:
                return FetchResult(
                    False, self.name, url,
                    error="downloaded file fails full decode")
            if size_matches(dest.stat().st_size, tier_bps, dur) is False:
                return FetchResult(
                    False, self.name, url,
                    error=f"truncated download: size "
                          f"{dest.stat().st_size} vs tier "
                          f"{data.get('gear')} {tier_bps}bps x {dur:.1f}s")
            return FetchResult(True, self.name, url, file_path=str(dest),
                               resolution=res, duration_s=dur,
                               watermark="none_play_addr")
        return self._timed(go)


class DouyinShareAdapter(Adapter):
    """抖音分享页取源（备份路径，用户定版能不用尽量不用）：iesdouyin 分享页无签名
    无 cookie 解析 play_addr.uri + 计数，aweme play 接口 ratio=1080p 取
    无水印原片。全部请求过 IP 护栏（日预算/串行随机间隔/异常退避）；
    已下载原片本地缓存命中不发请求；detail 摘要同目录落盘供对标拆解。
    局限：需已知 aweme_id、播放量拿不到、画质上限为源原生。"""
    name = "douyin_share"

    def __init__(self, guard=None, guard_cfg=None):
        self._guard = guard
        self._guard_cfg = guard_cfg or {}

    def _client(self):
        from .douyin_guest import DouyinGuestClient
        if self._guard is None:
            self._guard = _guard_from_cfg(self._guard_cfg)
        return DouyinGuestClient(self._guard)

    def fetch(self, url, dest_dir, timeout_s=240):
        def go():
            from .douyin_standalone import parse_aweme_id
            from .guard import GuardDenied
            aweme_id = parse_aweme_id(url)
            if not aweme_id:
                return FetchResult(False, self.name, url,
                                   error="not a douyin video url; skipped")
            dest_dir_p = Path(dest_dir)
            dest_dir_p.mkdir(parents=True, exist_ok=True)
            dest = dest_dir_p / f"douyin_{aweme_id}.mp4"
            share_out = dest_dir_p / f"douyin_{aweme_id}.share.json"
            if dest.exists() and dest.stat().st_size > 0:
                res, dur = probe(dest)
                expected_ms = None
                if share_out.exists():
                    try:
                        expected_ms = json.loads(share_out.read_text(
                            encoding="utf-8")).get("duration_ms")
                    except Exception:
                        expected_ms = None
                from .source_gate import duration_matches
                if res is not None and duration_matches(
                        dur, expected_ms) is True:
                    return FetchResult(True, self.name, url,
                                       file_path=str(dest), resolution=res,
                                       duration_s=dur,
                                       watermark="none_play_cached")
            try:
                client = self._client()
                detail = client.share_detail(aweme_id)
                (dest_dir_p / f"douyin_{aweme_id}.share.json").write_text(
                    json.dumps(detail, ensure_ascii=False, indent=1),
                    encoding="utf-8")
                client.download_original(detail, dest, timeout_s=timeout_s,
                                         force=True)
            except GuardDenied as denied:
                return FetchResult(False, self.name, url,
                                   error=f"guard: {denied.reason}"[:300])
            except Exception as exc:
                return FetchResult(False, self.name, url,
                                   error=f"share fetch failed: {exc}"[:300])
            res, dur = probe(dest)
            if res is None:
                return FetchResult(False, self.name, url,
                                   error="downloaded file not probeable")
            from .source_gate import duration_matches
            if duration_matches(dur, detail.get("duration_ms")) is False:
                return FetchResult(
                    False, self.name, url,
                    error=f"truncated download: probe {dur:.1f}s vs "
                          f"detail {detail.get('duration_ms')}ms")
            from .douyin_standalone import verify_decode
            if verify_decode(dest) is False:
                return FetchResult(False, self.name, url,
                                   error="downloaded file fails full decode")
            return FetchResult(True, self.name, url, file_path=str(dest),
                               resolution=res, duration_s=dur,
                               watermark="none_play")
        return self._timed(go)
