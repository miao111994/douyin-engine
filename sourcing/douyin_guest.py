"""抖音访客取源与发现层（2026-12-21 实测打通，无签名、无登录）。

取源：iesdouyin 分享页内嵌 JSON（window._ROUTER_DATA）解析出
play_addr.uri，再经 aweme play 接口（非 playwm）取无水印原片（应急备份）。
计数快照走 api.amemv.com 详情接口 aid=392139（精选 aid，2026-12-21
GitHub jiuhunwl/short_videos 经验实测）：游客免登录/免 Cookie/免签名
一次拿全播放+赞/评/转/藏五计数；原 aid=6383/分享页 play_count 恒 0。
发现：话题作品列表（种子 hashtag_id 从分享页 text_extra 提取）+
推荐流扩池 + 热榜词信号。搜索/作者主页列表/音乐列表访客不通，
不再重复试（见 hidden_files/discovery-research.md 失败表）。

所有请求过 guard.DouyinGuard 护栏并在跨进程请求作用域内完成完整
生命周期：日预算、串行随机间隔、快照 15 分钟下限、异常退避；
记账单位口径见 guard 模块 docstring。已下载原片本地缓存不重复取。
"""
import json
import os
import re
import shutil
import ssl
import urllib.error
import urllib.request
from pathlib import Path

from .guard import GuardDenied, classify_anomaly

# 播放量路径（非官方接口，可能改版失效；异常即退避该路径，不自动
# 回退分享页——分享页按用户定版仅紧急兜底）
AMEMV_DETAIL_URL = ("https://api.amemv.com/aweme/v1/aweme/detail/"
                    "?aweme_id={aweme_id}&aid=392139&device_platform=web"
                    "&version_code=190500&version_name=19.5.0")

MOBILE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
             "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
             "Mobile/15E148 Safari/604.1")

# 路线关键词（发现层本地过滤/标注用；与 heat_engine 口径一致并略扩）
ROUTE_KEYWORDS = {
    "娱乐": ["搞笑", "整活", "名场面", "直播", "连麦", "798", "童锦程", "志龙"],
    "浪漫": ["相爱", "告白", "遗憾", "错过", "心动", "恋人", "故事", "爱情",
             "浪漫", "雪景", "安全感"],
    "幽默": ["笑死", "段子", "梗", "吃辣", "嘴硬", "反转笑"],
    "反差": ["没想到", "居然", "反转", "打脸", "前后", "对比"],
}


def route_tags_for(desc):
    return [r for r, kws in ROUTE_KEYWORDS.items()
            if any(k in (desc or "") for k in kws)]


def summarize_aweme(item, via):
    """把分享页/话题列表/推荐流的 aweme 结构统一成引擎摘要。纯函数。"""
    if not isinstance(item, dict) or not item.get("aweme_id"):
        return None
    author = item.get("author") or {}
    music = item.get("music") or {}
    stats = item.get("statistics") or {}
    video = item.get("video") or {}
    play_addr = video.get("play_addr") or {}
    hashtags, mentions = [], []
    for extra in item.get("text_extra") or []:
        if extra.get("type") == 1 and extra.get("hashtag_id"):
            hashtags.append({"hashtag_id": str(extra["hashtag_id"]),
                             "name": extra.get("hashtag_name") or ""})
        elif extra.get("type") == 0 and extra.get("user_id"):
            mentions.append(extra["user_id"])
    for cha in item.get("cha_list") or []:
        if cha.get("cid"):
            hashtags.append({"hashtag_id": str(cha["cid"]),
                             "name": cha.get("cha_name") or ""})
    seen, uniq_tags = set(), []
    for t in hashtags:
        if t["hashtag_id"] not in seen:
            seen.add(t["hashtag_id"])
            uniq_tags.append(t)
    desc = item.get("desc") or ""
    return {
        "aweme_id": str(item["aweme_id"]),
        "desc": desc,
        "create_time": item.get("create_time"),
        "source_url": f"https://www.douyin.com/video/{item['aweme_id']}",
        "author": {
            "nickname": author.get("nickname"),
            "unique_id": author.get("unique_id"),
            "sec_uid": author.get("sec_uid"),
            "aweme_count": author.get("aweme_count"),
        },
        "music": {"mid": str(music["mid"]) if music.get("mid") else None,
                  "title": music.get("title"),
                  "author": music.get("author"),
                  "duration_s": music.get("duration")},
        "statistics": {
            "digg_count": stats.get("digg_count"),
            "comment_count": stats.get("comment_count"),
            "share_count": stats.get("share_count"),
            "collect_count": stats.get("collect_count"),
            # play_count 仅 aid=392139 路径为真实值；0/缺失（分享页、
            # aid=6383、图集）记 None 不当真实播放量，绝不静默当 0 排名
            "play_count": (stats.get("play_count")
                           if isinstance(stats.get("play_count"), (int, float))
                           and stats["play_count"] > 0 else None),
        },
        "hashtags": uniq_tags,
        "mentions_sec_uid": mentions,
        "video": {"uri": play_addr.get("uri"),
                  "width": video.get("width"),
                  "height": video.get("height"),
                  "duration_ms": video.get("duration")},
        "route_tags": route_tags_for(desc),
        "via": via,
    }


def parse_share_html(html):
    """分享页 HTML → aweme 摘要；解析不出返回 None。纯函数，可离线测。"""
    marker = "window._ROUTER_DATA = "
    i = (html or "").find(marker)
    if i >= 0:
        start = i + len(marker)
        end = html.find("</script>", start)
        try:
            data = json.loads(html[start:end].rstrip().rstrip(";"))
            page = data["loaderData"]["video_(id)/page"]
            items = page["videoInfoRes"].get("item_list") or []
            if items:
                return summarize_aweme(items[0], via="share")
        except Exception:
            pass
    # 结构变更时的兜底：至少抠出 uri 与计数（仍算解析成功但字段缺）
    m = re.search(r'"play_addr"\s*:\s*\{[^}]*?"uri"\s*:\s*"([^"]+)"', html or "")
    if not m:
        return None
    stats = {}
    for key in ("digg_count", "comment_count", "share_count", "collect_count"):
        sm = re.search(rf'"{key}"\s*:\s*(\d+)', html)
        stats[key] = int(sm.group(1)) if sm else None
    stats["play_count"] = None
    return {"aweme_id": None, "desc": "", "create_time": None,
            "source_url": None, "author": {}, "music": {},
            "statistics": stats, "hashtags": [], "mentions_sec_uid": [],
            "video": {"uri": m.group(1), "width": None, "height": None,
                      "duration_ms": None},
            "route_tags": [], "via": "share_regex_fallback"}


def parse_challenge_payload(data):
    items = (data or {}).get("aweme_list") or []
    return [s for s in (summarize_aweme(it, via="challenge") for it in items)
            if s]


def parse_feed_payload(data):
    items = (data or {}).get("aweme_list") or []
    return [s for s in (summarize_aweme(it, via="feed") for it in items) if s]


def parse_hot_payload(data):
    words = (data or {}).get("word_list") or []
    out = []
    for w in words:
        word = w.get("word") or ""
        out.append({"word": word, "hot_value": w.get("hot_value"),
                    "label": w.get("label"),
                    "route_tags": route_tags_for(word)})
    return out


def parse_amemv_detail_payload(data):
    """amemv 详情（aid=392139）→ 摘要；结构不符返回 None。纯函数。"""
    if not isinstance(data, dict):
        return None
    item = data.get("aweme_detail") or data.get("aweme")
    if not item:
        items = data.get("item_list") or data.get("aweme_list") or []
        item = items[0] if items else None
    return summarize_aweme(item, via="amemv_detail") if item else None


class DouyinGuestClient:
    """访客客户端：每个对外请求先过护栏，异常即退避该路径。"""

    def __init__(self, guard, opener=None):
        self.guard = guard
        self._opener = opener  # 测试注入；None 用 urllib

    def _get(self, path, kind, url, aweme_id=None, snapshot=False,
             timeout_s=60, extra_headers=None):
        # 请求作用域包住完整 HTTP 生命周期（跨进程串行）；记账单位：
        # 1 次详情/快照/发现 HTTP GET = +1（见 guard 模块 docstring）
        with self.guard.request_scope(path, kind, aweme_id=aweme_id,
                                      snapshot=snapshot):
            return self._get_in_scope(path, url, timeout_s=timeout_s,
                                      extra_headers=extra_headers)

    def _get_in_scope(self, path, url, timeout_s=60, extra_headers=None):
        headers = {"User-Agent": MOBILE_UA}
        headers.update(extra_headers or {})
        req = urllib.request.Request(url, headers=headers)
        try:
            if self._opener is not None:
                status, body = self._opener(url)
            else:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                # 出口须走环境代理（直连握手超时，2026-12-21 实测）；
                # 代理凭据只从环境读，不落盘不打印
                proxies = {k: os.environ[k] for k in
                           ("https_proxy", "http_proxy")
                           if os.environ.get(k)}
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler(proxies),
                    urllib.request.HTTPSHandler(context=ctx))
                with opener.open(req, timeout=timeout_s) as r:
                    status, body = r.status, r.read()
        except urllib.error.HTTPError as exc:
            reason = classify_anomaly(exc.code, 0, False) or f"http_{exc.code}"
            self.guard.report_anomaly(path, reason)
            raise GuardDenied(
                f"抖音路径 {path} 返回 {reason}，已退避数小时保护出口 IP；"
                "改走虎牙/手动回退") from exc
        except (urllib.error.URLError, OSError) as exc:
            # 网络层失败（超时/握手）同样退避该路径，不裸抛 traceback、
            # 不重试轰炸
            self.guard.report_anomaly(path, "network_error")
            raise GuardDenied(
                f"抖音路径 {path} 网络失败（{type(exc).__name__}），"
                "已退避数小时保护出口 IP；改走虎牙/手动回退") from exc
        if isinstance(body, str):
            body = body.encode("utf-8", errors="ignore")
        return status, body

    def _get_json(self, path, kind, url, **kw):
        status, body = self._get(path, kind, url, **kw)
        try:
            data = json.loads(body.decode("utf-8", errors="ignore"))
            parsed_ok = isinstance(data, dict) and \
                data.get("status_code") in (0, None)
        except Exception:
            data, parsed_ok = None, False
        reason = classify_anomaly(status, len(body), parsed_ok)
        if reason or data is None:
            self.guard.report_anomaly(path, reason or "unparseable")
            raise GuardDenied(
                f"抖音路径 {path} 返回异常（{reason or 'unparseable'}），"
                "已退避数小时保护出口 IP；改走虎牙/手动回退")
        return data

    # ---------- 取源 / 快照 ----------
    def share_detail(self, aweme_id, snapshot=False):
        status, body = self._get(
            "share", "snapshot" if snapshot else "detail",
            f"https://www.iesdouyin.com/share/video/{aweme_id}/",
            aweme_id=aweme_id, snapshot=snapshot)
        detail = parse_share_html(body.decode("utf-8", errors="ignore"))
        reason = classify_anomaly(status, len(body), detail is not None)
        if detail is None or reason:
            self.guard.report_anomaly("share", reason or "unparseable")
            raise GuardDenied(
                f"分享页解析异常（{reason or 'unparseable'}），"
                "已退避数小时保护出口 IP；改走虎牙/手动回退")
        if not detail.get("aweme_id"):
            detail["aweme_id"] = str(aweme_id)
            detail["source_url"] = f"https://www.douyin.com/video/{aweme_id}"
        return detail

    def amemv_detail(self, aweme_id, snapshot=False):
        """播放量详情：aid=392139 一次拿全五计数。过护栏（路径名
        amemv_detail 单独退避、共享日预算/串行间隔/快照 15 分钟缓存）。"""
        data = self._get_json(
            "amemv_detail", "snapshot" if snapshot else "detail",
            AMEMV_DETAIL_URL.format(aweme_id=aweme_id),
            aweme_id=aweme_id, snapshot=snapshot,
            extra_headers={"Accept": "application/json"})
        detail = parse_amemv_detail_payload(data)
        if detail is None:
            self.guard.report_anomaly("amemv_detail", "unparseable")
            raise GuardDenied(
                "amemv 详情解析异常，已退避数小时保护出口 IP；"
                "不自动回退分享页，改走虎牙/手动并报告")
        if not detail.get("aweme_id"):
            detail["aweme_id"] = str(aweme_id)
            detail["source_url"] = f"https://www.douyin.com/video/{aweme_id}"
        return detail

    def snapshot(self, aweme_id):
        """计数快照（播放+赞/评/转/藏，amemv aid=392139）；
        15 分钟内重复调用返回缓存不发请求。play_count 为 0/缺失
        （图集等）时 views=None，缺失不当 0。"""
        try:
            detail = self.amemv_detail(aweme_id, snapshot=True)
        except GuardDenied as denied:
            if denied.cached is not None:
                return {**denied.cached, "cached": True}
            raise
        import time
        stats = detail["statistics"]
        snap = {
            "work_id": str(aweme_id),
            "canonical_id": f"douyin:{aweme_id}",
            "topic": " ".join("#" + t["name"] for t in detail["hashtags"]),
            "title": detail["desc"],
            "author": (detail["author"] or {}).get("nickname") or "",
            "ts": time.time(),
            "views": stats.get("play_count"),
            "likes": stats.get("digg_count"),
            "comments": stats.get("comment_count"),
            "shares": stats.get("share_count"),
            "saves": stats.get("collect_count"),
            "via": "amemv_detail",
            "cached": False,
        }
        self.guard.record_snapshot(aweme_id, snap)
        return snap

    def download_original(self, detail, dest_path, timeout_s=240, force=False):
        """play 接口（非 playwm）取无水印原片；本地已有缓存不重复取。"""
        dest = Path(dest_path)
        if not force and dest.exists() and dest.stat().st_size > 0:
            return dest, True
        uri = (detail.get("video") or {}).get("uri")
        if not uri:
            raise GuardDenied("分享页未给出 play_addr.uri，无法取原片")
        url = ("https://aweme.snssdk.com/aweme/v1/play/"
               f"?video_id={uri}&ratio=1080p&line=0")
        # 请求作用域包住完整下载生命周期；记账单位：1 次 play 下载
        # HTTP = +1，与此前详情分开计（见 guard 模块 docstring）
        with self.guard.request_scope("play", "download",
                                      aweme_id=detail.get("aweme_id")):
            return self._download_in_scope(url, dest, timeout_s)

    def _download_in_scope(self, url, dest, timeout_s):
        req = urllib.request.Request(url, headers={"User-Agent": MOBILE_UA})
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if self._opener is not None:
                _, body = self._opener(url)
                dest.write_bytes(body if isinstance(body, bytes)
                                 else body.encode())
            else:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                part = dest.with_suffix(dest.suffix + ".part")
                with urllib.request.urlopen(req, timeout=timeout_s,
                                            context=ctx) as r:
                    clen = r.headers.get("Content-Length")
                    written = 0
                    with part.open("wb") as fh:
                        while True:
                            chunk = r.read(1 << 20)
                            if not chunk:
                                break
                            fh.write(chunk)
                            written += len(chunk)
                if clen and written != int(clen):
                    part.unlink(missing_ok=True)
                    raise GuardDenied(
                        f"play 接口截断下载 {written}/{clen} 字节，已拒绝")
                part.replace(dest)
        except urllib.error.HTTPError as exc:
            self.guard.report_anomaly("play", f"http_{exc.code}")
            raise GuardDenied(
                f"play 接口返回 http_{exc.code}，已退避；改走虎牙/手动") from exc
        if not dest.exists() or dest.stat().st_size == 0:
            self.guard.report_anomaly("play", "empty_body")
            raise GuardDenied("play 接口空返回，已退避；改走虎牙/手动")
        return dest, False

    # ---------- 发现层 ----------
    def discover_challenge(self, hashtag_id):
        """话题作品列表：固定约 15 条不可翻页，列表无计数需逐条补快照。"""
        data = self._get_json(
            "challenge", "discover",
            "https://www.iesdouyin.com/web/api/v2/challenge/aweme/"
            f"?ch_id={hashtag_id}&count=21&cursor=0&aid=1128")
        return parse_challenge_payload(data)

    def discover_feed(self):
        """推荐流扩池：单次约 6 条全站混排，本地按路线标注/过滤。"""
        data = self._get_json(
            "feed", "discover",
            "https://aweme.snssdk.com/aweme/v1/feed/"
            "?aid=1128&type=0&count=6&max_cursor=0")
        return parse_feed_payload(data)

    def hot_words(self):
        """热榜词信号：只有词无作品 ID，与种子话题匹配加权，不单独产候选。"""
        data = self._get_json(
            "hot", "discover",
            "https://www.iesdouyin.com/web/api/v2/hotsearch/billboard/word/")
        return parse_hot_payload(data)
