"""Sourcing adapter interface + structured result (GOAL.md decisions 27-28)."""
import json
import re
import subprocess
import time
from dataclasses import dataclass, field, asdict
from urllib.parse import urlparse


@dataclass
class FetchResult:
    success: bool
    path_used: str
    source_url: str
    file_path: str = None
    resolution: str = None
    duration_s: float = None
    watermark: str = "unknown"  # none | present | unknown
    latency_s: float = None
    error: str = None
    attempts: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def canonical_id(url):
    """Stable dedup key for a source URL."""
    m = re.search(r"(BV[0-9A-Za-z]{10})", url)
    if m:
        return f"bilibili:{m.group(1)}"
    m = re.search(r"douyin\.com/video/(\d+)", url)
    if m:
        return f"douyin:{m.group(1)}"
    m = re.search(r"huya\.com/(?:video|material)/play/(\d+)", url)
    if m:
        return f"huya:{m.group(1)}"
    p = urlparse(url)
    return f"{p.netloc}{p.path}".rstrip("/")


def probe(path):
    """ffprobe -> (resolution 'WxH', duration_s) or (None, None)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-show_entries",
             "format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30)
        data = json.loads(out.stdout)
        stream = (data.get("streams") or [{}])[0]
        res = None
        if stream.get("width") and stream.get("height"):
            res = f"{stream['width']}x{stream['height']}"
        dur = data.get("format", {}).get("duration")
        return res, float(dur) if dur else None
    except Exception:
        return None, None


class Adapter:
    name = "base"

    def fetch(self, url, dest_dir, timeout_s=240):
        raise NotImplementedError

    def _timed(self, fn):
        start = time.time()
        result = fn()
        result.latency_s = round(time.time() - start, 2)
        return result
