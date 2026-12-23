"""Sourcing router: priority-order fallback + dedup registry."""
import json
from pathlib import Path

from .adapters import (DTKAdapter, DouyinShareAdapter, DouyinStandaloneAdapter,
                       HeadlessAdapter, HuyaMaterialAdapter,
                       ManualAdapter, YtDlpAdapter)
from .base import FetchResult, canonical_id


def default_adapters(config=None, allow_share_emergency=False):
    cfg = (config or {}).get("sourcing", {})
    # 优先级（用户2026-12-21定版，覆盖13:25轮的分享页为主）：
    # DTK原生签名模块独立运行为主路径（访客身份、cookie自动重铸）；
    # iesdouyin分享页无签名为备份，能不用尽量不用、保证安全——
    # 仅主路径失效且确有必要时紧急兜底，须显式 allow_share_emergency，
    # 用前评估、用后记录，绝不自动回退到分享页。
    adapters = [DouyinStandaloneAdapter(guard_cfg=cfg.get("douyin_guard", {}))]
    if allow_share_emergency:
        adapters.append(DouyinShareAdapter(guard_cfg=cfg.get("douyin_guard", {})))
    return adapters + [
        HuyaMaterialAdapter(),  # 虎牙素材页直链，非素材页秒退
        YtDlpAdapter(),
        HeadlessAdapter(cfg.get("playwright_python",
                                "~/workspace/video-edit/pw-venv/bin/python")),
        DTKAdapter(cfg.get("dtk_base_url", "http://127.0.0.1:8000")),
        ManualAdapter(),
    ]


class SourcingRouter:
    def __init__(self, adapters, dest_dir, registry_path):
        self.adapters = adapters
        self.dest_dir = Path(dest_dir)
        self.registry_path = Path(registry_path)

    def _registry(self):
        if not self.registry_path.exists():
            return {}
        out = {}
        for line in self.registry_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["canonical_id"]] = rec
        return out

    def _record(self, result):
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"canonical_id": canonical_id(result.source_url),
               **result.to_dict()}
        rec.pop("attempts", None)
        with self.registry_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def fetch(self, url, timeout_s=240, force=False):
        cid = canonical_id(url)
        if not force:
            prior = self._registry().get(cid)
            if prior and prior.get("success") and prior.get("file_path") \
                    and Path(prior["file_path"]).exists():
                return FetchResult(
                    True, prior["path_used"], url,
                    file_path=prior["file_path"],
                    resolution=prior.get("resolution"),
                    duration_s=prior.get("duration_s"),
                    watermark=prior.get("watermark", "unknown"),
                    latency_s=0.0,
                    attempts=[{"path": "dedup", "result": f"already fetched: {cid}"}])
        attempts = []
        last = None
        for adapter in self.adapters:
            result = adapter.fetch(url, self.dest_dir, timeout_s=timeout_s)
            attempts.append({"path": adapter.name,
                             "success": result.success,
                             "latency_s": result.latency_s,
                             "error": result.error})
            last = result
            if not result.success and (result.error or "").startswith("guard:"):
                # 护栏拒绝/退避：不许绕道 yt-dlp/无头继续打抖音，保护出口 IP
                break
            if result.success:
                result.attempts = attempts
                self._record(result)
                return result
        last.attempts = attempts
        return last
