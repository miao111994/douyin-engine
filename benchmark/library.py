"""Benchmark teardown library: schema validation + JSONL store.

One entry = one benchmark work by one benchmark creator. Unknown facts are
stored as null / "unknown", never invented. See GOAL.md decisions 25-29.
"""
import json
from pathlib import Path

ROUTE_TAGS = {"娱乐", "浪漫", "幽默", "反差"}
TIERS = {"head", "waist", "unknown"}
REQUIRED = ["creator", "tier", "route_tags", "work_title", "source_url"]
OPTIONAL = [
    "followers", "followers_source", "followers_as_of", "recent_growth",
    "hook_type", "duration_s", "duration_structure", "title_formula",
    "cover_layout", "music_beat_points", "comment_triggers",
    "teardown_notes", "researched_at", "unknown_fields",
    # 2026-12-21 用户驳回反馈扩字段：爆火切片拆解须覆盖配乐/标题设计/
    # 字幕样式/高光特效/前3秒钩子，拆完直接变成模板参数与质检项。
    "aweme_id", "aspect_ratio", "stats_snapshot",
    "bgm_title", "bgm_artist", "bgm_mood_curve", "bgm_beat_s",
    "title_design", "subtitle_style", "highlight_effect",
    "hook_first3s", "template_params",
    # 2026-12-21 选材重建：拆解须能直接驱动选材与复刻，补高光定位/
    # BGM 语义/节奏结构/可复刻性/源质证据字段（selection_v2 消费）。
    "highlight_at_s", "highlight_ratio", "highlight_signals",
    "bgm_semantic", "shot_structure", "pacing_cuts", "emotion_arc",
    "first_frame", "title_variants", "replicability",
    "source_quality", "selection_evidence", "velocity_per_hour",
    "latest_stats",
    # 2026-12-22 rea 深拆接对标学习环：确定性三模块参数（切镜/OCR字幕/
    # 分离BGM）供模板/参数学习读取；判定层待确认只进证据文件，不进此字段。
    "rea_deep",
]
ALL_FIELDS = REQUIRED + OPTIONAL


def validate_entry(entry):
    """Return list of error strings; empty means valid."""
    errors = []
    if not isinstance(entry, dict):
        return ["entry is not an object"]
    for field in REQUIRED:
        if not entry.get(field):
            errors.append(f"missing required field: {field}")
    extra = set(entry) - set(ALL_FIELDS)
    if extra:
        errors.append(f"unknown fields: {sorted(extra)}")
    if entry.get("tier") not in TIERS:
        errors.append(f"tier must be one of {sorted(TIERS)}")
    tags = entry.get("route_tags") or []
    if not isinstance(tags, list) or not tags or not set(tags) <= ROUTE_TAGS:
        errors.append(f"route_tags must be a non-empty subset of {sorted(ROUTE_TAGS)}")
    followers = entry.get("followers")
    if followers is not None and (not isinstance(followers, int) or followers <= 0):
        errors.append("followers must be a positive int or null (unknown)")
    if followers is not None and not entry.get("followers_source"):
        errors.append("followers given without followers_source")
    url = entry.get("source_url") or ""
    if url and not url.startswith(("http://", "https://")):
        errors.append("source_url must be http(s)")
    dur = entry.get("duration_s")
    if dur is not None and (not isinstance(dur, (int, float)) or dur <= 0):
        errors.append("duration_s must be positive or null (unknown)")
    return errors


def normalize(entry):
    out = {f: entry.get(f) for f in ALL_FIELDS}
    out["unknown_fields"] = entry.get("unknown_fields") or [
        f for f in OPTIONAL if out.get(f) is None and f != "unknown_fields"
    ]
    return out


class TeardownLibrary:
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        if not self.path.exists():
            return []
        entries = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def add(self, entry):
        entry = normalize(entry)
        errors = validate_entry(entry)
        if errors:
            raise ValueError("; ".join(errors))
        existing = {(e["creator"], e["source_url"]) for e in self.load()}
        if (entry["creator"], entry["source_url"]) in existing:
            raise ValueError(f"duplicate entry: {entry['creator']} {entry['source_url']}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def upsert(self, entry):
        """Insert or merge into existing entry (same aweme_id, else
        creator+source_url). Non-null fields overwrite; nulls never erase
        known facts. Returns (entry, created_bool)."""
        entry = normalize(entry)
        errors = validate_entry(entry)
        if errors:
            raise ValueError("; ".join(errors))
        entries = self.load()
        for i, old in enumerate(entries):
            same = (entry.get("aweme_id") and
                    old.get("aweme_id") == entry["aweme_id"]) or (
                    old["creator"] == entry["creator"] and
                    old["source_url"] == entry["source_url"])
            if same:
                merged = dict(old)
                for k, v in entry.items():
                    if v is not None and k != "unknown_fields":
                        if k == "template_params" and isinstance(
                                merged.get(k), dict) and isinstance(v, dict):
                            merged[k] = {**merged[k], **v}
                        else:
                            merged[k] = v
                merged = normalize(merged)
                errors = validate_entry(merged)
                if errors:
                    raise ValueError("; ".join(errors))
                entries[i] = merged
                self._rewrite(entries)
                return merged, False
        self.add(entry)
        return entry, True

    def _rewrite(self, entries):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text("".join(
            json.dumps(e, ensure_ascii=False) + "\n" for e in entries),
            encoding="utf-8")
        tmp.replace(self.path)

    def query(self, tier=None, route_tag=None, creator=None):
        out = self.load()
        if tier:
            out = [e for e in out if e["tier"] == tier]
        if route_tag:
            out = [e for e in out if route_tag in e["route_tags"]]
        if creator:
            out = [e for e in out if creator in e["creator"]]
        return out

    def creators(self):
        seen = {}
        for e in self.load():
            seen.setdefault(e["creator"], {
                "creator": e["creator"], "tier": e["tier"],
                "followers": e.get("followers"), "works": 0,
            })["works"] += 1
        return sorted(seen.values(), key=lambda c: (c["tier"], c["creator"]))
