import json
import re
from pathlib import Path

_LEX = json.loads((Path(__file__).parent / "compliance_lexicon.json").read_text(encoding="utf-8"))

def _normalize(text):
    t = str(text or "").lower()
    return re.sub(r"[\s\-_#@*]+", "", t)

def check_text(text, field="text"):
    raw = str(text or "")
    norm = _normalize(raw)
    for phrase in _LEX["whitelist"]:
        norm = norm.replace(_normalize(phrase), "")
    hits = []
    for e in _LEX["entries"]:
        w = _normalize(e["word"])
        if w and w in norm:
            hits.append({"field": field, "word": e["word"], "level": e["level"], "replacements": e.get("replacements", []), "text": raw})
    return hits

def check_package_texts(title=None, caption=None, tags=None, subtitles=None, pinned=None, subtitle_text=None):
    fields = {"title": title, "caption": caption, "pinned": pinned, "subtitles": subtitles if subtitles is not None else subtitle_text}
    hits, present = [], False
    for field, value in fields.items():
        if value:
            present = True
            hits += check_text(value, field)
    if tags:
        present = True
        for tag in tags:
            hits += check_text(tag, "tags")
    blocking = [h for h in hits if h["level"] in ("fail", "replace")]
    warnings = [h for h in hits if h["level"] == "warn"]
    return {"pass": present and not blocking, "present": present, "hits": hits, "blocking": blocking, "warnings": warnings}

def compliance_detail(result):
    if not result["present"]:
        return "无标题/文案/标签文本证据，合规未查"
    if result["blocking"]:
        return "拦截：" + "；".join(f"{h['field']}「{h['word']}」{h['level']}" + (f"→{'/'.join(h['replacements'])}" if h["replacements"] else "") for h in result["blocking"])
    if result["warnings"]:
        return "警告：" + "；".join(f"{h['field']}「{h['word']}」→{'/'.join(h['replacements'])}" for h in result["warnings"])
    return "标题/文案/标签/字幕合规通过（经验词表）"
