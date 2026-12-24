"""Approval package (decisions 14/19/21): clip + title + caption + tags +
music choice + suggested time, one-tap approve whole package.
The user publishes manually in the Douyin app; this module never logs
in and never publishes. A clip that failed the quality gate cannot be
packaged (decision 13: no degraded cuts).

QC P0（2026-12-22）：观感项 pending、warnings 未处置一律拦截打包；
前置门 verdict、标题多版本、warnings 及处置必须进确认包自证。"""
import json
from datetime import datetime
from pathlib import Path

from quality.compliance import check_package_texts, compliance_detail


def _shadow_line(clip_result):
    from editing.highlight_shadow import format_shadow_line
    return format_shadow_line(clip_result.get("highlight_shadow"),
                              clip_result.get("highlight_decision"))


def _preflight_line(clip_result):
    pf = clip_result.get("preflight")
    if not pf:
        return "前置门：未记录（无preflight结果）"
    try:
        from quality.preflight import format_preflight_line
        line = format_preflight_line(pf)
        return line if "前置门" in line else f"前置门：{line}"
    except Exception:
        return "前置门：未记录（preflight格式化不可用）"


def _effective_disposition(param, quality, clip_result):
    """处置来源优先级：参数 > quality.warnings_disposition >
    clip_result.warnings_disposition。只认非空文本。"""
    for src in (param, quality.get("warnings_disposition"),
                clip_result.get("warnings_disposition")):
        if isinstance(src, dict):
            return {str(k): str(v).strip() for k, v in src.items()
                    if str(v or "").strip()}
    return {}


def build_package(clip_result, quality, title, caption, tags,
                  music="", suggested_time="", role="primary",
                  out_dir="data/packages", date=None,
                  warnings_disposition=None):
    if not quality.get("pass"):
        raise ValueError("quality gate failed; refusing to package degraded cut")
    look = str(quality.get("look_check") or "").strip()
    if not look or look.startswith("pending"):
        raise ValueError(
            "观感项未完成（look_check pending/缺失），拒绝打包："
            "须抽帧目检清晰细腻/MV质感并记录look_checked+detail后重跑质检")
    warnings = list(quality.get("warnings") or [])
    disposition = _effective_disposition(
        warnings_disposition, quality, clip_result)
    undisposed = [w for w in warnings if w not in disposition]
    if undisposed:
        raise ValueError(
            f"质检warnings未处置，拒绝打包：{undisposed}；"
            "须逐条给出warnings_disposition处置文本（为何可接受/如何已处理）")
    comp = check_package_texts(
        title=title, caption=caption, tags=tags,
        subtitle_text=clip_result.get("subtitle_text"),
        pinned=clip_result.get("pinned_comment"))
    if not comp["pass"]:
        raise ValueError(f"合规审查拦截：{compliance_detail(comp)}")
    if role not in ("primary", "backup"):
        raise ValueError(f"role must be primary|backup, got {role!r}")
    date = date or datetime.now().strftime("%Y-%m-%d")
    title_variants = list(clip_result.get("title_variants") or [])
    title_variant_styles = list(
        clip_result.get("title_variant_styles") or [])
    pkg = {
        "date": date, "role": role, "status": "awaiting_user_approval",
        "clip": clip_result["clip"], "template": clip_result.get("template"),
        "reframe": clip_result.get("reframe"),
        "title": title, "caption": caption, "tags": tags,
        "title_variants": title_variants,
        "title_variant_styles": title_variant_styles,
        "preflight": clip_result.get("preflight"),
        "warnings": warnings,
        "warnings_disposition": disposition,
        "music": music or "发布时在抖音曲库选原声/热门BGM（决策19）",
        "suggested_time": suggested_time or "19:30",
        "quality": quality,
        # 高光 v4 生产定秒决策（method/reason 如实展示，回退不夸大）
        "highlight_shadow": clip_result.get("highlight_shadow"),
        "highlight_decision": clip_result.get("highlight_decision"),
        "publish": "用户一键确认后在抖音 App 内手动发布；引擎不登录、不自动发布",
    }
    dest = Path(out_dir) / date
    dest.mkdir(parents=True, exist_ok=True)
    stem = f"{role}-{Path(clip_result['clip']).stem}"
    (dest / f"{stem}.json").write_text(
        json.dumps(pkg, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [f"# 确认包（{role}）{date}", "",
          f"- 成片：`{pkg['clip']}`（{quality.get('resolution')}, "
          f"{quality.get('duration_s')}s, {quality.get('size_mb')} MB）",
          f"- 标题：{title}"]
    if title_variants:
        md.append("- 标题多版本（任选其一）：")
        for i, variant in enumerate(title_variants, 1):
            style = (title_variant_styles[i - 1]
                     if i - 1 < len(title_variant_styles) else "")
            md.append(f"  {i}. {variant}"
                      + (f"（风格：{style}）" if style else ""))
    md += [f"- 文案：{caption}",
           f"- 标签：{' '.join('#' + t for t in tags)}",
           f"- 音乐：{pkg['music']}（卡点 {clip_result.get('bgm_beat_s')}s）",
           f"- 钩子：{clip_result.get('hook_type') or '未标'}；"
           f"高光：{clip_result.get('highlight_at_s')}s "
           f"「{clip_result.get('highlight_text') or ''}」"
           f"（定秒方法 {(clip_result.get('highlight_decision') or {}).get('method') or '未记录'}）",
           f"- {_preflight_line(clip_result)}",
           f"- {_shadow_line(clip_result)}",
           f"- 建议发布时间：{pkg['suggested_time']}",
           f"- 质检机器项：{'全过' if quality['pass'] else '未过'}；"
           f"观感项：{quality.get('look_check')}"]
    if warnings:
        md.append("- 质检warnings及处置：")
        for w in warnings:
            md.append(f"  - {w}：{disposition.get(w, '未处置')}")
    else:
        md.append("- 质检warnings：无")
    md += ["", "确认整包 = 确认发布；由你在抖音 App 内手动发布。"]
    (dest / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pkg["package_json"] = str(dest / f"{stem}.json")
    pkg["package_md"] = str(dest / f"{stem}.md")
    return pkg
