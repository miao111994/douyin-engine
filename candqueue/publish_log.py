#!/usr/bin/env python3
"""发布登记与学习环接线（2026-12-21 19:05 轮）。

补 learning-loop-readiness.md 的三块缺口中可离线完成的部分：
1. 发布登记：用户手动发布后登记 work_id/发布时间/发布前粉丝，
   score_parts 抄候选入选时数据（防事后诸葛），重复 work_id 拒绝；
2. 1/3/6/24 小时快照排期与到期清单（实际抓取仍走护栏内的
   snapshot 主路径，本模块不发任何请求）；
3. 24 小时快照汇总成 feedback.py 校准输入：views 或
   followers_gained 缺失（null）绝不填 0，跳过并写明原因。

数据文件（追加写 JSONL，互不覆盖）：
- publish_registry.jsonl：一条发布登记一行；
- publish_snapshots.jsonl：一条检查点快照一行，同一作品同一
  检查点只允许一条成功记录，异常记录（anomaly 非空）可重试追加。
"""
import argparse
import fcntl
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

CHECKPOINTS_H = (1, 3, 6, 24)
REQUIRED_PUBLISH = ("work_id", "published_at", "route_tags",
                    "score_parts", "followers_before")
# feedback.calibrate 按这些键分摊指标权重；候选 score_parts 是
# tier/route_match/... 另一套键，直接喂进去权重分摊恒为 0。
# 登记时若有入选时增速构成 velocity_parts 就用它，否则校准行
# score_parts 置空并标注——路线加成仍可算，指标权重不动，
# 不拿发布后数据冒充入选时构成。
VELOCITY_METRICS = ("views", "likes", "comments", "shares", "saves")
ROUTES = ("娱乐", "浪漫", "幽默", "反差")
LATE_TOLERANCE_H = 2  # 检查点迟采超此窗打 late 标记


def _parse_ts(value):
    """ISO 时间 -> aware datetime；无时区按 +08:00（账号时区）。"""
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
    return dt


# 跨进程锁：每个数据文件独立锁文件 <data>.lock，与数据文件同目录。
# 全局锁顺序：CPU 重任务锁 > rea 队列锁 > library 锁 >
# publish registry 锁 > snapshots 锁，禁止反向；本模块双文件操作
# 一律先 registry 后 snapshots。flock 同进程不同 fd 也不重入，
# 故公开函数只取锁一次，内部一律走 *_unlocked helper。
def _lock_path(path):
    p = Path(path)
    return p.with_name(p.name + ".lock")


@contextmanager
def _locked(path, shared=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _lock_path(p).open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


@contextmanager
def _locked_many(paths, shared=False):
    """按给定顺序取锁（调用方保证 registry 在 snapshots 前）；
    同一锁文件只取一次，避免同进程重复取得非重入 flock 自死锁。"""
    seen = set()
    with ExitStack() as stack:
        for path in paths:
            key = os.path.realpath(_lock_path(path))
            if key in seen:
                continue
            seen.add(key)
            stack.enter_context(_locked(path, shared=shared))
        yield


def _read_jsonl(path):
    """无锁读；调用方须已持该文件锁（或接受撕裂读）。"""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _append_jsonl_unlocked(path, row):
    """无锁追加；调用方须已持该文件锁，检查到写入全程不释放。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _append_jsonl(path, row):
    with _locked(path):
        _append_jsonl_unlocked(path, row)


def checkpoint_schedule(published_at):
    """[{checkpoint_h, scheduled_at}]，ISO 带时区。"""
    base = _parse_ts(published_at)
    return [{"checkpoint_h": h,
             "scheduled_at": (base + timedelta(hours=h)).isoformat()}
            for h in CHECKPOINTS_H]


def register_publish(registry_path, record):
    """登记一条已发布作品。缺必填/重复 work_id 抛 ValueError。
    重复检查到追加写入全程持 registry 锁。"""
    with _locked(registry_path):
        return _register_publish_unlocked(registry_path, record)


def _register_publish_unlocked(registry_path, record):
    missing = [k for k in REQUIRED_PUBLISH
               if record.get(k) is None or record.get(k) == ""]
    if missing:
        raise ValueError(f"发布登记缺必填字段: {missing}")
    _parse_ts(record["published_at"])  # 时间格式先验，不存坏数据
    if not isinstance(record["work_id"], str) or not record["work_id"].isdigit():
        raise ValueError("work_id 须为纯数字字符串（19 位 ID 超 JS 安全整数）")
    tags = record["route_tags"]
    if not tags or any(t not in ROUTES for t in tags):
        raise ValueError(f"route_tags 须非空且 ⊆ {ROUTES}，否则路线加成静默失效")
    fb = record["followers_before"]
    if not isinstance(fb, int) or isinstance(fb, bool) or fb < 0:
        raise ValueError("followers_before 须为 ≥0 整数")
    vp = record.get("velocity_parts")
    if vp is not None:
        bad = [k for k, v in vp.items()
               if k not in VELOCITY_METRICS
               or not isinstance(v, (int, float)) or v < 0]
        if bad or sum(vp.values()) <= 0:
            raise ValueError(f"velocity_parts 键须 ⊆ METRICS 且值≥0、和>0，坏键 {bad}")
    existing = {r["work_id"] for r in _read_jsonl(registry_path)}
    if record["work_id"] in existing:
        raise ValueError(f"work_id {record['work_id']} 已登记，拒绝重复")
    row = dict(record)
    row.setdefault("status", "published")
    row["schedule"] = checkpoint_schedule(record["published_at"])
    _append_jsonl_unlocked(registry_path, row)
    return row


def record_snapshot(registry_path, snapshots_path, snapshot):
    """记一条检查点快照。成功记录同作品同检查点只许一条；
    anomaly 非空的异常记录可追加（重试不覆盖成功快照）。
    followers_total 已知时自动算 followers_gained。
    先 registry 锁后 snapshots 锁（全局锁顺序），冲突/补记检查
    到追加写入全程双持。"""
    with _locked_many([registry_path, snapshots_path]):
        return _record_snapshot_unlocked(registry_path, snapshots_path,
                                         snapshot)


def _record_snapshot_unlocked(registry_path, snapshots_path, snapshot):
    work_id = snapshot.get("work_id")
    checkpoint = snapshot.get("checkpoint_h")
    if not work_id or checkpoint not in CHECKPOINTS_H:
        raise ValueError(f"快照须有 work_id 且 checkpoint_h∈{CHECKPOINTS_H}")
    registry = {r["work_id"]: r for r in _read_jsonl(registry_path)}
    if work_id not in registry:
        raise ValueError(f"work_id {work_id} 未登记，先 register_publish")
    prior = [s for s in _read_jsonl(snapshots_path)
             if s.get("work_id") == work_id
             and s.get("checkpoint_h") == checkpoint
             and not s.get("anomaly")]
    row = dict(snapshot)
    if row.get("views") == 0:
        # 分享页/aid=6383 播放恒 0 是缺失不是真零，转 null 防假增速
        row["views"] = None
        row["views_note"] = "views=0 转 null（缺失不当 0）"
    sched = {c["checkpoint_h"]: c["scheduled_at"]
             for c in registry[work_id].get("schedule")
             or checkpoint_schedule(registry[work_id]["published_at"])}
    row.setdefault("scheduled_at", sched[checkpoint])
    if row.get("followers_total") is not None:
        computed = (row["followers_total"]
                    - registry[work_id]["followers_before"])
        if row.get("followers_gained") is not None \
                and row["followers_gained"] != computed:
            raise ValueError(
                f"followers_gained 直报 {row['followers_gained']} 与 "
                f"total-before {computed} 冲突，拒绝默默二选一")
        row["followers_gained"] = computed
    if isinstance(row.get("followers_gained"), (int, float)) \
            and row["followers_gained"] < 0:
        row["followers_note"] = "负涨粉（掉粉），保留原值进校准"
    if row.get("captured_at"):
        late_h = (_parse_ts(row["captured_at"])
                  - _parse_ts(row["scheduled_at"])).total_seconds() / 3600
        row["late_h"] = round(late_h, 2)
        if abs(late_h) > LATE_TOLERANCE_H:
            row["late"] = True
    if prior and not row.get("anomaly"):
        # 成功快照不许覆盖；唯一例外是补全缺失关键字段（views/
        # followers_gained 为 null 时用户后报播放量/粉丝数补记，
        # 2026-12-21 20:45 干跑发现原逻辑把补记也拒掉，与校准
        # skipped「待补记」文案矛盾）。补记不得改动已有非空字段。
        base = prior[-1]
        missing = [f for f in ("views", "followers_gained")
                   if base.get(f) is None]
        supplies = [f for f in missing if row.get(f) is not None]
        conflicts = [f for f in ("views", "likes", "comments", "shares",
                                 "saves", "followers_total",
                                 "followers_gained")
                     if base.get(f) is not None
                     and row.get(f) is not None and base[f] != row[f]]
        if not supplies or conflicts:
            raise ValueError(
                f"{work_id} {checkpoint}h 已有成功快照，拒绝覆盖"
                f"（可补字段 {missing}，冲突字段 {conflicts}）")
        merged = dict(base)
        for k, v in row.items():
            if v is not None:
                merged[k] = v
        if base.get("captured_at"):
            merged["original_captured_at"] = base["captured_at"]
        merged["supplement"] = True
        merged["supplement_fields"] = supplies
        row = merged
    _append_jsonl_unlocked(snapshots_path, row)
    return row


def due_checkpoints(registry_path, snapshots_path, now=None):
    # 共享锁读一致快照；取锁顺序仍 registry -> snapshots。
    with _locked_many([registry_path, snapshots_path], shared=True):
        return _due_checkpoints_unlocked(registry_path, snapshots_path, now)


def _due_checkpoints_unlocked(registry_path, snapshots_path, now=None):
    """到期未采的检查点清单（供每轮 cron 决定抓哪条，过护栏）。
    late_s>0 表示已逾期，补采时须保留实际 captured_at。"""
    now_dt = _parse_ts(now) if now else datetime.now(timezone.utc)
    # 24h 快照缺 views/followers_gained 不算采完：仍挂 due 提示补记，
    # 否则校准行永远进 skipped 且无人被提醒（20:45 干跑坑）。
    done, incomplete = set(), set()
    for s in _read_jsonl(snapshots_path):
        if s.get("anomaly"):
            continue
        key = (s["work_id"], s["checkpoint_h"])
        if s["checkpoint_h"] == 24 and (s.get("views") is None
                                        or s.get("followers_gained") is None):
            incomplete.add(key)
        else:
            done.add(key)
    incomplete -= done
    due = []
    for r in _read_jsonl(registry_path):
        for c in r.get("schedule") or checkpoint_schedule(r["published_at"]):
            if (r["work_id"], c["checkpoint_h"]) in done:
                continue
            sched = _parse_ts(c["scheduled_at"])
            if sched <= now_dt:
                item = {"work_id": r["work_id"],
                        "checkpoint_h": c["checkpoint_h"],
                        "scheduled_at": c["scheduled_at"],
                        "late_s": int((now_dt - sched).total_seconds())}
                if (r["work_id"], c["checkpoint_h"]) in incomplete:
                    item["supplement_needed"] = True
                due.append(item)
    return sorted(due, key=lambda d: d["scheduled_at"])


def build_calibration_rows(registry_path, snapshots_path):
    """24h 成功快照 -> feedback.py 校准输入行 + 跳过清单。
    views/followers_gained 缺失不填 0、不进校准。
    共享锁读一致快照；取锁顺序仍 registry -> snapshots。"""
    with _locked_many([registry_path, snapshots_path], shared=True):
        return _build_calibration_rows_unlocked(registry_path, snapshots_path)


def _build_calibration_rows_unlocked(registry_path, snapshots_path):
    registry = {r["work_id"]: r for r in _read_jsonl(registry_path)}
    rows, skipped = [], []
    published_ats = sorted(_parse_ts(r["published_at"])
                           for r in registry.values())
    # 同作品 24h 可有多行（原采缺字段 + 补记合并行）：取最后一条
    # 完整行进校准，补记成功后不再把原采缺失行报进 skipped。
    order, best = [], {}
    for s in _read_jsonl(snapshots_path):
        if s.get("checkpoint_h") != 24 or s.get("anomaly"):
            continue
        if s["work_id"] not in best:
            order.append(s["work_id"])
            best[s["work_id"]] = None
        if s.get("views") and s.get("followers_gained") is not None:
            best[s["work_id"]] = s
    for work_id in order:
        s = best[work_id]
        reg = registry.get(work_id)
        if reg is None:
            skipped.append({"work_id": work_id,
                            "reason": "无发布登记"})
            continue
        if s is None:
            skipped.append({
                "work_id": work_id,
                "reason": "24h views 或 followers_gained 缺失（null 不填 0），"
                          "待用户报播放量/粉丝总数后补记"})
            continue
        velocity = reg.get("velocity_parts") or {}
        parts = {m: velocity[m] for m in VELOCITY_METRICS
                 if isinstance(velocity.get(m), (int, float))}
        rows.append({
            "work_id": s["work_id"],
            "route_tags": reg.get("route_tags") or [],
            "template": reg.get("template"),
            "score_parts": parts,
            "score_parts_note": None if parts else
                "登记时无 velocity_parts，指标权重不分摊、仅路线加成",
            "views": s["views"],
            "followers_gained": s["followers_gained"],
            # feedback.calibrate 要求行内 efficiency，本模块算好定死契约
            "efficiency": s["followers_gained"] / s["views"] * 1000.0,
            "late": bool(s.get("late")),
            # 24h 窗口内有另一条发布则涨粉归因重叠，不双计须人工/日维度
            "attribution_overlap": any(
                0 < abs((_parse_ts(reg["published_at"]) - t).total_seconds())
                < 24 * 3600 for t in published_ats),
        })
    return rows, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description="发布登记/快照排期/校准汇总")
    ap.add_argument("--registry", default="data/publish_registry.jsonl")
    ap.add_argument("--snapshots", default="data/publish_snapshots.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rg = sub.add_parser("register"); rg.add_argument("record_json")
    sn = sub.add_parser("snapshot"); sn.add_argument("snapshot_json")
    du = sub.add_parser("due"); du.add_argument("--now", default="")
    ca = sub.add_parser("calibration"); ca.add_argument("--out", default="")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "register":
            out = register_publish(a.registry, json.loads(a.record_json))
        elif a.cmd == "snapshot":
            out = record_snapshot(a.registry, a.snapshots,
                                  json.loads(a.snapshot_json))
        elif a.cmd == "due":
            out = due_checkpoints(a.registry, a.snapshots, a.now or None)
        else:
            rows, skipped = build_calibration_rows(a.registry, a.snapshots)
            if a.out:
                Path(a.out).write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n"
                            for r in rows), encoding="utf-8")
            out = {"rows": rows, "skipped": skipped}
    except ValueError as e:
        print(f"拒绝: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
