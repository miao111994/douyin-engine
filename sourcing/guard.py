"""抖音访客接口出口 IP 保护护栏（用户 2026-12-21 明确要求）。

硬规则，宁可慢不可封：
- 单日请求量预算：用户 2026-12-21 覆盖自设预算——基本目标实现前
  不考虑自设请求预算（daily_budget=None/<=0 即不限量，只记账不拦截）；
  传入正数时仍按上限拒绝。串行间隔与异常退避不随预算覆盖而取消；
- 请求串行（进程内锁）+ 随机间隔，避免突发；
- 同作品计数快照间隔不低于 15 分钟，太近返回缓存快照；
- 出现 403/429/验证码/空返回等异常，立即停该路径并退避至少数小时，
  不重试轰炸、不换马甲硬冲，调用方改走虎牙/手动回退并报告；
- 每次请求记账落盘（data/douyin_guard.json），可审计。

状态文件只存计数与时间，不存任何凭据。
"""
import json
import random
import threading
import time
from datetime import datetime
from pathlib import Path


class GuardDenied(Exception):
    """护栏拒绝本次请求；reason 可直接报告，retry_after_s 为建议等待。"""

    def __init__(self, reason, retry_after_s=None, cached=None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after_s = retry_after_s
        self.cached = cached


def classify_anomaly(status, body_len, parsed_ok):
    """判断一次访客接口返回是否属于须退避的异常。返回原因或 None。

    注意：正常分享页 HTML 里也含 captcha 字样的 SDK 脚本，不能只看关键词，
    必须结合解析失败与响应体大小，避免误退避。
    """
    if status in (403, 429):
        return f"http_{status}"
    if status is not None and status >= 400:
        return f"http_{status}"
    if body_len == 0:
        return "empty_body"
    if not parsed_ok and body_len < 2000:
        return "unparseable_small_body"
    return None


class DouyinGuard:
    def __init__(self, state_path, daily_budget=150, min_interval_s=3.0,
                 max_interval_s=8.0, snapshot_interval_s=900,
                 backoff_s=4 * 3600, clock=time.time, sleeper=time.sleep,
                 rng=None):
        self.state_path = Path(state_path)
        # None/<=0 = 用户覆盖自设预算（不限量）；正数 = 硬上限
        self.daily_budget = (int(daily_budget)
                             if daily_budget is not None
                             and int(daily_budget) > 0 else None)
        self.min_interval_s = float(min_interval_s)
        self.max_interval_s = float(max_interval_s)
        self.snapshot_interval_s = float(snapshot_interval_s)
        self.backoff_s = float(backoff_s)
        self.clock = clock
        self.sleeper = sleeper
        self.rng = rng or random.Random()
        self._lock = threading.Lock()

    # ---------- 状态 ----------
    def _today(self, now):
        return datetime.fromtimestamp(now).strftime("%Y-%m-%d")

    def _load(self):
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save(self, state):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(self.state_path)

    def _fresh(self, state, now):
        if state.get("date") != self._today(now):
            state["date"] = self._today(now)
            state["count_today"] = 0
        state.setdefault("count_today", 0)
        state.setdefault("last_request_at", 0)
        state.setdefault("backoff_until", {})
        state.setdefault("last_snapshot_at", {})
        state.setdefault("snapshots", {})
        state.setdefault("log", [])
        return state

    # ---------- 核心 ----------
    def acquire(self, path, kind, aweme_id=None, snapshot=False):
        """请求前过护栏：退避/预算/快照间隔检查 + 串行随机间隔 + 记账。

        通过则返回 None（调用方随即发请求）；拒绝抛 GuardDenied。
        快照太近时 GuardDenied.cached 带上次快照，调用方直接用缓存。
        """
        with self._lock:
            now = self.clock()
            state = self._fresh(self._load(), now)
            until = state["backoff_until"].get(path, 0)
            if until > now:
                raise GuardDenied(
                    f"路径 {path} 退避中（异常后保护出口 IP），"
                    f"约 {int(until - now)} 秒后才可再试；改走虎牙/手动回退",
                    retry_after_s=until - now)
            if snapshot and aweme_id:
                last = state["last_snapshot_at"].get(str(aweme_id), 0)
                if now - last < self.snapshot_interval_s:
                    raise GuardDenied(
                        f"作品 {aweme_id} 快照间隔不足 15 分钟，用缓存",
                        retry_after_s=self.snapshot_interval_s - (now - last),
                        cached=state["snapshots"].get(str(aweme_id)))
            if (self.daily_budget is not None
                    and state["count_today"] >= self.daily_budget):
                raise GuardDenied(
                    f"抖音访客接口今日预算已用完"
                    f"（{state['count_today']}/{self.daily_budget}），"
                    "停该路径，改走虎牙/手动回退")
            # 串行随机间隔：距上次请求不足随机间隔则等
            gap = self.rng.uniform(self.min_interval_s, self.max_interval_s)
            wait = state["last_request_at"] + gap - now
            if wait > 0:
                self.sleeper(wait)
                now = self.clock()
            state["count_today"] += 1
            state["last_request_at"] = now
            state["log"] = (state["log"] + [{
                "ts": now, "path": path, "kind": kind,
                "aweme_id": str(aweme_id) if aweme_id else None,
                "count_today": state["count_today"],
            }])[-200:]
            self._save(state)

    def record_external(self, path, kind, aweme_id=None, reason=""):
        """补记已发生但当时未过护栏的请求（如主路径旧账）：只记账不发请求，
        不伪造 last_request_at。返回补记后今日计数。"""
        with self._lock:
            now = self.clock()
            state = self._fresh(self._load(), now)
            state["count_today"] += 1
            state["log"] = (state["log"] + [{
                "ts": now, "path": path, "kind": kind,
                "aweme_id": str(aweme_id) if aweme_id else None,
                "count_today": state["count_today"], "reason": reason,
            }])[-200:]
            self._save(state)
            return state["count_today"]

    def report_anomaly(self, path, reason):
        """异常即退避：该路径停至少 backoff_s，不重试。"""
        with self._lock:
            now = self.clock()
            state = self._fresh(self._load(), now)
            state["backoff_until"][path] = now + self.backoff_s
            state["log"] = (state["log"] + [{
                "ts": now, "path": path, "kind": "anomaly",
                "reason": reason,
                "backoff_until": now + self.backoff_s,
            }])[-200:]
            self._save(state)
            return state["backoff_until"][path]

    def record_snapshot(self, aweme_id, snapshot):
        with self._lock:
            now = self.clock()
            state = self._fresh(self._load(), now)
            state["last_snapshot_at"][str(aweme_id)] = now
            state["snapshots"][str(aweme_id)] = snapshot
            self._save(state)

    def status(self):
        now = self.clock()
        state = self._fresh(self._load(), now)
        return {
            "date": state["date"],
            "count_today": state["count_today"],
            "daily_budget": self.daily_budget,
            "budget_user_override": self.daily_budget is None,
            "remaining_today": (None if self.daily_budget is None else
                                max(self.daily_budget
                                    - state["count_today"], 0)),
            "backoff_until": {k: v for k, v in state["backoff_until"].items()
                              if v > now},
            "snapshot_interval_s": self.snapshot_interval_s,
            "tracked_snapshots": len(state["snapshots"]),
            "last_request_at": state["last_request_at"] or None,
        }
