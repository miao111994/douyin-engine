"""抖音访客接口出口 IP 保护护栏（用户 2026-12-21 明确要求）。

硬规则，宁可慢不可封：
- 单日请求量预算：用户 2026-12-21 覆盖自设预算——基本目标实现前
  不考虑自设请求预算（daily_budget=None/<=0 即不限量，只记账不拦截）；
  传入正数时仍按上限拒绝。串行间隔与异常退避不随预算覆盖而取消；
- 请求串行 + 随机间隔，避免突发；
- 同作品计数快照间隔不低于 15 分钟，太近返回缓存快照；
- 出现 403/429/验证码/空返回等异常，立即停该路径并退避至少数小时，
  不重试轰炸、不换马甲硬冲，调用方改走虎牙/手动回退并报告；
- 每次请求记账落盘（data/douyin_guard.json），可审计。

跨进程互斥（P0-1，2026-12-24）：
- 请求作用域锁（<state>.request.lock，fcntl.flock）：串行化受护请求
  的完整生命周期。request_scope() 在作用域开始前检查退避/预算/快照
  间隔/随机间隔并记账，作用域退出后才允许下一个进程开始；
  daily_budget 关闭时同样串行。进程退出/被杀时 OS 自动释放 flock。
- 状态文件锁（<state>.state.lock，fcntl.flock）：只保护每个状态
  读改写临界区（acquire 的检查记账、record_external、report_anomaly、
  record_snapshot、status 读取），不持有到网络结束，作用域活动期间
  其他进程仍可补记/报异常。
- 固定取得顺序防死锁：先请求作用域锁，后状态文件锁；绝不反向取得。
  两把锁均不可重入，同线程嵌套取得直接抛 RuntimeError 而非死锁。

记账单位口径（count_today 计「受护操作」，不是子进程内子 HTTP 数）：
- share/detail、amemv_detail/detail：1 次详情 HTTP GET = +1；
- amemv_detail/snapshot（及 share/snapshot）：1 次快照详情 HTTP GET
  = +1；作用域准入时即预留该作品快照时刻（last_snapshot_at），并发
  的同作品快照因此只能拿到缓存或被明确拒绝，不会重复发请求；
- challenge/discover、feed/discover、hot/discover：1 次发现 HTTP
  GET = +1；
- play/download：1 次 play 接口媒体下载 HTTP = +1，与此前详情分开
  计（分享页取源合计 detail 1 + download 1 = 2）；
- douyin_standalone/fetch_detail：1 次 standalone 子进程取源操作
  = +1。子进程内部含 1 次签名详情 API GET + 媒体下载（多条候选
  直链依次尝试、每条 Range 续传重试），这些子 HTTP 不逐个计数，
  但全程在同一请求作用域内串行；预算约束的是取源操作数，
  不是原始 HTTP 请求数，不得对外宣称后者；
- douyin_standalone/fetch_detail_retry：访客失效后的 1 次重试操作
  = +1，含访客重铸（无头浏览器）+ 第二次子进程（详情+下载+内部
  重试同上）；作用域准入后即使重铸失败也已计数（尝试已发生）；
- record_external 的任意 kind（如 fetch_manual_record）：调用方
  声明的一次已发生受护操作 = +1，只记账不发请求、不伪造
  last_request_at；
- anomaly 日志：只记退避，+0；
- 本地缓存命中（原片缓存、快照缓存）：不进作用域，+0。
daily_budget 与 count_today 均按上述受护操作单位比较。

状态文件只存计数与时间，不存任何凭据。
"""
import contextlib
import fcntl
import json
import os
import random
import threading
import time
from datetime import datetime
from pathlib import Path

# 同进程同线程已持有锁登记（防 flock 非重入自死锁）；key 含 pid，
# fork 出的子进程不误判父进程的持有记录。
_HELD_LOCKS = set()
_HELD_LOCKS_GUARD = threading.Lock()


@contextlib.contextmanager
def _flock_exclusive(lock_path):
    """跨进程独占 flock；进程退出/被杀时 OS 自动释放。不可重入。"""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = (str(lock_path.resolve()), os.getpid(), threading.get_ident())
    with _HELD_LOCKS_GUARD:
        if key in _HELD_LOCKS:
            raise RuntimeError(
                f"护栏锁不可重入（嵌套取得 {lock_path.name} 会死锁）；"
                "受护操作不得在请求作用域内再开作用域")
        _HELD_LOCKS.add(key)
    fh = None
    try:
        fh = open(lock_path, "a+", encoding="utf-8")
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        if fh is not None:
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            finally:
                fh.close()
        with _HELD_LOCKS_GUARD:
            _HELD_LOCKS.discard(key)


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
        # 请求作用域锁与状态文件锁与状态文件同目录、同名前缀
        self.request_lock_path = self.state_path.with_name(
            self.state_path.name + ".request.lock")
        self.state_lock_path = self.state_path.with_name(
            self.state_path.name + ".state.lock")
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

    # ---------- 状态（调用方须持有状态文件锁） ----------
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
        tmp = self.state_path.with_name(
            f"{self.state_path.name}.tmp{os.getpid()}"
            f".{threading.get_ident()}")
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
    def _check_and_account(self, path, kind, aweme_id=None, snapshot=False):
        """退避/预算/快照间隔检查 + 随机间隔 + 记账 +1。

        调用方须持有请求作用域锁（保证检查与记账之间无其他受护请求
        插入）。状态文件锁只包住每次读改写：间隔等待期间释放状态锁
        （仍持有请求锁），等待后重新检查——期间其他进程的补记/退避/
        快照记录都可能改变结论。拒绝抛 GuardDenied 且不计数。
        """
        gap = self.rng.uniform(self.min_interval_s, self.max_interval_s)
        while True:
            with _flock_exclusive(self.state_lock_path):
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
                # 串行随机间隔：距上次请求启动不足随机间隔则等；
                # 且请求作用域保证上次请求已完成才轮到本次
                wait = state["last_request_at"] + gap - now
                if wait <= 0:
                    state["count_today"] += 1
                    state["last_request_at"] = now
                    if snapshot and aweme_id:
                        # 预留快照时刻：并发同作品快照在本次记录落盘前
                        # 也只能拿缓存/被拒绝，不重复发请求；请求失败
                        # 时保留预留（异常路径本就退避数小时，保守）
                        state["last_snapshot_at"][str(aweme_id)] = now
                    state["log"] = (state["log"] + [{
                        "ts": now, "path": path, "kind": kind,
                        "aweme_id": str(aweme_id) if aweme_id else None,
                        "count_today": state["count_today"],
                    }])[-200:]
                    self._save(state)
                    return
            self.sleeper(wait)

    @contextlib.contextmanager
    def request_scope(self, path, kind, aweme_id=None, snapshot=False):
        """受护请求作用域：跨进程串行化完整网络生命周期。

        进入时取得请求作用域锁并完成检查记账（记账单位见模块
        docstring）；作用域内状态文件锁不持有，record_external/
        report_anomaly/record_snapshot 可并发完成（固定顺序：
        请求锁 -> 状态锁）。退出（含异常/进程被杀）释放请求锁。
        拒绝抛 GuardDenied 且不计数、不进入作用域体。
        """
        with _flock_exclusive(self.request_lock_path):
            self._check_and_account(path, kind, aweme_id=aweme_id,
                                    snapshot=snapshot)
            yield self

    def acquire(self, path, kind, aweme_id=None, snapshot=False):
        """请求前过护栏的瞬时检查记账（兼容旧调用方）。

        在请求作用域锁内完成检查/间隔/记账后立即释放——只串行化
        检查记账本身，不串行化调用方随后的网络生命周期。真正发
        请求的调用方必须改用 request_scope() 包住整个请求。
        通过则返回 None；拒绝抛 GuardDenied。快照太近时
        GuardDenied.cached 带上次快照，调用方直接用缓存。
        """
        with _flock_exclusive(self.request_lock_path):
            self._check_and_account(path, kind, aweme_id=aweme_id,
                                    snapshot=snapshot)

    def record_external(self, path, kind, aweme_id=None, reason=""):
        """补记已发生但当时未过护栏的请求（如主路径旧账）：只记账不发请求，
        不伪造 last_request_at。返回补记后今日计数。"""
        with _flock_exclusive(self.state_lock_path):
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
        with _flock_exclusive(self.state_lock_path):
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
        with _flock_exclusive(self.state_lock_path):
            now = self.clock()
            state = self._fresh(self._load(), now)
            state["last_snapshot_at"][str(aweme_id)] = now
            state["snapshots"][str(aweme_id)] = snapshot
            self._save(state)

    def status(self):
        with _flock_exclusive(self.state_lock_path):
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
                "backoff_until": {k: v for k, v in
                                  state["backoff_until"].items()
                                  if v > now},
                "snapshot_interval_s": self.snapshot_interval_s,
                "tracked_snapshots": len(state["snapshots"]),
                "last_request_at": state["last_request_at"] or None,
            }
