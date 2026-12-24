"""CPU 重任务跨进程锁（P0-2）：共享约 1.5 核有效算力下，渲染 /
rea 深拆 / 本地 ASR / GTCRN 必须串行，README 的口头约束落成机制。

实现：标准库 fcntl.flock 独占锁 + 同进程可重入计数。
- 跨进程：第二个进程在 flock 上等待，不并行；持有者异常退出或被
  终止时内核自动释放，等待者继续。锁文件不删除（删文件有竞态，
  会让两个进程锁住不同 inode 假互斥）。
- 同进程嵌套（CLI edit 持锁 -> pipeline 内 GTCRN 再取同锁）：同
  线程计数 +1 直接返回，不重复 flock、不死锁。
- 同进程异线程：等待持有线程释放后才取得，不靠计数假装重入
  并行跑两条 CPU 重任务。
- fork 后子进程继承的登记按 pid 失效处理：子进程重新 flock，
  不会误以为自己已持有父进程的锁。

锁路径解析顺序：显式参数 > 环境变量 ENGINE_CPU_LOCK_PATH >
config.json 的 runtime.cpu_lock_path > 默认
data/locks/cpu-heavy.lock；相对路径一律按引擎目录解析（不随
cwd 漂移）。测试必须显式注入临时目录绝对路径，不碰生产 data/。

纯 I/O / 网络等待不拿此锁（fetch、guard、rea enqueue、Groq
交叉核对等）；拿锁范围只覆盖 CPU 重阶段。
"""
import fcntl
import json
import os
import threading
import time
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CPU_LOCK_PATH = ENGINE_DIR / "data" / "locks" / "cpu-heavy.lock"
ENV_LOCK_PATH = "ENGINE_CPU_LOCK_PATH"


class CpuLockBusy(RuntimeError):
    """非阻塞/超时取得 CPU 重任务锁失败：已有重任务在跑。"""


def _as_engine_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ENGINE_DIR / path


def configured_cpu_lock_path(config_path=None):
    """环境变量或 config.json 显式配置的锁路径；未配置返回 None。

    调用方（如 audio_clean 按 cache 目录推导临时锁）用它判断
    是否有统一配置需要优先遵守。config 读不到/字段非法不崩，
    按未配置处理（旧配置缺 runtime 段是常态）。"""
    env = os.environ.get(ENV_LOCK_PATH)
    if env:
        return _as_engine_path(env)
    cfg_file = Path(config_path) if config_path else ENGINE_DIR / "config.json"
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        value = (cfg.get("runtime") or {}).get("cpu_lock_path")
    except Exception:
        return None
    if isinstance(value, str) and value.strip():
        return _as_engine_path(value.strip())
    return None


def resolve_cpu_lock_path(lock_path=None, config_path=None):
    """显式注入 > 环境变量/config 配置 > 默认 data/locks/。"""
    if lock_path:
        return _as_engine_path(lock_path)
    return configured_cpu_lock_path(config_path) or DEFAULT_CPU_LOCK_PATH


# 同进程登记：resolved path -> {pid, owner_thread, count, fh}
# fh 为 None 表示已登记、正在 flock 等待（异线程须等它落定）。
_registry = {}
_registry_cond = threading.Condition()


class CpuHeavyLock:
    """可重入跨进程 CPU 重任务锁（上下文管理器）。

    blocking=False 或 timeout 到期仍拿不到时抛 CpuLockBusy；
    默认无限等待（排队串行，不抢占、不并行）。"""

    def __init__(self, lock_path=None, *, blocking=True, timeout=None):
        # resolve 规范化（含 .. 与符号链接），保证同文件不同拼写
        # 在同进程 registry 中是同一 key，避免嵌套自阻塞（监工核验）。
        self.path = resolve_cpu_lock_path(lock_path).resolve()
        self.blocking = blocking
        self.timeout = timeout
        self._held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False

    def acquire(self):
        if self._held:
            raise RuntimeError("同一 CpuHeavyLock 对象不可重复 acquire；"
                               "嵌套请用新的 cpu_heavy_lock(...)")
        key = str(self.path)
        me = threading.get_ident()
        deadline = (time.monotonic() + self.timeout
                    if self.timeout is not None else None)
        with _registry_cond:
            while True:
                state = _registry.get(key)
                if state is not None and state["pid"] != os.getpid():
                    # fork 继承的登记：父进程的锁不是子进程的。
                    # 不关闭继承的 fh（与父进程共享打开文件描述，
                    # 关闭可能误放父锁），只忘掉登记重新 flock。
                    del _registry[key]
                    state = None
                if state is None:
                    state = {"pid": os.getpid(), "owner_thread": me,
                             "count": 1, "fh": None}
                    _registry[key] = state
                    break
                if state["owner_thread"] == me:
                    state["count"] += 1
                    self._held = True
                    return self
                # 同进程异线程持有：等它释放（或超时/非阻塞报错）
                if not self.blocking:
                    raise CpuLockBusy(
                        f"CPU 重任务锁被同进程另一线程持有: {self.path}")
                wait_s = 0.05
                if deadline is not None:
                    wait_s = min(wait_s, deadline - time.monotonic())
                    if wait_s <= 0:
                        raise CpuLockBusy(
                            f"等待 CPU 重任务锁超时: {self.path}")
                _registry_cond.wait(wait_s)
        # 已登记为本线程持有（count=1），再做跨进程 flock；
        # flock 阻塞期间不持登记锁，异线程在条件变量上等。
        try:
            fh = self._flock(deadline)
        except BaseException:
            with _registry_cond:
                if _registry.get(key) is state:
                    del _registry[key]
                _registry_cond.notify_all()
            raise
        with _registry_cond:
            state["fh"] = fh
            _registry_cond.notify_all()
        self._held = True
        return self

    def _flock(self, deadline):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        try:
            if self.blocking and deadline is None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            else:
                while True:
                    try:
                        fcntl.flock(fh.fileno(),
                                    fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if not self.blocking or (
                                deadline is not None
                                and time.monotonic() >= deadline):
                            raise CpuLockBusy(
                                f"CPU 重任务锁被其他进程持有: {self.path}")
                        time.sleep(0.05)
        except BaseException:
            fh.close()
            raise
        # 诊断信息：谁在持锁。只写不读，写失败不影响锁本身。
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid={os.getpid()} "
                     f"acquired_at={time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            fh.flush()
        except OSError:
            pass
        return fh

    def release(self):
        if not self._held:
            return
        self._held = False
        key = str(self.path)
        fh = None
        with _registry_cond:
            state = _registry.get(key)
            if state is None or state["pid"] != os.getpid():
                return
            state["count"] -= 1
            if state["count"] > 0:
                return
            fh = state["fh"]
            del _registry[key]
            _registry_cond.notify_all()
        if fh is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()


def cpu_heavy_lock(lock_path=None, *, blocking=True, timeout=None):
    """取得 CPU 重任务锁的上下文管理器（见模块 docstring）。"""
    return CpuHeavyLock(lock_path, blocking=blocking, timeout=timeout)
