"""啟動、等待、關閉一個由設定檔指定指令的 server（M0 用來跑 vLLM）。

啟動指令完全由設定檔決定（docker run、vllm serve 都可以），因為 GPU 環境能不能跑 Docker 還不確定。
啟動失敗不是例外狀況：A100 上哪些組合跑不起來，正是 gap report 要記錄的事。

最需要防的是「量到別人」：port 上如果留著前一個組合或前一次執行的 server，health check 會立刻
回 200，接下來的 smoke、bench、fixture 全部記到錯的組合名下，而且看起來都通過。所以啟動前先確認
port 沒有人在聽，ready 之後也持續確認自己啟動的 process 還活著。
"""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

_ERROR_LINE = re.compile(
    r"error|exception|traceback|not supported|unsupported|no kernel image|out of memory|"
    r"\boom\b|cuda|failed|fatal|abort|killed",
    re.IGNORECASE,
)


def tail(path: Path, lines: int = 200, max_chars: int = 20_000) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(errors="replace")
    return "\n".join(text.splitlines()[-lines:])[-max_chars:]


def error_lines(path: Path, limit: int = 40) -> list[str]:
    """log 裡看起來像錯誤的行，取最後幾行。給 gap report 快速看失敗原因用。"""
    if not path.is_file():
        return []
    hits = [
        line[:500]
        for line in path.read_text(errors="replace").splitlines()
        if _ERROR_LINE.search(line)
    ]
    return hits[-limit:]


def port_in_use(base_url: str) -> bool:
    parsed = urlparse(base_url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    with socket.socket() as sock:
        sock.settimeout(2.0)
        return sock.connect_ex((parsed.hostname or "127.0.0.1", port)) == 0


def _run_quietly(cmd: list, timeout: float) -> dict:
    """執行輔助指令（pre_cmd、stop_cmd）。失敗只記錄，不往外丟例外。"""
    try:
        proc = subprocess.run(
            [str(part) for part in cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {"returncode": proc.returncode, "output": (proc.stdout + proc.stderr)[-1000:]}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


class ManagedServer:
    def __init__(self, spec: dict, log_path: Path):
        self.spec = spec
        self.log_path = log_path
        self.process: subprocess.Popen | None = None
        self._log = None

    @property
    def base_url(self) -> str:
        return self.spec["base_url"].rstrip("/")

    def start(self) -> dict:
        """啟動 server。port 已經有人在聽時不啟動，回傳 {"state": "port_in_use"}。"""
        info: dict = {}
        if pre_cmd := self.spec.get("pre_cmd"):
            # 例如 docker rm -f <名稱>：清掉上一次沒收乾淨的 container
            info["pre_cmd"] = _run_quietly(pre_cmd, timeout=120)
        if port_in_use(self.base_url):
            return info | {"state": "port_in_use"}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ | {k: str(v) for k, v in self.spec.get("env", {}).items()}
        self._log = self.log_path.open("wb")
        # 自己一個 process group，關閉時才能連子 process 一起結束
        self.process = subprocess.Popen(
            [str(part) for part in self.spec["cmd"]],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        return info | {"state": "started"}

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def wait_ready(self) -> dict:
        """等到 health 回 200、process 自己結束，或逾時。回傳 state 與花費秒數。"""
        timeout = float(self.spec.get("ready_timeout_s", 3600))
        interval = float(self.spec.get("poll_interval_s", 5))
        url = self.base_url + self.spec.get("health_path", "/health")
        started = time.time()
        last_error = None
        while True:
            elapsed = time.time() - started
            healthy = False
            try:
                # trust_env=False：打的是本機，不能被環境裡的 http_proxy 帶去走 proxy
                healthy = httpx.get(url, timeout=5.0, trust_env=False).status_code == 200
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            # health 之後才檢查 process：回 200 的必須是還活著的這一個
            code = self.process.poll()
            if code is not None:
                return {"state": "exited", "returncode": code, "seconds": round(elapsed, 1)}
            if healthy:
                return {"state": "ready", "seconds": round(elapsed, 1)}
            if elapsed >= timeout:
                return {"state": "timeout", "seconds": round(elapsed, 1), "last_error": last_error}
            time.sleep(interval)

    def stop(self) -> dict:
        """關閉 server。這裡不能丟例外：它在 finally 裡，丟出去會讓整趟驗收沒有報告。"""
        info: dict = {}
        if self.process is None:
            # 沒有啟動任何東西（例如 port 已經被佔用）：不執行 stop_cmd，也不等 port 釋放
            return info
        started = time.time()
        stop_cmd = self.spec.get("stop_cmd")
        if stop_cmd:
            info["stop_cmd"] = _run_quietly(stop_cmd, timeout=180)
        if stop_cmd and info["stop_cmd"].get("returncode") == 0:
            # stop_cmd 成功了，給 process 機會自己收尾。docker run --rm 的 CLI 會等到 container 移除
            # 才結束；太早送 SIGTERM，下一個同名的 container 可能撞到還沒移除的舊名稱。
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
        # leader 已經結束也要對整個 group 送訊號，否則同 group 的 worker 可能留下來
        for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.process.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                self.process.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
        info["returncode"] = self.process.poll()
        if self._log is not None:
            self._log.close()
            self._log = None
        deadline = time.time() + 30
        while port_in_use(self.base_url) and time.time() < deadline:
            time.sleep(1)
        info["port_released"] = not port_in_use(self.base_url)
        # 關閉發生在 finally 裡，報告上 stop 那一項的秒數量不到它，所以另外記
        info["stop_seconds"] = round(time.time() - started, 1)
        return info
