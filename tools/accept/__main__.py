"""python -m tools.accept --config configs/m0.toml

通常由 repo 根目錄的 accept.sh 呼叫。離線規則：不從任何網路位置下載。
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

# 必須在 import transformers / huggingface_hub 之前設定。已經被設成別的值時不覆蓋，讓 preflight 報出來。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from tools.accept.pipeline import run_m0  # noqa: E402
from tools.accept.report import write_json, write_report  # noqa: E402
from tools.common.config import ConfigError, load_config  # noqa: E402


class Terminated(BaseException):
    """收到 SIGTERM 或 SIGHUP。繼承 BaseException，才不會被「單項失敗不中斷」的 except 吃掉。"""


def _raise_terminated(signum, _frame):
    # 收尾（關 vLLM、寫部分報告）期間再來的訊號不能打斷收尾，否則會留下 vLLM 的容器
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    raise Terminated(signal.Signals(signum).name)


def _chown_to_host_user(path: Path) -> None:
    """在環境包的容器裡是 root，寫出來的報告在主機上也會是 root 的。

    run-in-env.sh 會把主機使用者的 uid / gid 傳進來，結束前把報告目錄改回去，帶出時才不用 sudo。
    """
    uid, gid = os.environ.get("HOST_UID"), os.environ.get("HOST_GID")
    if not (uid and gid and uid.isdigit() and gid.isdigit()) or os.geteuid() != 0:
        return
    for item in [path, *path.rglob("*")]:
        try:
            os.chown(item, int(uid), int(gid), follow_symlinks=False)
        except OSError:
            pass


def _csv(value: str | None) -> list[str]:
    return [v for v in (value or "").split(",") if v]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.accept")
    parser.add_argument("--config", required=True)
    parser.add_argument("--report-dir", help="預設用設定檔的 run.report_dir，再不然是 reports/")
    parser.add_argument(
        "--only",
        help="只跑 id 以這些字串開頭的項目（逗號分隔），例如 golden、server.vllm-qwen4 或 server.<名稱>.bench",
    )
    parser.add_argument("--skip", help="跳過 id 以這些字串開頭的項目（逗號分隔）")
    parser.add_argument(
        "--no-resume", action="store_true", help="golden 全部重算，不沿用之前的結果"
    )
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[accept] 設定檔錯誤：{exc}", file=sys.stderr)
        return 2
    report_dir = Path(args.report_dir or cfg["run"].get("report_dir", "reports"))
    report_dir.mkdir(parents=True, exist_ok=True)

    # 被 kill 或 SSH 斷線時也要走到 finally：關掉自己啟動的 server，並留下到目前為止的報告
    previous = {}
    if __name__ == "__main__":
        if os.environ.get("LLM_ENGINE_IGNORE_SIGHUP") == "1":
            # 在環境包的容器裡（run-in-env.sh 會設這個變數）：SIGHUP 只會來自 docker CLI 的轉送，
            # 也就是主機那邊的終端機或 SSH 連線斷了。實測過，就算用 nohup 啟動，docker CLI 還是會把
            # SIGHUP 轉進來。跑了幾個小時的驗收不該因為連線斷掉就中止，所以這裡忽略它；
            # 要中止請用 docker stop -t 300 llm-engine-accept（送的是 SIGTERM）。
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            # 原本就被設成忽略的訊號不接手：用 nohup 啟動時 SIGHUP 是被忽略的，接手等於把 nohup 取消掉
            if signal.getsignal(sig) is not signal.SIG_IGN:
                previous[sig] = signal.signal(sig, _raise_terminated)
    try:
        report = run_m0(
            cfg,
            Path(args.config),
            report_dir,
            _csv(args.only),
            _csv(args.skip),
            no_resume=args.no_resume,
            on_progress=lambda partial: write_json(partial, report_dir),
        )
    except (Terminated, KeyboardInterrupt) as exc:
        reason = str(exc) or type(exc).__name__
        print(f"[accept] 被中斷（{reason}）。到目前為止的結果在 {report_dir} 的部分報告裡。")
        return 130
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        _chown_to_host_user(report_dir)
    json_path, md_path = write_report(report, report_dir)
    _chown_to_host_user(report_dir)
    print(f"[accept] 報告：{json_path}、{md_path}")
    print(f"[accept] {report['summary']}")
    return 1 if report["summary"]["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
