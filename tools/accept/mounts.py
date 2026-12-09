"""列出在環境包容器裡跑驗收時要掛載的主機路徑。由 run-in-env.sh 呼叫。

  python -m tools.accept.mounts --config configs/m0.a100.toml

每行輸出「模式、tab、絕對路徑」，模式是 ro（權重等唯讀資料）或 rw（work_dir、報告目錄）。
已經在程式碼包目錄底下的路徑不用列，整個程式碼包本來就會掛進去。

這支程式在只掛了程式碼包的容器裡執行，看不到權重目錄，所以只讀設定檔、不檢查路徑存不存在；
存在與否由 run-in-env.sh 在主機上檢查。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tools.common.config import ConfigError, load_config
from tools.common.version import REPO_ROOT


def collect(
    cfg: dict, root: Path = REPO_ROOT, report_dir: str | None = None
) -> list[tuple[str, str]]:
    found: dict[str, str] = {}

    def add(mode: str, raw: str | None) -> None:
        if not raw:
            return
        path = Path(raw)
        path = path if path.is_absolute() else root / path
        text = str(path)
        if path == root or root in path.parents:
            return
        # 同一個路徑同時被列成 ro 與 rw 時用 rw
        if found.get(text) != "rw":
            found[text] = mode

    add("rw", cfg["run"]["work_dir"])
    # 和 tools.accept 的解析順序相同：命令列的 --report-dir 優先。沒有掛到的話，報告會寫在容器裡，
    # 容器結束就消失
    add("rw", report_dir or cfg["run"].get("report_dir", "reports"))
    for model in cfg["models"].values():
        add("ro", model["path"])
        add("ro", model.get("expected_sha256_file"))
        add("ro", model.get("golden", {}).get("tokenizer_path"))
    # 權重目錄裡的檔案如果是指向別處的 symlink（例如 HF cache 的 snapshot 結構），
    # 要把實際存放的目錄也列在 run.extra_mounts，否則容器裡讀不到
    for extra in cfg["run"].get("extra_mounts", []):
        add("ro", extra)
    return sorted((mode, path) for path, mode in found.items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.accept.mounts")
    parser.add_argument("--config", required=True)
    parser.add_argument("--report-dir")
    # 其餘是要傳給 accept 的參數，這裡不需要
    args, _ = parser.parse_known_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"設定檔錯誤：{exc}", file=sys.stderr)
        return 2
    for mode, path in collect(cfg, report_dir=args.report_dir):
        print(f"{mode}\t{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
