"""python -m tools.record --config configs/m0.toml --model qwen3_8_27b --base-url http://127.0.0.1:8000 --out DIR"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tools.common.config import load_config, model_config
from tools.record.recorder import record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.record")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, help="設定檔 [models.<name>] 的 name")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    model = model_config(load_config(args.config), args.model)
    summary = record(args.base_url, model["served_name"], model.get("fixtures", {}), Path(args.out))
    print(f"[record] {summary['cases']} 筆，意外的狀態碼：{summary['unexpected']}")
    if not summary["cases"] or summary["invalid"]:
        print(f"[record] 無效案例：{summary['invalid']}，詳見 index.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
