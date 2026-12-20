"""python -m tools.bench --base-url http://127.0.0.1:8000 --model Qwen/Qwen3.8-27B --out bench.json"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from tools.bench.client import BenchOptions, run_bench
from tools.bench.workloads import PLAN_WORKLOADS, Workload, select
from tools.common.version import read_version


def _custom(spec: str) -> Workload:
    # name:input:output:c1,c2[:requests]
    parts = spec.split(":")
    if len(parts) not in (4, 5):
        raise argparse.ArgumentTypeError("格式是 name:input_tokens:output_tokens:c1,c2[:requests]")
    return Workload(
        parts[0],
        int(parts[1]),
        int(parts[2]),
        tuple(int(c) for c in parts[3].split(",")),
        int(parts[4]) if len(parts) == 5 else None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.bench")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--workloads", help="逗號分隔的 workload 名稱，預設計畫第 8 節的全部三組")
    parser.add_argument("--custom", type=_custom, action="append", help="自訂 workload，可重複")
    parser.add_argument("--out", help="結果 JSON 的路徑，預設印到 stdout")
    parser.add_argument(
        "--meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="記進結果的欄位，例如 gpu=A100 dtype=bf16 tp=1 engine=vllm",
    )
    parser.add_argument("--vocab-max", type=int)
    parser.add_argument("--prompt-mode", choices=("auto", "token_ids", "text"))
    parser.add_argument("--no-ignore-eos", action="store_true")
    args = parser.parse_args(argv)

    opts = BenchOptions()
    if args.vocab_max:
        opts = replace(opts, vocab_max=args.vocab_max)
    if args.prompt_mode:
        opts = replace(opts, prompt_mode=args.prompt_mode)
    if args.no_ignore_eos:
        opts = replace(opts, ignore_eos=False)
    workloads = (
        tuple(args.custom)
        if args.custom
        else select(PLAN_WORKLOADS, args.workloads.split(",") if args.workloads else None)
    )
    meta = dict(item.split("=", 1) for item in args.meta) | {"version": read_version()}
    result = run_bench(args.base_url, args.model, workloads, opts, meta)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    else:
        print(text)
    levels = result["levels"]
    return (
        1
        if not levels
        or any(level["failed"] or not level["ok"] or level["warmup_errors"] for level in levels)
        else 0
    )


if __name__ == "__main__":
    sys.exit(main())
