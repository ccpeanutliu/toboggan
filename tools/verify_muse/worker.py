"""Run only one memory-intensive phase per subprocess. See tools.verify_muse."""

import argparse
import importlib
import time
from pathlib import Path

import torch

from tools.verify_a100.__main__ import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reference", "compare", "batch", "http"])
    parser.add_argument("model", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    module = "numerics" if args.stage in ("reference", "compare") else "service"
    run = getattr(importlib.import_module(f"tools.verify_muse.{module}"), args.stage)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = run(args.model, args.work)
    torch.cuda.synchronize()
    result.update(
        elapsed_seconds=time.monotonic() - start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    save(args.work / f"{args.stage}.json", result)


if __name__ == "__main__":
    main()
