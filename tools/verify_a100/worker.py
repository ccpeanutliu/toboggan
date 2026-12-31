"""Run one existing verification CLI in a fresh process, including its allocator peaks."""

import json
import sys
from pathlib import Path


def main():
    import torch

    metrics, command, *args = sys.argv[1:]
    try:
        if command == "golden":
            from tools.golden.generate import main as run
        elif command == "layerdiff":
            from tools.layerdiff.__main__ import main as run
        elif command == "m2":
            from tools.m2_invariance import main as run
        else:
            raise ValueError(command)
        return run(args)
    finally:
        if torch.cuda.is_initialized():
            peaks = {
                "allocated_bytes": torch.cuda.max_memory_allocated(),
                "reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            Path(metrics).write_text(json.dumps(peaks))


if __name__ == "__main__":
    sys.exit(main())
