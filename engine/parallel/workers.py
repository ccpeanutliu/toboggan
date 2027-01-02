"""One private process group per single-host experiment.

Reference: PyTorch 2.15.0 distributed/distributed_c10d.py, init_process_group
and destroy_process_group. FileStore rendezvous avoids competing for a shared
port. The CPU transport uses only loopback. No group is created in the caller.
"""

import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from datetime import timedelta
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist


class WorkerError(RuntimeError):
    """One rank failed or exited without a result."""


def _worker(rank, size, fn, args, backend, root, timeout):
    try:
        torch.set_num_threads(1)
        if backend == "gloo":
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
        else:
            torch.cuda.set_device(rank)
        dist.init_process_group(
            backend=backend,
            store=dist.FileStore(str(root / "store"), size),
            rank=rank,
            world_size=size,
            timeout=timedelta(seconds=timeout),
        )
        try:
            value = fn(rank, size, *args)
            report = json.dumps(value, allow_nan=False)
        finally:
            dist.destroy_process_group()
        (root / f"{rank}.json").write_text(report, encoding="utf-8")
    except BaseException:
        (root / f"{rank}.error").write_text(traceback.format_exc(), encoding="utf-8")
        raise SystemExit(1) from None


def _cleanup(children):
    for child in children:
        if child.is_alive():
            child.terminate()
    for child in children:
        child.join(1)
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


def run_workers(world_size: int, fn, *args, backend: str = "gloo", timeout: float = 60.0) -> list:
    """Run a top-level fn(rank, world_size, *args) in fresh spawned processes.

    Results must be JSON data. The timeout covers launch, collective operations
    and group teardown. On any failure discard partial results and reap only
    the children of this invocation. NCCL requires one visible CUDA GPU per rank.
    """
    if type(world_size) is not int or world_size not in (1, 2, 4):
        raise ValueError("world_size must be 1, 2 or 4")
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if backend not in ("gloo", "nccl") or not dist.is_available():
        raise ValueError("requires torch.distributed with gloo or nccl")
    if backend == "gloo" and not dist.is_gloo_available():
        raise ValueError("Gloo unavailable")
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < world_size
    ):
        raise ValueError("NCCL requires one visible CUDA GPU per rank")
    context = mp.get_context("spawn")
    with TemporaryDirectory(prefix="toboggan-tp-") as directory:
        root = Path(directory).absolute()
        deadline = time.monotonic() + timeout
        children = []
        try:
            for rank in range(world_size):
                child = context.Process(
                    target=_worker, args=(rank, world_size, fn, args, backend, root, timeout)
                )
                child.start()
                children.append(child)
            pending = {p.sentinel: i for i, p in enumerate(children)}
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not (ready := wait(pending, timeout=remaining)):
                    raise TimeoutError(
                        f"worker deadline exceeded for ranks {sorted(pending.values())}"
                    )
                for sentinel in ready:
                    rank = pending.pop(sentinel)
                    child = children[rank]
                    child.join()
                    if child.exitcode != 0:
                        error = root / f"{rank}.error"
                        reason = error.read_text() if error.exists() else f"exit {child.exitcode}"
                        raise WorkerError(f"rank {rank} failed: {reason}")
            return [json.loads((root / f"{i}.json").read_text()) for i in range(world_size)]
        finally:
            _cleanup(children)
