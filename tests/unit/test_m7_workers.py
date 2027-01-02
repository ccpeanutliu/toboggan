"""Exercise real single-host Gloo collectives, timeouts and teardown."""

import multiprocessing as mp
import os
import time

import pytest
import torch
import torch.distributed as dist

from engine.parallel.workers import WorkerError, run_workers


def _collect(rank, size, initial):
    assert dist.get_rank() == rank and dist.get_world_size() == size
    value = torch.tensor(initial + rank)
    dist.all_reduce(value)
    return {"pid": os.getpid(), "rank": rank, "sum": value.item()}


def _fail(rank, size):
    if rank == 0:
        raise RuntimeError("injected error")
    time.sleep(60)


def _hang(rank, size):
    time.sleep(60)


def _bad_json(rank, size):
    return float("nan")


def test_collect_and_failure_cleanup(monkeypatch, tmp_path):
    import tempfile

    tmp_path = tmp_path / "分工 測試"
    tmp_path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    previous = {p.pid for p in mp.active_children()}
    interface = os.environ.get("GLOO_SOCKET_IFNAME")
    with pytest.raises(WorkerError, match="rank 0 failed.*(?s:.*injected error)"):
        run_workers(2, _fail, timeout=30)
    with pytest.raises(TimeoutError):
        run_workers(1, _hang, timeout=0.25)
    with pytest.raises(WorkerError, match="JSON compliant"):
        run_workers(1, _bad_json)
    rows = run_workers(2, _collect, 4)
    assert [r["rank"] for r in rows] == [0, 1]
    assert [r["sum"] for r in rows] == [9, 9]
    assert len({os.getpid(), *(r["pid"] for r in rows)}) == 3
    assert not dist.is_initialized()
    assert os.environ.get("GLOO_SOCKET_IFNAME") == interface
    assert not ({p.pid for p in mp.active_children()} - previous)
    assert not list(tmp_path.glob("toboggan-tp-*"))


@pytest.mark.parametrize("size", [0, 3, -1, True, 2.0])
def test_reject_world_size(size):
    with pytest.raises(ValueError, match="world_size"):
        run_workers(size, _collect)


@pytest.mark.parametrize("timeout", [-1, 0, float("inf"), float("nan"), False])
def test_reject_invalid_deadline(timeout):
    with pytest.raises(ValueError, match="timeout"):
        run_workers(1, _collect, timeout=timeout)


def test_reject_missing_hardware(monkeypatch):
    with pytest.raises(ValueError, match="gloo or nccl"):
        run_workers(2, _collect, backend="fake")
    monkeypatch.setattr(dist, "is_nccl_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="NCCL"):
        run_workers(2, _collect, backend="nccl")
