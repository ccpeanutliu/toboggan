import pytest
import torch
import torch.distributed as dist

from engine.moe.exchange import expert_parallel
from engine.moe.reference import ExpertBank, moe_reference
from engine.moe.router import Routes, route
from engine.parallel.workers import WorkerError, run_workers


def _check(rank, size, device):
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    seed = torch.Generator().manual_seed(37)

    def rand(*shape):
        return (torch.randn(*shape, generator=seed) * 0.25).to(device=device, dtype=dtype)

    def bank(n):
        return ExpertBank(rand(n, 32, 16), rand(n, 16, 32), rand(n, 32, 16))

    experts, shared = bank(8), bank(1)
    local = ExpertBank(
        *(w.chunk(size, dim=0)[rank].clone() for w in (experts.w1, experts.w2, experts.w3))
    )
    gate = rand(8, 16)
    bias = torch.zeros(8, device=device)
    report = {}
    for case in ("even", "skew", "empty_source", "all_empty"):
        n = rank + 3
        if case == "all_empty" or (case == "empty_source" and rank == 0):
            n = 0
        x = rand(n, 16)
        r = route(x, gate, bias, top_k=2)
        if case == "skew":
            # Only rank zero owns active experts, even for a four-rank group.
            r = Routes(torch.tensor([[1, 0]], device=device).expand(n, 2), r.weights)
        elif case == "empty_source":
            # Rank zero submits no tokens but has an expert for all peers.
            r = Routes(torch.tensor([[7, 0]], device=device).expand(n, 2), r.weights)
        output = expert_parallel(x, r, local, shared)
        ref = moe_reference(x, r, experts, shared)
        torch.testing.assert_close(output.hidden, ref)
        report[case] = dict(sent=output.sent, received=output.received, n=n)
    return report


def _mismatch(rank, size):
    x = torch.ones(1, 1)
    one = ExpertBank(*(x[None] for _ in range(3)))
    return expert_parallel(x, Routes(torch.tensor([[0]]), x), one, one, limit=10.0 + rank)


def _verify(groups):
    for rank, report in enumerate(groups):
        for key, row in report.items():
            assert sum(row["sent"]) == row["n"] * 2
            assert row["received"] == [g[key]["sent"][rank] for g in groups]
    assert sum(sum(r["skew"]["sent"]) for r in groups) == sum(groups[0]["skew"]["received"])
    assert all(not sum(r["skew"]["received"]) for r in groups[1:])
    assert not sum(groups[0]["empty_source"]["sent"])
    if len(groups) > 1:
        assert sum(groups[0]["empty_source"]["received"]) > 0
    assert all(not sum(r["all_empty"]["received"]) for r in groups)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_roundtrip_across_gloo_workers(world):
    _verify(run_workers(world, _check, "cpu"))
    assert not dist.is_initialized()


def test_disagreement_aborts_without_silent_rerouting():
    with pytest.raises(WorkerError, match="ranks disagree"):
        run_workers(2, _mismatch)
    assert not dist.is_initialized()


def test_requires_worker_group():
    with pytest.raises(RuntimeError, match="process group"):
        _mismatch(0, 1)


@pytest.mark.gpu
def test_nccl_real_devices():
    if not dist.is_nccl_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires NCCL and two GPUs")
    if any(torch.cuda.get_device_capability(rank)[0] < 8 for rank in range(2)):
        pytest.skip("requires two native BF16 devices")
    _verify(run_workers(2, _check, "cuda", backend="nccl"))
