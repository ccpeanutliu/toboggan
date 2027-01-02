"""M7-G: replicated inputs, private slices and one bias per output."""

import pytest
import torch
import torch.nn.functional as F

from engine.parallel.linear import LinearShard, simulate_linear
from engine.parallel.workers import run_workers


def _data(dtype=torch.float32):
    gen = torch.Generator().manual_seed(161)
    x = torch.randn(3, 2, 12, generator=gen, dtype=dtype)
    weight = torch.randn(12, 8, generator=gen, dtype=dtype).T
    bias = torch.arange(8, dtype=dtype) + 1
    return x, weight, bias


def _worker(rank, size):
    x, weight, bias = _data()
    errors = []
    for layout in ("column", "row"):
        for b in (bias, None):
            shard = LinearShard.from_full(weight, b, layout, rank, size)
            expected = F.linear(x, weight, b)
            got = shard.distributed(x)
            torch.testing.assert_close(got, expected)
            errors.append(float((expected - got).abs().max()))
    return errors


@pytest.mark.parametrize("size", [1, 2, 4])
def test_real_gloo_reconstruction(size):
    errors = run_workers(size, _worker)
    assert len(errors) == size
    assert all(len(r) == 4 and max(r) < 1e-5 for r in errors)


@pytest.mark.parametrize("layout", ["column", "row"])
@pytest.mark.parametrize("size", [1, 2, 4])
def test_local_reconstruction(size, layout):
    x, w, b = _data(torch.float64)
    torch.testing.assert_close(simulate_linear(x, w, b, layout, size), F.linear(x, w, b))
    torch.testing.assert_close(simulate_linear(x, w, None, layout, size), F.linear(x, w))
    part = LinearShard.from_full(w, b, layout, size - 1, size)
    assert part.weight.is_contiguous() and part.weight.numel() == w.numel() // size
    assert part.weight.untyped_storage().nbytes() == w.nbytes // size
    initial = part.partial(x)
    w.zero_()
    b.zero_()
    assert torch.equal(initial, part.partial(x))
    with pytest.raises(ValueError, match="process group"):
        part.distributed(x)


def test_incompatible_shapes():
    x, w, b = _data()
    with pytest.raises(ValueError, match="divisible"):
        LinearShard.from_full(w[:7], None, "column", 0, 2)
    with pytest.raises(ValueError, match="divisible"):
        LinearShard.from_full(w[:, :10], None, "row", 0, 4)
    with pytest.raises(ValueError, match="bias"):
        LinearShard.from_full(w, b.double(), "column", 0, 2)
    with pytest.raises(ValueError, match="layout"):
        LinearShard.from_full(w, b, "tile", 0, 1)
    with pytest.raises(ValueError, match="rank"):
        LinearShard.from_full(w, b, "row", 2, 2)
    with pytest.raises(ValueError, match="rank"):
        simulate_linear(x, w, b, "row", False)
    with pytest.raises(ValueError, match="width"):
        simulate_linear(x[..., :11], w, b, "row", 2)
