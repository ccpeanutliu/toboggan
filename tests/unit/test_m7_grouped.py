import pytest
import torch

from engine.moe.grouped import moe_grouped
from engine.moe.reference import moe_reference
from engine.moe.router import Routes
from tools.m7 import moe_bench


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("count", [0, 1, 9, 17])
def test_shuffled_and_uneven_assignments_match_dense_oracle(dtype, count):
    x, experts, shared, cases = moe_bench._fixture(count, "cpu", dtype)
    ids = torch.tensor([[5, 3, 7]], dtype=torch.long).expand(count, 3)
    cases["holes"] = Routes(ids, torch.full((count, 3), 0.5))
    cases["one"] = Routes(ids[:, :1], torch.ones(count, 1))
    for routes in cases.values():
        oracle = moe_reference(x, routes, experts, shared)
        result = moe_grouped(x, routes, experts, shared)
        torch.testing.assert_close(result, oracle)


def test_benchmark_counts_only_real_assignments():
    report = moe_bench.run(tokens=32, repeats=2)
    assert report["passed"]
    for case in report["cases"].values():
        assert case["assignments"] == sum(case["counts"]) == 64
        assert case["unused_rows"] == case["padded_rows"] - 64
        assert len(case["milliseconds"]["grouped"]) == 2
        assert case["speedup"] > 0
    assert report["cases"]["skew"]["unused_rows"] > 0


def test_incorrect_results_suppress_performance(monkeypatch):
    monkeypatch.setattr(moe_bench, "moe_grouped", lambda x, *args: x + 100)
    report = moe_bench.run(tokens=16, repeats=1)
    assert not report["passed"]
    assert all(case["speedup"] is None for case in report["cases"].values())


@pytest.mark.parametrize("options", [{"device": "missing"}, {"tokens": 0}, {"repeats": 0}])
def test_invalid_benchmark_limits(options):
    with pytest.raises(ValueError):
        moe_bench.run(**options)
