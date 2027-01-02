import math

import pytest
import torch
import torch.nn.functional as F

from engine.moe.reference import ExpertBank, moe_reference
from engine.moe.router import Routes, route


def scalar(gate, down, up):
    return ExpertBank(
        *(torch.tensor(t, dtype=torch.float32).reshape(-1, 1, 1) for t in (gate, down, up))
    )


def test_asymmetric_limit_and_shared_expert_not_weighted():
    experts = scalar([20, -20, 7], [2, 3, 1000], [-20, 20, 3])
    shared = scalar([1], [8], [2])
    routes = Routes(torch.tensor([[1, 0]]), torch.tensor([[0.25, 0.5]]))
    actual = moe_reference(torch.ones(1, 1), routes, experts, shared)

    def silu(v):
        return v / (1 + math.exp(-v))

    expected = 3 * 0.25 * silu(-20) * 10 + 2 * 0.5 * silu(10) * -10 + 8 * silu(1) * 2
    assert actual.item() == pytest.approx(expected, abs=1e-5)


def test_rounding_between_weighting_and_output_projection():
    x = torch.tensor([[1.0]], dtype=torch.bfloat16)
    experts = ExpertBank(*(torch.tensor([[[v]]], dtype=x.dtype) for v in (2.0, 7.0, 9.0)))
    shared = ExpertBank(*(torch.zeros_like(x)[None] for _ in range(3)))
    routes = Routes(torch.tensor([[0]]), torch.tensor([[0.31]]))
    mid = F.silu(torch.tensor(2.0)) * 9
    before = ((mid * 0.31).bfloat16() * 7).bfloat16()
    after = ((mid.bfloat16() * 7).float() * 0.31).bfloat16()
    assert before != after
    assert moe_reference(x, routes, experts, shared).item() == before.item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_all_experts_masked_dense_oracle_and_slot_permutation(dtype):
    gen = torch.Generator().manual_seed(6)

    def bank(e):
        return ExpertBank(
            *(
                torch.randn(e, i, j, dtype=dtype, generator=gen)
                for i, j in [(16, 8), (8, 16), (16, 8)]
            )
        )

    x = torch.randn(5, 8, dtype=dtype, generator=gen)
    gate = torch.randn(8, 8, generator=gen)
    routes = route(x, gate, torch.zeros(8))
    experts, shared = bank(8), bank(1)
    results = moe_reference(x, routes, experts, shared)
    dense_weights = torch.zeros(5, 8).scatter_(1, routes.indices, routes.weights)
    expected = torch.zeros(5, 8)
    for bank_id, bank in enumerate((experts, shared)):
        for i in range(len(bank)):
            gate = (x @ bank.w1[i].T).float().clamp_max(10)
            up = (x @ bank.w3[i].T).float().clamp(-10, 10)
            mid = gate * torch.sigmoid(gate) * up
            if bank_id == 0:
                mid *= dense_weights[:, i, None]
            expected += mid.to(dtype) @ bank.w2[i].T
    torch.testing.assert_close(results, expected.to(dtype), atol=1e-5, rtol=1e-5)
    reverse = Routes(routes.indices.flip(1), routes.weights.flip(1))
    assert torch.equal(moe_reference(x, reverse, experts, shared), results)


def test_shared_layout_and_zero_tokens():
    x = torch.empty(0, 1)
    routes = Routes(torch.empty(0, 1, dtype=torch.long), torch.empty(0, 1))
    experts = scalar([1, 2], [1, 2], [1, 2])
    shared = scalar([1], [2], [3])
    assert moe_reference(x, routes, experts, shared).shape == (0, 1)
    with pytest.raises(ValueError, match="shared"):
        moe_reference(x, routes, experts, experts)
    with pytest.raises(ValueError, match="layout"):
        moe_reference(x, routes, ExpertBank(experts.w1, shared.w2, experts.w3), shared)
    with pytest.raises(ValueError, match="limit"):
        moe_reference(x, routes, experts, shared, limit=float("inf"))
