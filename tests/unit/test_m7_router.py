import math

import pytest
import torch

from engine.moe.router import Routes, route


def test_backbone_selection_and_separate_shared_path():
    x = torch.tensor([[1.0], [-1.0]], dtype=torch.bfloat16)
    gate = torch.linspace(-5, 5, 384).reshape(-1, 1)
    routes = route(x, gate, torch.zeros(384))
    assert routes.indices.tolist() == [list(range(383, 377, -1)), list(range(6))]
    assert routes.weights.dtype == torch.float32
    torch.testing.assert_close(routes.weights.sum(dim=1), torch.full((2,), 1.5))
    torch.testing.assert_close(routes.weights[0], routes.weights[1])


def test_bias_changes_selection_but_does_not_enter_mixture():
    gate = torch.tensor([[1.0], [2.0], [-1.0]])
    x = torch.ones(1, 1)
    bias = torch.tensor([0.0, 0.0, 4.0])
    adjusted = route(x, gate, bias, top_k=2, temperature=2)
    assert adjusted.indices.tolist() == [[2, 1]]
    scores = [math.sqrt(math.log1p(math.exp(v))) for v in (-0.5, 1.0)]
    torch.testing.assert_close(
        adjusted.weights, torch.tensor([[1.5 * s / sum(scores) for s in scores]])
    )
    single = route(x, gate, bias, top_k=1, temperature=2)
    assert single.weights.item() == pytest.approx(scores[0] * 1.5)


def test_tied_cutoff_and_zero_token_worker():
    gate = torch.zeros(8, 2)
    bias = torch.zeros(8)
    result = route(torch.ones(3, 2), gate, bias)
    assert torch.equal(
        result.indices, torch.full((3, 8), math.sqrt(math.log(2))).topk(6, dim=1).indices
    )
    torch.testing.assert_close(result.weights, torch.full((3, 6), 0.25))
    empty = route(torch.empty(0, 2), gate, bias)
    assert empty.weights.shape == empty.indices.shape == (0, 6)


def test_extreme_logits_and_underflow():
    gate = torch.tensor([[-1000.0], [-2000.0]])
    low = route(torch.ones(1, 1), gate, torch.zeros(2), top_k=2)
    assert low.weights.tolist() == [[0.0, 0.0]]
    high = route(-torch.ones(1, 1), gate, torch.zeros(2), top_k=2)
    assert high.weights.sum().item() == pytest.approx(1.5)


@pytest.mark.parametrize(
    "opts",
    [
        {"top_k": True},
        {"top_k": 0},
        {"top_k": 9},
        {"temperature": 0},
        {"route_scale": float("nan")},
    ],
)
def test_bad_config(opts):
    with pytest.raises(ValueError):
        route(torch.ones(1, 2), torch.zeros(8, 2), torch.zeros(8), **opts)


def test_invalid_inputs_and_assignments():
    x = torch.ones(1, 1)
    for bias in (
        torch.zeros(2, 1),
        torch.tensor([1.0, float("inf")]),
        torch.zeros(2, dtype=torch.long),
    ):
        with pytest.raises(ValueError):
            route(x, torch.ones(2, 1), bias, top_k=2)
    with pytest.raises(ValueError, match="logits"):
        route(x * float("nan"), torch.ones(2, 1), torch.zeros(2), top_k=2)
    for ids, weights in (
        ([0, 0], [1.0, 1.0]),
        ([0, -1], [1.0, 1.0]),
        ([2, 1], [1.0, 1.0]),
        ([0, 1], [1.0, -1.0]),
        ([0, 1], [1.0, float("nan")]),
    ):
        with pytest.raises(ValueError):
            Routes(torch.tensor([ids]), torch.tensor([weights])).validate(x, 2)
