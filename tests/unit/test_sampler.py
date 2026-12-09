"""Sampler 與 SamplingParams：每個步驟對照 vLLM 的語意手算。"""

from __future__ import annotations

import math

import pytest
import torch

from engine.core.sampler import Sampler, apply_min_p, apply_penalties, apply_top_k_top_p
from engine.core.sequence import SamplingParams, Sequence

NEG = -math.inf


def test_params_validation():
    for bad in (
        {"temperature": -0.1},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_k": -2},
        {"min_p": 1.5},
        {"presence_penalty": 3},
        {"repetition_penalty": 0},
        {"max_tokens": 0},
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            SamplingParams(**bad)
    assert SamplingParams(temperature=0).greedy and not SamplingParams().greedy
    # 照 vLLM：0 < temperature < 0.01 調成 0.01，不是 greedy；seed=-1 等於沒有 seed
    p = SamplingParams(temperature=1e-6)
    assert p.temperature == 0.01 and not p.greedy
    assert SamplingParams(seed=-1).seed is None
    assert SamplingParams(stop_token_ids=[1, 2]).stop_token_ids == (1, 2)


def test_penalties():
    s = Sequence([1, 2], SamplingParams(repetition_penalty=2.0, presence_penalty=0.5))
    s.output_ids = [2, 3, 3]
    x = torch.tensor([1.0, 4.0, -4.0, 2.0, 6.0])
    out = apply_penalties(x.clone(), s)
    # repetition：1、2、3 出現過（prompt 或 output），正的除以 2、負的乘以 2；presence：2、3 在 output 裡，減 0.5
    assert out.tolist() == [1.0, 2.0, -8.5, 0.5, 6.0]


def test_min_p_top_k_top_p():
    x = torch.log(torch.tensor([0.5, 0.25, 0.15, 0.1]))
    assert torch.isinf(apply_min_p(x, 0.32)).tolist() == [False, False, True, True]  # < 0.5 * 0.32
    assert torch.isinf(apply_top_k_top_p(x, 2, 1.0)).tolist() == [False, False, True, True]
    # top_p=0.7：從小的累加，<= 0.3 的拿掉（0.1、0.1+0.15=0.25），0.5 那個留下
    assert torch.isinf(apply_top_k_top_p(x, 0, 0.7)).tolist() == [False, False, True, True]
    # 至少留一個
    assert torch.isinf(apply_top_k_top_p(x, 0, 1e-6)).tolist() == [False, True, True, True]
    assert torch.equal(apply_top_k_top_p(x, 0, 1.0), x)
    assert torch.equal(apply_top_k_top_p(x, 4, 1.0), x)  # top_k >= vocab 等於不限制


def test_greedy_and_top_k_one_are_argmax():
    torch.manual_seed(0)
    logits = torch.randn(5, 100)
    seqs = [Sequence([1], SamplingParams(temperature=0)) for _ in range(5)]
    assert Sampler(seed=0)(logits, seqs) == logits.argmax(-1).tolist()
    seqs = [Sequence([1], SamplingParams(top_k=1)) for _ in range(5)]
    assert Sampler(seed=0)(logits, seqs) == logits.argmax(-1).tolist()


def test_sampling_follows_the_distribution():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = probs.log()
    seq = Sequence([1], SamplingParams(temperature=1.0))
    sampler = Sampler(seed=1)
    n = 20000
    counts = torch.bincount(
        torch.tensor([sampler.sample_one(logits, seq) for _ in range(n)]), minlength=4
    )
    freq = counts / n
    assert (freq - probs).abs().max() < 0.015
    # temperature 0.5：機率變成 p^2 再正規化
    seq = Sequence([1], SamplingParams(temperature=0.5))
    counts = torch.bincount(
        torch.tensor([sampler.sample_one(logits, seq) for _ in range(n)]), minlength=4
    )
    expect = probs**2 / (probs**2).sum()
    assert (counts / n - expect).abs().max() < 0.015


def test_seeded_requests_do_not_depend_on_the_batch():
    torch.manual_seed(0)
    logits = torch.randn(3, 50)

    def seeded():
        s = Sequence([1], SamplingParams(seed=123))
        s.generator = torch.Generator().manual_seed(123)
        return s

    alone = [Sampler(seed=5).sample_one(logits[1], (s := seeded())) for _ in range(1)]
    alone += [Sampler(seed=5).sample_one(logits[1], s) for _ in range(5)]
    s = seeded()
    other = Sequence([1])
    mixed = []
    for _ in range(6):
        mixed.append(Sampler(seed=99)(logits, [other, s, other])[1])
    assert mixed == alone
