"""Contract and rejection cases for the offline speculative verifier."""

import pytest
import torch

from engine.core.speculative import generate_speculative
from engine.loader.safetensors import load_qwen3_8


@pytest.fixture(scope="module")
def model(tiny_qwen3_8):
    return load_qwen3_8(tiny_qwen3_8, torch.float32)[0]


class Draft:
    def __init__(self, guesses):
        self.guesses = guesses

    def propose(self, ids, hidden, max_tokens):
        return self.guesses


@pytest.mark.parametrize("bad", [[], [1, 2, 3, 4], [False], [-1], [1000000000], None])
def test_invalid_guess(model, bad):
    with pytest.raises(ValueError):
        generate_speculative(model, [1], max_tokens=3, proposer=Draft(bad), draft_length=3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"draft_length": True},
        {"draft_length": 1},
        {"proposer": Draft([])},
        {"block_size": 0},
        {"stop_ids": [False]},
        {"packed": 1},
    ],
)
def test_invalid_request(model, kwargs):
    with pytest.raises(ValueError):
        generate_speculative(model, [1], max_tokens=3, **kwargs)


def test_context_and_first_stop(model):
    with pytest.raises(ValueError, match="context"):
        generate_speculative(model, [1], max_tokens=model.cfg.max_position_embeddings)
    first = generate_speculative(model, [1], max_tokens=1)
    stopped = generate_speculative(
        model, [1], max_tokens=3, stop_ids=first.output_ids, proposer=Draft([]), draft_length=3
    )
    assert stopped.output_ids == first.output_ids
    assert stopped.finish_reason == "stop" and stopped.rounds == 0


@pytest.mark.parametrize("reject", [False, True])
def test_packed_target_calls(model, reject):
    prompt = [4, 5, 6]
    normal = generate_speculative(model, prompt, max_tokens=9)

    class Oracle:
        def propose(self, ids, hidden, max_tokens):
            i = len(ids) - len(prompt)
            out = normal.output_ids[i : i + max_tokens]
            if reject:
                out[-1] = (out[-1] + 1) % model.cfg.vocab_size
            return out

    check = generate_speculative(
        model, prompt, max_tokens=9, proposer=Oracle(), draft_length=3, packed=True
    )
    assert check.output_ids == normal.output_ids
    assert check.finish_reason == normal.finish_reason
    assert check.target_calls == 1 + check.rounds + check.replayed
    if reject:
        assert check.replayed > 0
    else:
        assert check.target_calls == 3 and normal.target_calls == 9
