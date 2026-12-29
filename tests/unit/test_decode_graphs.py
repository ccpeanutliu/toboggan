"""M4-D 不需要 GPU 的選用規則和暫存狀態檢查。"""

from types import SimpleNamespace

import pytest
import torch

from engine.cache.view import GdnState
from engine.loader.safetensors import load_qwen3_8
from engine.models.decode_graphs import DecodeGraphs, _Block


@pytest.mark.parametrize("sizes", [(), (1,), (9,), (2, 2), (2, 3, 4)])
def test_invalid_capture_sizes(sizes):
    with pytest.raises(ValueError, match="批次大小"):
        DecodeGraphs(sizes)


def test_opt_in_only(tiny_qwen3_8):
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=True)
    assert model.decode_graphs is None
    with pytest.raises(ValueError, match="sm89"):
        load_qwen3_8(tiny_qwen3_8, torch.bfloat16, request_local=True, decode_graphs=(2,))


def test_replay_uses_current_slots_and_only_writes_back_after_success():
    def state(n):
        return GdnState(torch.tensor([n]), torch.tensor([100 + n]))

    block = _Block.__new__(_Block)
    block.input = torch.zeros(2)
    block.output = torch.zeros(2)
    block.states = {(7, i): state(0) for i in range(2)}

    def step():
        for i, buf in enumerate(block.states.values()):
            buf.conv.add_(i + 1)
            buf.recurrent.add_(buf.conv)
            block.output[i] = block.input[i] + buf.recurrent[0]

    block.graph = SimpleNamespace(replay=step)
    a, b = state(4), state(8)
    live = [a, b]
    cache = SimpleNamespace(gdn_state=lambda layer, i: live[i])
    assert block.replay(torch.tensor([1.0, 2.0]), cache).tolist() == [110.0, 120.0]
    live[:] = [b, state(0)]
    assert block.replay(torch.tensor([2.0, 1.0]), cache).tolist() == [131.0, 103.0]
    assert [a.conv.item(), b.conv.item()] == [5, 11]

    def fail():
        step()
        raise RuntimeError("replay failed")

    block.graph.replay = fail
    with pytest.raises(RuntimeError, match="replay failed"):
        block.replay(torch.ones(2), cache)
    assert [v.recurrent.item() for v in live] == [129, 102]
