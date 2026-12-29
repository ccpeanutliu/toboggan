"""M4-D 對照未重播的逐請求路徑。每步比對 token、KV、卷積和遞迴狀態。"""

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("hf_conv", [False, True])
@pytest.mark.parametrize("shared_state", [False, True])
def test_replay_matches_every_step_with_slot_reuse_and_fallback(
    tiny_qwen3_8, hf_conv, shared_state
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("需要 sm89")
    config = EngineConfig(
        num_kv_blocks=64, block_size=4, scheduler=SchedulerConfig(max_num_seqs=4, max_model_len=64)
    )

    def make(sizes):
        model, _ = load_qwen3_8(
            tiny_qwen3_8,
            torch.bfloat16,
            "cuda",
            request_local=True,
            hf_conv=hf_conv,
            decode_graphs=sizes,
            share_graph_state=bool(sizes) and shared_state,
        )
        return LLMEngine(model, config)

    base, fast = make(()), make((2, 4))
    graphs = fast.model.decode_graphs

    def add(ids, n):
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=n)
        return [e.add_request(ids, params) for e in (base, fast)]

    pairs = [add([1], 7), add([9, 8, 7], 6), add([11] * 5, 3), add([12] * 12, 2)]

    def tick():
        before = graphs.replays
        for e in (base, fast):
            e.step()
            assert e.last_step_ran
        for left, right in pairs:
            assert left.error is right.error is None
            assert (left.output_ids, left.state_slot, left.finish_reason) == (
                right.output_ids,
                right.state_slot,
                right.finish_reason,
            )
        for field in ("conv", "recurrent", "k", "v"):
            a, b = getattr(base.cache, field), getattr(fast.cache, field)
            assert a.keys() == b.keys()
            for key in a:
                assert torch.equal(a[key], b[key]), (field, key)
        return graphs.replays - before

    assert tick() == 0  # prefill 不建圖
    assert tick() == 1  # 4
    groups = [b for b in graphs.plans[4] if hasattr(b, "states")]
    assert len(groups) == 2
    for a, b in zip(groups[0].states.values(), groups[1].states.values(), strict=True):
        assert (a is b) == shared_state
    assert tick() == 0  # 3 筆回退
    assert tick() == 1  # 2
    pairs.extend([add([101, 23], 4), add([41] * 10, 4)])
    while fast.has_unfinished():
        tick()
    assert set(graphs.plans) == {2, 4} and graphs.replays >= 4
    for e in (base, fast):
        e.cache.check_idle()
    # 新一輪換掉整個分頁池，圖不得繼續寫到上一次的 cache。
    old = fast.cache
    saved = {i: s.clone() for i, s in old.recurrent.items()}
    base, fast = LLMEngine(base.model, config), LLMEngine(fast.model, config)
    pairs = [add([17] * 4, 3), add([101] * 32, 3)]
    assert [tick(), tick(), tick()] == [0, 1, 1]
    assert all(torch.equal(saved[i], s) for i, s in old.recurrent.items())
    fast.cache.check_idle()
    first = fast.model.layers[0].input_layernorm
    first.weight = torch.nn.Parameter(first.weight.detach().clone(), requires_grad=False)
    seqs = fast.generate([[1], [2]], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
    assert all("權重已更換" in str(s.error) for s in seqs)
    fast.cache.check_idle()
