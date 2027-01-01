"""WSL BF16 回歸。整段、無前綴的原始混批是唯一基準，不能改用分段結果。"""

import pytest
import torch

from tools.m6 import replay

pytestmark = pytest.mark.gpu

FAILED = {
    "batch": ("tool-1", "original", "other-scope", "repeat"),
    "rag": ("rag-0",),
}


@pytest.fixture(scope="module")
def qwen():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires CUDA with native BF16")
    model = replay._model("qwen3_8", "cuda")
    assert model.dtype == torch.bfloat16
    return model


def _request(engine, case):
    seq = engine.add_request(list(case.prompt_ids), replay.PARAMS)
    seq.prefix_scope = case.scope
    while engine.has_unfinished():
        engine.step()
        assert engine.last_step_ran and seq.error is None
    return seq


@pytest.mark.parametrize("interval", [64, 128, 256])
@pytest.mark.parametrize("label", ["batch", "rag"])
def test_qwen_cuda_prefix_matches_whole_prompt(qwen, label, interval):
    trace = replay.traces()[label]
    reference = replay._measure(qwen, trace, "off", interval)
    expected = {r["name"]: r for r in reference["requests"]}
    assert len(expected) == 8 and reference["prefix_stats"]["lookups"] == 0
    assert all(
        len(r["output_ids"]) == 8 and r["finish_reason"] == "length" for r in expected.values()
    )

    # 先保留原始到達順序。isolated 每筆 scope 都不同。
    isolated = replay._measure(qwen, trace, "isolated", interval)
    assert isolated["prefix_stats"]["hits"] == 0
    warm = replay._measure(qwen, trace, "warm", interval)
    for mode, result in (("isolated", isolated), ("warm", warm)):
        diffs = replay._differences(result["requests"], reference["requests"])
        assert not diffs, (mode, diffs)

    # 再逐題預熱，包括批內原先沒有相同 scope 的題。保留整批頁池，
    # 否則單筆預留新頁時可能先淘汰剛存的前綴。
    cases = {case.name: case for _, case in trace}
    engine = replay._engine(qwen, trace, "warm", interval)
    for name in FAILED[label]:
        case = cases[name]
        hit = len(case.prompt_ids) if len(case.prompt_ids) > interval else 0
        first = _request(engine, case)
        second = _request(engine, case)
        assert first.prefix_hit_tokens == 0
        assert second.prefix_hit_tokens == hit, name
        for seq in (first, second):
            assert seq.output_ids == expected[name]["output_ids"], name
            assert seq.finish_reason == expected[name]["finish_reason"], name
        engine.cache.prefix.clear()
        engine.cache.check_idle()
    # 256 大於 Batch 所有題目。不能為了命中而延長或替換那些輸入。
    if label == "batch" and interval == 256:
        assert warm["prefix_stats"]["hits"] == 0
    else:
        assert warm["prefix_stats"]["hits"] > 0
