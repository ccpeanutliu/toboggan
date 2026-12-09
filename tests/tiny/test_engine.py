"""M1 的 tiny-config 驗收：engine 對 HF reference，fp32 每層相對誤差 < 1e-5，greedy 完全一致。"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM

from engine.cache.contiguous import SequenceCache
from engine.core.greedy import greedy
from engine.core.sequence import Batch
from engine.loader.safetensors import load_qwen3_8
from tests.support.tiny import save_tiny

TOL_FP32 = 1e-5


def rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.fixture(scope="module")
def tiny_tied(tmp_path_factory):
    return save_tiny("qwen3_8", tmp_path_factory.mktemp("tiny-tied"), seed=1, tie=True)


def _hf(path, dtype=torch.float32):
    return AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, local_files_only=True, use_kernels=False
    ).eval()


@pytest.mark.parametrize("variant", ["untied", "tied"])
@pytest.mark.parametrize("T", [1, 3, 64, 200])
def test_every_layer_matches_hf_in_fp32(variant, T, request):
    path = request.getfixturevalue("tiny_qwen3_8" if variant == "untied" else "tiny_tied")
    model, _ = load_qwen3_8(path, torch.float32)
    hf = _hf(path)
    ids = torch.randint(0, 500, (T,), generator=torch.Generator().manual_seed(T))

    outputs = {}
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out, i=i: outputs.__setitem__(i, out))
        for i, layer in enumerate(model.layers)
    ]
    with torch.inference_mode():
        final = model.forward(
            Batch.single(ids, 0, True), SequenceCache.for_model(model, T), all_positions=True
        )
        ref = hf(input_ids=ids[None], output_hidden_states=True, use_cache=False)
    for h in hooks:
        h.remove()
    # HF 的 hidden_states[i + 1] 是第 i 層的輸出，最後一個換成了 final norm 之後的值
    for i in range(len(model.layers) - 1):
        assert rel(outputs[i], ref.hidden_states[i + 1][0]) < TOL_FP32, f"layer {i}"
    assert rel(final, ref.hidden_states[-1][0]) < TOL_FP32
    assert rel(model.logits(final), ref.logits[0]) < TOL_FP32


@pytest.mark.parametrize("prompt_len", [5, 130])
def test_greedy_matches_hf_generate(tiny_qwen3_8, prompt_len):
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    hf = _hf(tiny_qwen3_8)
    ids = torch.randint(0, 500, (prompt_len,), generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        ref = hf.generate(
            input_ids=ids[None],
            attention_mask=torch.ones(1, prompt_len, dtype=torch.long),
            do_sample=False,
            max_new_tokens=40,
            eos_token_id=None,
        )[0, prompt_len:].tolist()
    assert greedy(model, ids.tolist(), 40, stop_at_eos=False) == ref


def test_cache_path_equals_one_full_forward(tiny_qwen3_8):
    """分段 prefill 加逐 token decode 的結果，要等於整段一次 forward（GDN state 與 KV cache 的接續正確）。"""
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    ids = torch.randint(0, 500, (90,), generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        whole = model.forward(
            Batch.single(ids, 0, True), SequenceCache.for_model(model, 90), all_positions=True
        )
        cache = SequenceCache.for_model(model, 90)
        parts = [
            model.forward(Batch.single(ids[:70], 0, True), cache, all_positions=True),
            model.forward(Batch.single(ids[70:80], 70, True), cache, all_positions=True),
        ]
        for pos in range(80, 90):
            parts.append(model.forward(Batch.single(ids[pos : pos + 1], pos, False), cache))
    assert rel(torch.cat(parts), whole) < TOL_FP32
    assert cache.num_tokens == 90


def test_cache_cannot_rewind(tiny_qwen3_8):
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    cache = SequenceCache.for_model(model, 10)
    model.forward(Batch.single([1, 2, 3], 0, True), cache)
    with pytest.raises(ValueError, match="位置"):
        model.forward(Batch.single([4], 1, False), cache)
    with pytest.raises(ValueError, match="cache 有 1 條"):
        two = Batch.single([1, 2], 0, True)
        two.cu_seqlens = torch.tensor([0, 1, 2], dtype=torch.int32)
        model.forward(two, SequenceCache.for_model(model, 4))


def test_bf16_stays_close_to_hf(tiny_qwen3_8):
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.bfloat16)
    hf = _hf(tiny_qwen3_8, torch.bfloat16)
    ids = torch.randint(0, 500, (100,), generator=torch.Generator().manual_seed(5))
    with torch.inference_mode():
        mine = model.forward(
            Batch.single(ids, 0, True), SequenceCache.for_model(model, 100), all_positions=True
        )
        ref = hf(input_ids=ids[None], output_hidden_states=True, use_cache=False)
    assert mine.dtype == torch.bfloat16
    assert rel(mine, ref.hidden_states[-1][0]) < 1e-2
