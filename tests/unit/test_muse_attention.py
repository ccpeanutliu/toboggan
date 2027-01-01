"""M5-Muse-E：以 Transformers 5.27.0 自己的遮罩和 Muse eager attention 作對照。"""

from types import SimpleNamespace

import pytest
import torch
from transformers.masking_utils import (
    causal_mask_function,
    eager_mask,
    sliding_window_causal_mask_function,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import eager_attention_forward

from engine.kernels.reference.muse_attention import muse_attention


def _inputs(length, dtype=torch.float32):
    gen = torch.Generator().manual_seed(15)
    return tuple(torch.randn(length, heads, 8, generator=gen).to(dtype) for heads in (4, 2, 2))


def _hf(q, k, v, start, window):
    # 一律讓 HF 看到完整歷史，由 HF 決定哪些欄位仍可讀，避免兩邊同時裁錯。
    mask = eager_mask(
        batch_size=1,
        q_length=len(q),
        kv_length=len(k),
        q_offset=start,
        mask_function=causal_mask_function
        if window is None
        else sliding_window_causal_mask_function(window),
        dtype=q.dtype,
    )
    output, _ = eager_attention_forward(
        SimpleNamespace(num_key_value_groups=q.size(1) // k.size(1), training=False),
        *(x.transpose(0, 1)[None] for x in (q, k, v)),
        attention_mask=mask,
        scaling=q.size(-1) ** -0.5,
    )
    return output[0]


def _compare(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    # 分段計算改變了 GEMM 形狀，同時檢查整段與每個片段的相對誤差。
    error = (actual.float() - expected.float()).flatten(1).norm(dim=1)
    scale = expected.float().flatten(1).norm(dim=1)
    limit = 1e-5 if actual.dtype == torch.float32 else 1e-2
    assert (error / scale.clamp_min(1e-12)).max().item() < limit
    assert (error.norm() / scale.norm()).item() < limit


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [2047, 2048, 2049, 4097])
@pytest.mark.parametrize("window", [None, 2048])
def test_hf_boundary_chunk_and_decode(dtype, length, window):
    q, k, v = _inputs(length, dtype)
    for count in (7, 1):
        start = length - count
        expected = _hf(q[start:], k, v, start, window)
        whole = muse_attention(q[start:], k, v, start=start, window=window)
        _compare(whole, expected)
        if window is not None:
            first = max(0, start - window + 1)
            cropped = muse_attention(q[start:], k[first:], v[first:], start=start, window=window)
            _compare(cropped, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("window", [None, 2048])
def test_full_prefill_matches_split_with_cross_window_chunk(window, dtype):
    q, k, v = _inputs(4097, dtype)
    whole = muse_attention(q, k, v, start=0, window=window)
    chunks = []
    start = 0
    for stop in [251, 2046, 2052, 3821, 4096, 4097]:
        first = max(0, start + 1 - window) if window else 0
        part = muse_attention(
            q[start:stop], k[first:stop], v[first:stop], start=start, window=window
        )
        chunks.append(part)
        start = stop
    _compare(torch.cat(chunks), whole)
    for pos in (0, 255, 256, 2046, 2047, 2048, 4096):
        reference = _hf(q[pos : pos + 1], k[: pos + 1], v[: pos + 1], pos, window)
        _compare(whole[pos : pos + 1], reference)


def test_last_visible_key_future_and_evicted_key_are_distinct():
    # 分數全為 0，結果是可見值的平均。將第一格改為 2048，跨窗前應讀到 1。
    q = torch.zeros(3, 4, 8)
    k = torch.zeros(2049, 2, 8)
    v = torch.zeros_like(k)
    v[0] = 2048
    before = muse_attention(q, k, v, start=2046, window=2048)
    torch.testing.assert_close(before[1], torch.ones_like(before[1]))
    assert not before[2].count_nonzero()
    global_last = muse_attention(q, k, v, start=2046, window=None)[2]
    torch.testing.assert_close(global_last, torch.full_like(global_last, 2048 / 2049))
    v[-1] = 4096
    after = muse_attention(q, k, v, start=2046, window=2048)
    assert torch.equal(before[:2], after[:2])
    torch.testing.assert_close(after[2], torch.full_like(after[2], 2))


@pytest.mark.parametrize(
    "start,window", [(-1, None), (1.5, None), (False, None), (0, 0), (0, -1), (0, 1.5), (0, True)]
)
def test_rejects_invalid_coordinates(start, window):
    with pytest.raises(ValueError):
        muse_attention(*_inputs(2), start=start, window=window)


@pytest.mark.parametrize(
    "case", ["missing_global", "missing_local", "future", "gqa", "empty", "shape", "dtype", "half"]
)
def test_rejects_invalid_history_or_tensor_layout(case):
    q, k, v = _inputs(4)
    start, window = 0, None
    if case == "missing_global":
        start = 1
    elif case == "missing_local":
        start, window = 2048, 2048
        q = q[-1:]
    elif case == "future":
        q = q[:-1]
    elif case == "gqa":
        q = q[:, :3]
    elif case == "empty":
        q, k, v = _inputs(0)
    elif case == "shape":
        v = v[..., :-1]
    elif case == "dtype":
        k = k.bfloat16()
    elif case == "half":
        q, k, v = _inputs(4, torch.float16)
    with pytest.raises(ValueError):
        muse_attention(q, k, v, start=start, window=window)
