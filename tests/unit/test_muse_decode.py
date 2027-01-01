import pytest
import torch

from engine.kernels.reference.muse_attention import muse_attention


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "n,t,window",
    [
        (1, 1, None),
        (256, 1, None),
        (2048, 1, 2048),
        (2049, 1, 2048),
        (2048, 2, 2048),
        (2049, 3, 2048),
    ],
)
def test_skip_only_fully_visible_rows(n, t, window, dtype):
    rng = torch.Generator().manual_seed(724)
    q = torch.randn(t, 4, 8, generator=rng, dtype=dtype)
    k, v = torch.randn(2, n, 2, 8, generator=rng, dtype=dtype)
    expected = muse_attention(q, k, v, start=n - t, window=window)
    actual = muse_attention(q, k, v, start=n - t, window=window, skip_visible_mask=True)
    assert torch.equal(expected, actual)
