"""Compare the candidate operators to the PyTorch path on identical inputs."""

import pytest
import torch

from engine.kernels.prefill import combined_gdn, offset_attention
from engine.kernels.reference import attention, gdn


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_prefill_kernels(device):
    if device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
    ):
        pytest.skip("requires sm89")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(4091)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device=device, dtype=dtype)

    for n in (1, 63, 64, 129):
        q, k, v = rand(n, 2, 32), rand(n, 2, 32), rand(n, 4, 64)
        args = q, k, v, -rand(n, 4).float().abs(), rand(n, 4).sigmoid(), rand(4, 32, 64).float()
        a, b = gdn.gdn_chunk(*args)
        c, d = combined_gdn(*args)
        torch.testing.assert_close(a, c, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b, d, rtol=1e-4, atol=1e-5)
    for n, prefix in [(1, 40), (7, 0), (32, 64), (128, 256), (17, 128)]:
        args = (
            rand(n, 8, 128),
            rand(n + prefix, 2, 128),
            rand(n + prefix, 2, 128),
            128**-0.5,
            prefix,
        )
        expected = attention.attention(*args)
        actual = offset_attention(*args)
        assert actual.shape == expected.shape
        diff = (expected.float() - actual.float()).norm() / expected.float().norm()
        assert diff < (1e-5 if device == "cpu" else 0.01)


def test_default_cpu_and_profile_guards(tiny_qwen3_8, monkeypatch):
    from engine.kernels import registry
    from engine.server.__main__ import load_serving_model

    model, _ = load_serving_model(tiny_qwen3_8, torch.float32, "cpu", "default")
    assert model.decode_graphs is None and not model.request_local
    assert set(model.K.chosen.values()) == {"reference"}
    with pytest.raises(ValueError, match="TOBOGGAN_PROFILE"):
        load_serving_model(tiny_qwen3_8, torch.float32, "cpu", "typo")
    with pytest.raises(ValueError, match="sm89 BF16"):
        load_serving_model(tiny_qwen3_8, torch.bfloat16, "cpu", "graphs")
    monkeypatch.setattr(registry, "detect_arch", lambda device: "sm89")
    with pytest.raises(ValueError, match="dimensions"):
        load_serving_model(tiny_qwen3_8, torch.bfloat16, "cpu", "accelerated")
    for arch in ("cpu", "sm80", "sm90"):
        k = registry.resolve(arch, prefer=(registry.FAST_PREFILL, "reference"))
        assert k.chosen["attention"] == k.chosen["gdn_chunk"] == "reference"
    k = registry.resolve("sm89", prefer=(registry.FAST_PREFILL, "reference"))
    assert k.chosen["attention"] == k.chosen["gdn_chunk"] == registry.FAST_PREFILL
