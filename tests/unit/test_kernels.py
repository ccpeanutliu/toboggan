"""Reference kernel 對 HF transformers 的原始實作，以及 kernel registry 的規則。"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

from engine.kernels import registry
from engine.kernels.reference import attention, gdn, mlp, norm, rope

torch.manual_seed(0)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_matches_hf(dtype):
    x = torch.randn(7, 3, 32).to(dtype)
    m = hf.Qwen3_5RMSNorm(32, eps=1e-6).to(dtype)
    with torch.no_grad():
        m.weight.normal_(0, 0.1)
    assert torch.equal(norm.rms_norm(x, m.weight, 1e-6), m(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_gated_matches_hf(dtype):
    x, gate = torch.randn(9, 16).to(dtype), torch.randn(9, 16).to(dtype)
    m = hf.Qwen3_5RMSNormGated(16, eps=1e-6).to(dtype)
    with torch.no_grad():
        m.weight.normal_(1, 0.1)
    assert torch.equal(norm.rms_norm_gated(x, gate, m.weight, 1e-6), m(x, gate))


def _hf_rope(cfg_dict, positions, dtype):
    from transformers.models.qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(**cfg_dict)
    emb = hf.Qwen3_5TextRotaryEmbedding(config)
    x = torch.zeros(1, dtype=dtype)
    # 純文字輸入：T、H、W 三組 position id 相同
    return emb(x, positions[None, None].expand(3, 1, -1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_matches_hf_interleaved_mrope_for_text(dtype):
    cfg = {
        "head_dim": 256,
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
    }
    positions = torch.tensor([0, 1, 2, 77, 4095, 100_000])
    cos_hf, sin_hf = _hf_rope(cfg, positions, dtype)
    inv = rope.inv_freq(256, 0.25, 10_000_000)
    cos, sin = rope.rope_cos_sin(positions, inv, dtype)
    assert torch.equal(cos, cos_hf[0]) and torch.equal(sin, sin_hf[0])

    q, k = torch.randn(6, 8, 256).to(dtype), torch.randn(6, 2, 256).to(dtype)
    q_hf, k_hf = hf.apply_rotary_pos_emb(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos_hf, sin_hf
    )
    q2, k2 = rope.apply_rope(q, k, cos, sin)
    assert torch.equal(q2, q_hf[0].transpose(0, 1))
    assert torch.equal(k2, k_hf[0].transpose(0, 1))


def test_attention_prefill_and_offset_queries_agree():
    T, H, KV, D = 37, 6, 2, 16
    q, k, v = torch.randn(T, H, D), torch.randn(T, KV, D), torch.randn(T, KV, D)
    full = attention.attention(q, k, v, D**-0.5, 0)
    # eager 版本當對照
    kr, vr = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
    scores = torch.einsum("qhd,khd->hqk", q, kr) * D**-0.5
    scores = scores.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    eager = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vr)
    assert rel(full, eager) < 1e-6
    # 接在 cache 後面的多個 query、單一 query，都要等於整段算出來的對應位置
    for start, n in ((20, 17), (36, 1), (10, 5)):
        part = attention.attention(
            q[start : start + n], k[: start + n], v[: start + n], D**-0.5, start
        )
        assert rel(part, full[start : start + n]) < 1e-6
    with pytest.raises(ValueError):
        attention.attention(q[:3], k[:5], v[:5], D**-0.5, 0)


def _conv_weight(C, K):
    return torch.randn(C, K) * 0.3


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_causal_conv1d_matches_hf(dtype):
    C, K, T = 24, 4, 11
    x, w = torch.randn(T, C).to(dtype), _conv_weight(C, K).to(dtype)
    out, state = gdn.causal_conv1d(x, w, torch.zeros(C, K - 1, dtype=dtype))
    ref = hf.causal_conv1d_fn(x.t()[None], w, None, activation="silu")[0].t()
    if dtype == torch.bfloat16:
        # bf16 下和 HF 的 F.conv1d 逐位元相同（CPU）；fp32 只差累加順序
        assert torch.equal(out, ref)
    else:
        assert rel(out, ref) < 1e-6
    assert torch.equal(state, x[-(K - 1) :].t())


def test_causal_conv1d_state_continues_across_calls():
    C, K = 12, 4
    x, w = torch.randn(20, C), _conv_weight(C, K)
    whole, _ = gdn.causal_conv1d(x, w, torch.zeros(C, K - 1))
    state = torch.zeros(C, K - 1)
    pieces = []
    for lo, hi in ((0, 2), (2, 3), (3, 13), (13, 20)):  # 包含比 K-1 短的片段
        out, state = gdn.causal_conv1d(x[lo:hi], w, state)
        pieces.append(out)
    assert rel(torch.cat(pieces), whole) < 1e-6
    # decode 一步：和 HF 的 causal_conv1d_update 相同
    hf_state = state.clone()[None]
    nxt = torch.randn(1, C)
    out, new_state = gdn.causal_conv1d(nxt, w, state)
    ref = hf.causal_conv1d_update(nxt.t()[None], hf_state, w, None, activation="silu")[0].t()
    assert rel(out, ref) < 1e-6
    assert torch.equal(new_state, hf_state[0])


def _gdn_inputs(T, Hk=2, Hv=6, Dk=8, Dv=8):
    q, k = torch.randn(T, Hk, Dk), torch.randn(T, Hk, Dk)
    v = torch.randn(T, Hv, Dv)
    g = -F.softplus(torch.randn(T, Hv))  # decay 在 log 空間，<= 0
    beta = torch.rand(T, Hv)
    return q, k, v, g, beta


@pytest.mark.parametrize("T", [1, 5, 64, 150])
def test_gdn_chunk_matches_hf(T):
    q, k, v, g, beta = _gdn_inputs(T)
    s0 = torch.randn(6, 8, 8) * 0.1
    out, state = gdn.gdn_chunk(q, k, v, g, beta, s0)
    ref, ref_state = hf.torch_chunk_gated_delta_rule(
        q[None],
        k[None],
        v[None],
        g[None],
        beta[None],
        initial_state=s0[None],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.equal(out, ref[0])
    assert torch.equal(state, ref_state[0])


def test_gdn_decode_step_matches_hf_and_chunk():
    q, k, v, g, beta = _gdn_inputs(70)
    chunk_out, chunk_state = gdn.gdn_chunk(q, k, v, g, beta, None)
    state = torch.zeros(6, 8, 8)
    outs = []
    for t in range(70):
        sl = slice(t, t + 1)
        out, new_state = gdn.gdn_decode_step(q[sl], k[sl], v[sl], g[sl], beta[sl], state)
        ref, ref_state = hf.torch_recurrent_gated_delta_rule(
            q[None, sl],
            k[None, sl],
            v[None, sl],
            g[None, sl],
            beta[None, sl],
            initial_state=state[None],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert torch.equal(out, ref[0]) and torch.equal(new_state, ref_state[0])
        outs.append(out)
        state = new_state
    # 兩種算法數學上相同，fp32 下只差累加順序
    assert rel(torch.cat(outs), chunk_out) < 1e-5
    assert rel(state, chunk_state) < 1e-5


def test_silu_and_mul():
    a, b = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.equal(mlp.silu_and_mul(a, b), F.silu(a) * b)


def test_every_op_has_a_reference_and_resolves_on_cpu():
    ops = registry.registered()
    assert {"attention", "gdn_chunk", "gdn_decode_step", "causal_conv1d", "rms_norm"} <= set(ops)
    K = registry.resolve("cpu")
    assert set(K.chosen.values()) == {"reference"}
    assert registry.detect_arch("cpu") == "cpu"


def test_registry_rules(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.setattr(registry, "_load_builtin", lambda: None)
    with pytest.raises(registry.KernelError):
        registry.register("op", impl="reference", arch={"sm90"})
    with pytest.raises(registry.KernelError, match="宣告"):
        registry.register("op", impl="triton")

    @registry.register("op", impl="triton", arch={"sm90"})
    def fast():
        return "triton"

    with pytest.raises(registry.KernelError, match="沒有 reference"):
        registry.resolve("sm90")

    @registry.register("op")
    def ref():
        return "reference"

    assert registry.resolve("sm90").op() == "triton"
    assert registry.resolve("sm80").op() == "reference"  # triton 版沒有宣告 sm80
    assert registry.resolve("sm90", prefer=("reference",)).op() == "reference"
    with pytest.raises(registry.KernelError, match="重複"):
        registry.register("op")(ref)


def test_rms_norm_acceleration_is_opt_in(monkeypatch):
    def unexpected(_):
        pytest.fail("不應在預設路徑或未支援的硬體檢查 Triton")

    prefer = (registry.TRITON_RMS_NORM, "reference")
    monkeypatch.setattr(registry, "find_spec", unexpected)
    for arch in ("cpu", "mps", "sm80", "sm89", "sm90"):
        assert registry.resolve(arch).rms_norm is norm.rms_norm
        if arch != "sm89":
            assert registry.resolve(arch, prefer).rms_norm is norm.rms_norm
    monkeypatch.setattr(registry, "find_spec", lambda _: None)
    assert registry.resolve("sm89", prefer).rms_norm is norm.rms_norm
