"""按請求固定運算列數。用真的 tiny 模型和有列數差異的替身，避免只驗證 argmax。"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.greedy import greedy
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.loader.safetensors import load_qwen3_8
from engine.models.layers.request_ops import RequestOps


def test_split_at_token_boundaries_and_keep_heads_together():
    def norm(x, w, eps):
        return x + x.shape[0]

    def gated(x, g, w, eps):
        return x + g * x.shape[0]

    ops = RequestOps(SimpleNamespace(rms_norm=norm, rms_norm_gated=gated), (1, 3, 2))
    x = torch.arange(12).reshape(6, 2)
    rows = torch.tensor([1, 3, 3, 3, 2, 2])
    assert torch.equal(ops.rms_norm(x, None, 0), x + rows[:, None])
    assert torch.equal(ops.rms_norm(x[:, :, None], None, 0), (x + rows[:, None])[:, :, None])
    y = x.flatten()[:, None]
    g = y.flip(0)
    assert torch.equal(
        ops.rms_norm_gated(y, g, None, 0), y + g * rows.repeat_interleave(2)[:, None] * 2
    )
    with pytest.raises(ValueError, match="head"):
        ops.rms_norm_gated(y[:-1], g[:-1], None, 0)
    with pytest.raises(ValueError, match="head"):
        ops.rms_norm_gated(y, g[:-1], None, 0)


def test_local_reductions_are_opt_in_and_model_specific(tiny_qwen3_8, monkeypatch):
    default, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    fixed, _ = load_qwen3_8(tiny_qwen3_8, torch.float32, request_local=True)
    linear = F.linear
    rows = []

    def capture(x, w):
        rows.append(x.shape[0])
        return linear(x, w)

    monkeypatch.setattr(F, "linear", capture)
    ps = [[3, 4], [5, 6, 7]]
    for model in [default, fixed, default]:
        rows.clear()
        eng = LLMEngine(
            model,
            EngineConfig(
                num_kv_blocks=32, scheduler=SchedulerConfig(max_num_seqs=2, max_model_len=32)
            ),
        )
        for p in ps:
            eng.add_request(p, SamplingParams(temperature=0, max_tokens=2, ignore_eos=True))
        eng.step()
        assert len(eng.last_batch) == 2
        if model is fixed:
            assert rows[:-2] == [2, 3] * ((len(rows) - 2) // 2) and rows[-2:] == [1, 1]
        else:
            assert set(rows[:-1]) == {5} and rows[-1] == 2
        rows.clear()
        done = eng.step()
        assert len(done) == 2 and all(s.finish_reason == "length" for s in done)
        assert set(rows) == ({1} if model is fixed else {2})
        eng.cache.check_idle()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_request_local_matches_unmodified_solo_when_batch_shrinks(tiny_qwen3_8, dtype):
    base, _ = load_qwen3_8(tiny_qwen3_8, dtype)
    fixed, _ = load_qwen3_8(tiny_qwen3_8, dtype, request_local=True)
    ps = [[101], [101] * 32, [3, 5, 9], [7, 8, 9, 10, 11]]
    ns = [6, 3, 2, 4]
    expected = [greedy(base, p, n, stop_at_eos=False) for p, n in zip(ps, ns, strict=True)]
    eng = LLMEngine(
        fixed,
        EngineConfig(num_kv_blocks=32, scheduler=SchedulerConfig(max_num_seqs=3, max_model_len=64)),
    )
    result = eng.generate(
        ps, [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for n in ns]
    )
    assert all(s.error is None and s.finish_reason == "length" for s in result)
    assert [s.output_ids for s in result] == expected
    assert eng.num_steps < sum(ns)
    eng.cache.check_idle()


def test_m2_cli_keeps_baseline_report(tiny_qwen3_8, tmp_path, monkeypatch):
    import json

    from engine.frontend import tokenizer
    from tools import m2_invariance
    from tools.golden import prompts

    monkeypatch.setattr(prompts, "PROMPTS", prompts.PROMPTS[:2])
    monkeypatch.setattr(
        tokenizer,
        "Tokenizer",
        lambda path: SimpleNamespace(encode=lambda text: [1, 2] if text == "Hello" else [3]),
    )
    cfg = tmp_path / "test.toml"
    cfg.write_text(
        f'[run]\ngpu_label="cpu"\nwork_dir="{tmp_path}"\n[models.tiny]\npath="{tiny_qwen3_8}"\nserved_name="tiny"\n'
    )
    args = ["--config", str(cfg), "--model", "tiny", "--dtype", "fp32", "--max-tokens", "2"]
    assert m2_invariance.main(args) == 0
    baseline = tmp_path / "m2/invariance-tiny-fp32.json"
    before = baseline.read_bytes()
    assert m2_invariance.main([*args, "--request-local"]) == 0
    assert baseline.read_bytes() == before and not json.loads(before)["request_local"]
    selected = json.loads((tmp_path / "m2/invariance-tiny-fp32-request-local.json").read_text())
    assert selected["request_local"] and selected["same"] == 2


def test_hf_conv_is_explicit_and_cannot_silently_fall_back(tiny_qwen3_8):
    from engine.kernels.registry import DEFAULT_PREFER, HF_CONV, resolve

    assert resolve("sm89").chosen["causal_conv1d"] == "reference"
    assert resolve("sm89", (HF_CONV, *DEFAULT_PREFER)).chosen["causal_conv1d"] == HF_CONV
    with pytest.raises(ValueError, match="sm89 BF16"):
        load_qwen3_8(tiny_qwen3_8, torch.bfloat16, "cpu", hf_conv=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_hf_conv_matches_prefill_and_state_updates(device):
    from engine.kernels.reference.gdn import causal_conv1d, hf_conv1d

    if device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
    ):
        pytest.skip("需要 sm89")
    rng = torch.Generator(device=device).manual_seed(311)
    c = 6144 if device == "cuda" else 32
    x = torch.randn(30, c, generator=rng, device=device).bfloat16()
    weight = torch.randn(c, 4, generator=rng, device=device).bfloat16()
    state = x.new_zeros((c, 3))
    expected = F.silu(
        F.conv1d(x.t()[None], weight[:, None], padding=3, groups=c)[0, :, : len(x)]
    ).t()
    outputs = []
    for part in x.split([25, 1, 1, 3]):
        before = state.clone()
        ref, tail = causal_conv1d(part, weight, state)
        y, new_state = hf_conv1d(part, weight, state)
        assert torch.equal(state, before) and torch.equal(new_state, tail)
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=0.01)
        outputs.append(y)
        state = new_state
    assert torch.equal(torch.cat(outputs), expected)
    assert torch.equal(state, x[-3:].t())
