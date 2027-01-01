"""M5-Muse-D，對照 Transformers 5.27.0 modeling_muse_glimmer.py 各層運算。"""

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf

from engine.kernels.reference.muse import MuseOps, centered_rms_norm, rms_norm
from engine.loader.muse import load_muse
from tests.support.tiny import build_tiny_muse


@pytest.fixture(scope="module", params=[torch.float32, torch.bfloat16])
def pair(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("muse-ops")
    build_tiny_muse().save_pretrained(path)
    # .bfloat16() 會連旋轉頻率一起截短。用正式載入途徑，讓 HF 自行初始化 FP32 頻率。
    model = hf.MuseGlimmerForConditionalGeneration.from_pretrained(
        path, dtype=request.param, attn_implementation="eager", local_files_only=True
    ).eval()
    assert model.model.language_model.rotary_emb.inv_freq.dtype == torch.float32
    return model, MuseOps(load_muse(path, dtype=request.param))


def _values(size, dtype):
    x = torch.randn(6, size, generator=torch.Generator().manual_seed(42))
    x[0].zero_()
    x[1] *= 1e-6
    x[2] *= 1e4
    return x.to(dtype)


@torch.no_grad()
def test_embedding_and_final_norm(pair):
    model, ops = pair
    text = model.model.language_model
    ids = torch.tensor([0, 1, 2, 3, 27, 127, 127, 253])
    torch.testing.assert_close(ops.embed(ids), text.embed_tokens(ids), rtol=0, atol=0)
    x = _values(text.config.hidden_size, model.dtype)
    torch.testing.assert_close(ops.final(x), text.norm(x), rtol=0, atol=0)


@pytest.mark.parametrize("layer", range(4))
@torch.no_grad()
def test_qkv_and_gated_residual_block(pair, monkeypatch, layer):
    model, ops = pair
    text = model.model.language_model
    cfg = text.config
    positions = torch.tensor([0, 1, 17, 2047, 2048, 8191])
    x = _values(cfg.hidden_size, model.dtype)
    local = cfg.layer_types[layer] == "sliding_attention"
    angles = text.rotary_emb(x, positions[None]) if local else None
    attention = _values(cfg.num_attention_heads * cfg.head_dim, model.dtype).view(
        len(x), cfg.num_attention_heads, cfg.head_dim
    )
    # 只替換兩階段之間的注意力核心。從 HF 自己的 decoder 取出真正的 Q/K/V，
    # 再送入已知的未門控輸出，獨立驗證後半段的門控、MLP 與兩次殘差。
    captured = {}

    def observe(module, q, k, v, mask, **kwargs):
        captured.update(q=q, k=k, v=v)
        return attention[None], None

    monkeypatch.setattr(hf, "eager_attention_forward", observe)
    expected = text.layers[layer](x[None], position_embeddings=angles, position_ids=positions[None])
    qkv = ops.qkv(layer, x, positions)
    shifted = ops.qkv(layer, x, torch.zeros_like(positions))
    for name, value, at_zero in zip(("q", "k", "v"), qkv, shifted, strict=True):
        reference = captured[name][0].transpose(0, 1)
        torch.testing.assert_close(
            value, reference, rtol=0, atol=0, msg=lambda e, name=name: f"{name}: {e}"
        )
        assert torch.equal(value, at_zero) == (not local or name == "v")
    actual = ops.finish(layer, x, attention)
    torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)


@torch.no_grad()
def test_output_scaling_and_softcap(pair):
    model, ops = pair
    text = model.model.language_model
    x = _values(text.config.hidden_size, model.dtype)
    # 從 HF 最後正規化層直接注入同一組向量，包含足以觸發飽和的輸入。
    with text.norm.register_forward_hook(lambda module, args, output: x[None]):
        expected = model(input_ids=torch.ones(1, len(x), dtype=torch.long), use_cache=False).logits
    actual = ops.logits(x)
    torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)
    assert actual.abs().max().item() == text.config.final_logit_softcapping
    assert not torch.count_nonzero(actual[0])


@torch.no_grad()
def test_weightless_and_centered_norm_are_distinct(pair):
    model, ops = pair
    text = model.model.language_model
    x = _values(ops.cfg.hidden_size, model.dtype)
    for index, name in [(0, "input_layernorm"), (3, "post_attention_layernorm")]:
        module = getattr(text.layers[index], name)
        got = centered_rms_norm(x, module.weight, module.eps)
        torch.testing.assert_close(got, module(x), rtol=0, atol=0)
    bare = rms_norm(x, None, ops.cfg.rms_norm_eps)
    torch.testing.assert_close(bare, text.embed_tokens.embed_norm(x), rtol=0, atol=0)
    assert not torch.equal(bare, got)


def test_rejects_inconsistent_token_and_head_counts(pair):
    model, ops = pair
    x = _values(ops.cfg.hidden_size, model.dtype)
    with pytest.raises(ValueError, match="position"):
        ops.qkv(0, x, torch.arange(len(x) - 1))
    with pytest.raises(ValueError, match="attention"):
        ops.finish(0, x, x.view(len(x), -1, ops.cfg.head_dim))
