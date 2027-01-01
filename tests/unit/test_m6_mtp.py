"""Qwen MTP with synthetic weights and independent HF-layer recomputation."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from engine.cache.contiguous import SequenceCache
from engine.core.sequence import Batch
from engine.loader.safetensors import load_qwen3_8
from engine.models.mtp import load_mtp
from tests.support.tiny import save_tiny
from tools.m6.mtp_check import check, reference


def _checkpoint(root, tie=False):
    save_tiny("qwen3_8", root, seed=13, tie=tie)
    file = root / "model.safetensors"
    weights = {k: v.bfloat16() for k, v in load_file(file).items()}
    # Copy an HF full-attention layer. The target's first layer uses GDN.
    key = "model.language_model.layers.3."
    weights.update(
        {
            "mtp.layers.0." + k.removeprefix(key): v.clone()
            for k, v in weights.items()
            if k.startswith(key)
        }
    )
    gen = torch.Generator().manual_seed(113)
    for name in ("norm", "pre_fc_norm_hidden", "pre_fc_norm_embedding"):
        weights[f"mtp.{name}.weight"] = (0.1 * torch.randn(64, generator=gen)).bfloat16()
    weights["mtp.fc.weight"] = (0.1 * torch.randn(64, 128, generator=gen)).bfloat16()
    save_file(weights, file)
    return file


@pytest.mark.parametrize("tie", [True, False])
@torch.inference_mode()
def test_independent_full_prefix_reference_and_private_branch_cache(tmp_path, tie):
    _checkpoint(tmp_path, tie)
    model, report = load_qwen3_8(tmp_path, torch.float32)
    assert report.ignored["mtp."] == 15
    draft = load_mtp(tmp_path, model)
    assert draft.model is model
    assert len(draft.block.state_dict()) == 15
    ids = [2, 11, 124, 8, 42, 7, 15]
    target_cache = SequenceCache.for_model(model, 16)
    hidden = model.forward(Batch.single(ids[:-1], 0, True), target_cache, all_positions=True)
    before = hidden.clone()
    expected, states = reference(tmp_path, draft, ids, hidden, 3)
    observed = []
    handle = draft.block.register_forward_hook(lambda _, args, out: observed.append(out))
    try:
        assert draft.propose(ids, hidden, 3) == expected
    finally:
        handle.remove()
    assert len(observed) == len(states) == 3
    for actual, ref in zip(observed, states, strict=True):
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
    # A rejected branch has the same prefix and a different current token.
    other = ids[:-1] + [69]
    assert draft.propose(other, hidden, 3) == reference(tmp_path, draft, other, hidden, 3)[0]
    assert draft.propose(ids, hidden, 1) == expected[:1]
    assert draft.propose(ids, hidden, 0) == []
    assert target_cache.num_tokens == len(ids) - 1
    assert torch.equal(hidden, before)


def test_diagnostic_smoke(tmp_path):
    _checkpoint(tmp_path)
    result = check(tmp_path, [11, 22, 33])
    assert result["matches_greedy"] and result["verified_output_ids"]
    assert result["passed"]
    assert len(result["draft"]) == 3
    assert 0 <= result["accepted_prefix"] <= 3


@pytest.mark.parametrize("bad", ["missing", "extra", "shape", "dtype", "index", "config"])
def test_reject_invalid_weights(tmp_path, bad):
    file = _checkpoint(tmp_path)
    model, _ = load_qwen3_8(tmp_path, torch.float32)
    weights = load_file(file)
    key = "mtp.fc.weight"
    if bad == "index":
        mapping = {k: file.name for k in weights if k != key}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    elif bad == "config":
        path = tmp_path / "config.json"
        config = json.loads(path.read_text())
        config["text_config"]["mtp_use_dedicated_embeddings"] = True
        path.write_text(json.dumps(config))
    else:
        if bad == "missing":
            del weights[key]
        elif bad == "extra":
            weights["mtp.unexpected.weight"] = weights[key].clone()
        elif bad == "shape":
            weights[key] = weights[key][:32]
        else:
            weights[key] = weights[key].float()
        # The active target can still reference the old mapping.
        file.unlink()
        save_file(weights, file)
    with pytest.raises(ValueError, match="MTP"):
        load_mtp(tmp_path, model)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_validate_alignment_and_stop_at_eos(tmp_path, monkeypatch, dtype):
    _checkpoint(tmp_path)
    model, _ = load_qwen3_8(tmp_path, dtype)
    draft = load_mtp(tmp_path, model)
    hidden = torch.zeros((1, 64), dtype=dtype)
    for invalid in (-1, 4, True, 0.5):
        with pytest.raises(ValueError, match="0..3"):
            draft.propose([2, 3], hidden, invalid)
    for ids in ([2], [2, 3, 4], [2, 512], [2, -1], [2, False]):
        with pytest.raises(ValueError):
            draft.propose(ids, hidden, 1)
    with pytest.raises(ValueError):
        draft.propose([2, 3], hidden.double(), 1)
    eos = model.cfg.eos_token_ids[0]
    scores = torch.zeros((1, model.cfg.vocab_size), dtype=dtype)
    scores[0, eos] = 1
    monkeypatch.setattr(model, "logits", lambda x: scores)
    assert draft.propose([2, 3], hidden, 3) == [eos]
