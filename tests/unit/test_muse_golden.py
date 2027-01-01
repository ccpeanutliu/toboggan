"""Tiny Muse reference checks. The real prompt inventory is tested separately."""

import json

import pytest
import torch
from safetensors.torch import load_file

from tests.support.tiny import build_tiny_muse
from tools.common.version import sha256_file
from tools.golden import muse


@pytest.fixture
def model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield build_tiny_muse()
    finally:
        torch.set_num_threads(threads)


def test_muse_tiny_fixed_seed_and_architecture(model):
    config = model.config.text_config
    assert config.layer_types == ["sliding_attention"] * 3 + ["full_attention"]
    assert config.layer_rope_theta == [500000.0] * 3 + [0]
    assert config.rope_parameters["rope_theta"] == 500000.0
    assert config.sliding_window == 2048 and config.num_key_value_heads == 2
    assert config._attn_implementation == "eager"
    assert model.generation_config.eos_token_id == [2, 3]
    assert not model.training
    original = torch.random.get_rng_state()
    rerun = build_tiny_muse()
    assert torch.equal(torch.random.get_rng_state(), original)
    for name, weight in rerun.state_dict().items():
        assert weight.dtype == torch.float32 and torch.equal(weight, model.state_dict()[name])


def test_muse_capture_raw_states_and_greedy(model):
    ids = [1, 40, 72, 58]
    data, errors = muse.golden_case(model, ids, max_new_tokens=5)
    assert set(errors) == {"embed", "layer.0", "layer.1", "layer.2", "layer.3", "final", "logits"}
    assert data["logits"].shape == (4, 256)
    assert data["input_ids"].tolist() == ids
    assert data["layer.3"].shape == (4, 64)
    assert not torch.equal(data["layer.3"], data["final"])
    assert all(v["step_relative_l2"] <= 1e-5 for v in errors.values())
    assert not any(m._forward_hooks for m in model.modules())
    # Independently recompute every step from scratch, without the HF cache.
    expected = []
    with torch.inference_mode():
        for _ in range(5):
            scores = model(input_ids=torch.tensor([ids + expected]), use_cache=False).logits
            expected.append(int(scores[0, -1].argmax()))
            if expected[-1] in (2, 3):
                break
    assert data["output_ids"].tolist() == expected
    model.generation_config.eos_token_id = [expected[0]]
    assert muse.golden_case(model, ids)[0]["output_ids"].tolist() == expected[:1]


@pytest.mark.parametrize("bad", [float("nan"), 1.00002])
def test_muse_reject_bad_step_even_if_diluted_by_prompt(bad):
    with pytest.raises(ValueError, match="layer.0"):
        muse._compare(
            {"layer.0": torch.ones(101, 1)},
            {"layer.0": torch.ones(100, 1)},
            {"layer.0": torch.tensor([[bad]])},
        )


def test_muse_reject_greedy_disagreement_even_when_numerically_close():
    logits = torch.tensor([[1.0, 1.000001], [1.0, 2.0]])
    with pytest.raises(ValueError, match="greedy"):
        muse._compare(
            {"logits": logits},
            {"logits": torch.tensor([[1.000001, 1.0]])},
            {"logits": logits[1:]},
        )


def test_muse_rerun_and_manifest(model, tmp_path, monkeypatch):
    cases = {name: [1, 4 + i] for i, name in enumerate(muse.CASE_IDS)}
    monkeypatch.setattr(muse, "tiny_cases", lambda _: cases)
    monkeypatch.setattr(muse, "MAX_NEW_TOKENS", 2)
    root, out = tmp_path / "snapshot", tmp_path / "golden"
    report = muse.generate(root, out)
    assert report["complete"] and report["scope"] == "tiny_muse_cpu_fp32"
    assert report == json.loads((out / "manifest.json").read_text())
    for name, digest in report["model"].items():
        assert digest == sha256_file(out / "model" / name)
    for name, record in report["cases"].items():
        path = out / f"{name}.safetensors"
        assert sha256_file(path) == record["sha256"]
        assert load_file(path)["input_ids"].tolist() == cases[name]
    assert report == muse.generate(root, out)
    cases.pop(muse.CASE_IDS[0])
    with pytest.raises(ValueError, match="20"):
        muse.generate(root, out)
