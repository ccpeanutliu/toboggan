"""Exercise the same BF16 numerical routines with tiny CPU weights, never a GPU pass."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse
from tools.common.version import sha256_file
from tools.verify_muse import numerics as n


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("numerics")
    build_tiny_muse().save_pretrained(root)
    hf = n.MuseGlimmerForConditionalGeneration.from_pretrained(
        root,
        local_files_only=True,
        dtype=torch.bfloat16,
        use_kernels=False,
        attn_implementation="eager",
    ).eval()
    model = MuseForCausalLM(load_muse(root, dtype=torch.bfloat16))
    return hf, model


@pytest.fixture(autouse=True)
def short_run(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(n, "_LIMIT", 8)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("ids", [[1, 5, 254, 3], [1] * 2049], ids=["short", "across-window"])
def test_cpu_bf16_reference_and_independent_paged_decode(pair, tmp_path, ids):
    hf, model = pair
    path = tmp_path / "case.safetensors"
    ref = n._hf_case(hf, ids, model.eos_token_ids, path)
    result = n._engine_case(model, ids, path, ref["sha256"])
    assert result["passed"] and result["greedy_match"]
    assert result["output_ids"] == ref["output_ids"]
    assert result["first_failed_layer"] is result["first_token_diff"] is None
    assert list(result["layers"]) == [
        "embed",
        "layer.0",
        "layer.1",
        "layer.2",
        "layer.3",
        "final",
        "logits",
    ]
    assert all(row["relative_l2"] < 1e-2 for row in result["layers"].values())
    data = load_file(path)
    assert data["logits"].shape == (1, 256)
    assert data["final"].shape == (len(ids), 64)
    assert not torch.equal(data["final"], data["layer.3"])
    assert not any(module._forward_hooks for module in hf.modules())
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("fault", ["hash", "wrong_ids", "missing_layer", "nonfinite", "early_stop"])
def test_incomplete_or_malformed_references_fail(pair, tmp_path, fault):
    hf, model = pair
    ids = [1, 5, 254, 3]
    path = tmp_path / "case.safetensors"
    n._hf_case(hf, ids, model.eos_token_ids, path)
    tensors = load_file(path)
    if fault == "missing_layer":
        del tensors["layer.3"]
    elif fault == "wrong_ids":
        tensors["input_ids"][0] = 8
    elif fault == "nonfinite":
        tensors["layer.1"][0, 0] = float("nan")
    elif fault == "early_stop":
        tensors["output_ids"][1] = 3
    forged = tmp_path / "forged.safetensors"
    save_file(tensors, forged)
    with pytest.raises(ValueError):
        n._engine_case(model, ids, forged, "bad" if fault == "hash" else sha256_file(forged))


def test_drift_and_near_tie_are_reported_as_failures(pair, tmp_path):
    hf, model = pair
    ids = [1, 5, 254, 3]
    path = tmp_path / "case.safetensors"
    ref = n._hf_case(hf, ids, model.eos_token_ids, path)
    tensors = load_file(path)
    tensors["layer.1"][2] += 10
    tensors["output_ids"][1] = 6 if ref["output_ids"][1] != 6 else 7
    tensors["margins"][1] = 0
    other = tmp_path / "other.safetensors"
    save_file(tensors, other)
    result = n._engine_case(model, ids, other, sha256_file(other))
    assert not result["passed"] and not result["greedy_match"]
    assert result["first_failed_layer"] == "layer.1"
    assert result["layers"]["layer.1"]["worst_position"] == 2
    assert result["first_token_diff"]["step"] == 1
    assert result["first_token_diff"]["hf_top2_margin"] == 0
    assert result["output_ids"] == ref["output_ids"]  # no teacher forcing


def test_bad_manifest_rejected_before_loading(monkeypatch, tmp_path):
    root = tmp_path / "reference"
    root.mkdir()
    (root / "manifest.json").write_text('{"complete": false}')
    monkeypatch.setattr(n, "muse_cases", lambda root: {})
    with pytest.raises(ValueError, match="incomplete"):
        n.compare(tmp_path / "model", tmp_path)


def test_one_case_and_both_long_cases_required():
    rows = {name: {"passed": True, "prompt_tokens": 2049} for name in n.CASE_IDS}
    assert n._summary(rows)["passed"]
    rows["raw_long"]["prompt_tokens"] = 2048
    assert not n._summary(rows)["passed"]
    rows["raw_one_word"]["passed"] = False
    summary = n._summary(rows)
    assert (
        summary["same"] == 19 and not summary["one_passed"] and not summary["cross_window_passed"]
    )
