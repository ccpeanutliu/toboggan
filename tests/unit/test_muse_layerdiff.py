"""M5-Muse-G：用固定的極短題重建 HF 參考，驗證診斷與失敗判定。"""

import json

import pytest
import torch
from safetensors.torch import save_file

from engine.core.greedy import greedy
from tests.support.tiny import build_tiny_muse
from tools.golden.muse import golden_case
from tools.layerdiff import muse


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    path = tmp_path_factory.mktemp("muse-layerdiff")
    hf = build_tiny_muse()
    hf.save_pretrained(path)
    ref, errors = golden_case(hf, [1, 127])
    return muse.MuseForCausalLM(muse.load_muse(path)), ref, errors


@pytest.mark.parametrize("paged,chunk", [(False, 0), (True, 1)])
def test_respects_actual_engine_greedy_including_media_placeholder(sample, paged, chunk):
    model, ref, _ = sample
    result = muse.compare_case(model, ref, paged=paged, chunk_size=chunk)
    assert result["passed"] and result["greedy_match"]
    assert result["output_ids"] == greedy(model, [1, 127], 256, model.eos_token_ids)
    assert 254 in result["output_ids"]
    assert result["first_divergence"] is None


def test_first_failure_reports_layer_and_position_despite_later_errors(sample):
    model, ref, _ = sample
    changed = {key: value.clone() for key, value in ref.items()}
    changed["layer.1"][1, 5] += 1
    changed["layer.2"][0, 6] += 2
    result = muse.compare_case(model, changed)
    assert not result["passed"] and result["greedy_match"]
    first = result["first_divergence"]
    assert (first["layer"], first["position"], first["index"]) == ("layer.1", 1, 5)


def test_first_wrong_token_includes_engine_scores(sample):
    model, ref, _ = sample
    tokens = ref["output_ids"].clone()
    tokens[1] = (tokens[1] + 1) % 256
    result = muse.compare_case(model, {**ref, "output_ids": tokens})
    assert not result["passed"] and not result["greedy_match"]
    first = result["first_divergence"]
    assert first["position"] == 1 and first["expected"] == tokens[1]
    assert first["actual_score"] >= first["target_score"]


@pytest.mark.parametrize("case", ["hash", "missing", "nan", "short", "early_eot", "shape", "dtype"])
def test_corrupt_or_incomplete_reference_is_not_a_pass(sample, tmp_path, case):
    _, original, errors = sample
    ref = {key: value.clone() for key, value in original.items()}
    if case == "missing":
        del ref["layer.0"]
    elif case == "nan":
        ref["logits"][0, 0] = float("nan")
    elif case == "short":
        ref["output_ids"] = ref["output_ids"][:3]
    elif case == "early_eot":
        ref["output_ids"][1] = 3
    elif case == "shape":
        ref["final"] = ref["final"][:, :1].contiguous()
    elif case == "dtype":
        ref["input_ids"] = ref["input_ids"].float()
    path = tmp_path / "raw_one_word.safetensors"
    save_file(ref, path)
    record = {
        "sha256": "bad" if case == "hash" else muse.sha256_file(path),
        "cached_vs_full": errors,
        "prompt_tokens": 2,
        "generated_tokens": len(ref["output_ids"]),
    }
    with pytest.raises(ValueError):
        muse._read_case(tmp_path, "raw_one_word", record)


@pytest.mark.parametrize(
    "case", ["duplicate", "reordered", "missing", "partial", "wrong_digest", "wrong_model"]
)
def test_invalid_manifests_stop_before_forward(tmp_path, case):
    manifest = {
        "complete": case != "partial",
        "scope": "tiny_muse_cpu_fp32",
        "transformers": muse.transformers.__version__,
        "torch": torch.__version__,
        "seed": 0,
        "stop_ids": [2, 3],
        "max_new_tokens": 256,
        "revision": muse.REVISION,
        "case_set_sha256": "bad" if case == "wrong_digest" else muse.TINY_SHA256,
        "manifest_sha256": muse.MANIFEST_SHA256,
        "model": dict.fromkeys(muse._MODEL_FILES, "bad"),
        "cases": dict.fromkeys(muse.CASE_IDS, {}),
    }
    if case == "reordered":
        manifest["cases"] = dict(reversed(manifest["cases"].items()))
    elif case == "missing":
        del manifest["cases"]["raw_long"]
    elif case == "wrong_model":
        (tmp_path / "model").mkdir()
        for name in muse._MODEL_FILES:
            (tmp_path / "model" / name).write_text("{}")
    raw = json.dumps(manifest)
    if case == "duplicate":
        raw = raw.replace('"raw_long": {}', '"raw_long": {}, "raw_long": {}')
    (tmp_path / "manifest.json").write_text(raw)
    with pytest.raises(ValueError):
        muse.verify_golden(tmp_path)
