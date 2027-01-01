"""M5-H: distinguish actual joint decoding, equal shortened outputs and stalled engines."""

from types import SimpleNamespace

import pytest

from tests.support.tiny import build_tiny_muse
from tools import muse_batch as batch


@pytest.mark.parametrize("a,b,expected", [(64, 64, None), (63, 63, 63), (64, 63, 63), (65, 65, 64)])
def test_equal_lists_are_insufficient_without_exact_lengths(a, b, expected):
    assert batch._first_difference([1] * a, [1] * b) == expected
    assert batch._first_difference([1] * 64, [1] * 7 + [0] + [1] * 56) == 7


@pytest.mark.parametrize("concurrency", [1, 3, True, 8.0])
def test_invalid_concurrency_never_passes_as_mixed(concurrency):
    with pytest.raises(ValueError, match="concurrency"):
        batch.run_batch(None, {}, concurrency=concurrency)


def test_fixed_inventory_and_digests_are_required():
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=256))
    with pytest.raises(ValueError, match="題號"):
        batch.run_batch(model, {k: [1] for k in batch.MIXED_IDS})
    assert len(set(batch.MIXED_IDS)) == 18
    assert set(batch.LONG_IDS) == set(batch.CASE_IDS) - set(batch.MIXED_IDS)
    assert batch._LONG_ORDER[::2] == batch.LONG_IDS


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    root = tmp_path_factory.mktemp("batch")
    build_tiny_muse().save_pretrained(root)
    return batch.MuseForCausalLM(batch.load_muse(root))


def test_dynamic_join_and_reversal_use_actual_shared_decode(model):
    prompts = {"raw_one_word": [1, 127], "raw_eos": [1, 127, 2, 236, 116]}
    baseline = {k: batch.greedy(model, ids, 64, stop_at_eos=False) for k, ids in prompts.items()}
    reverse = tuple(reversed(prompts))
    report = batch._sweep(model, prompts, baseline, reverse, 2)
    assert report["same"] == 2 and report["peak_decode_batch"] == 2
    assert tuple(report["cases"]) == reverse
    assert [case["arrival_step"] for case in report["cases"].values()] == [0, 1]
    for name, case in report["cases"].items():
        assert case["shared_decode_steps"] > 0
        assert case["output_ids"] == baseline[name] and len(case["output_ids"]) == 64
        assert case["finish_reason"] == "length"


def test_duplicate_request_ids_are_rejected():
    with pytest.raises(ValueError, match="distinct"):
        batch._sweep(None, {}, {}, ("a", "a"), 2)


@pytest.mark.parametrize("problem", ["empty", "duplicate", "lost"])
def test_broken_scheduler_cannot_hang_or_claim_success(model, monkeypatch, problem):
    def fail(self):
        request = self.scheduler.waiting[0]
        self.last_batch = [] if problem == "empty" else [request]
        return [request, request] if problem == "duplicate" else []

    monkeypatch.setattr(batch.LLMEngine, "step", fail)
    with pytest.raises(RuntimeError, match="stalled|duplicate|step budget"):
        batch._sweep(model, {"a": [1], "b": [1]}, {}, ("a", "b"), 2)
