"""離線驗證 M6 的題目、完整區塊上限和逐筆 greedy 標準答案。"""

import json
import sys

import pytest
import torch

from engine.core.greedy import greedy
from tools.m6.baseline import Case, ideal_hits, main, tiny_model, workloads


def test_workloads_and_matching_boundaries():
    groups = workloads()
    assert groups == workloads()
    assert {name: ideal_hits(cases) for name, cases in groups.items()} == {
        "system": [0, 96, 96, 96],
        "tool": [0, 144, 144, 144],
        "rag": [0, 2400, 2400, 2400],
        "chat": [0, 16, 64, 112],
        "zero": [0, 0, 0, 0],
        "mixed": [0, 64, 0, 112],
    }
    cases = [case for group in groups.values() for case in group]
    assert len(set(c.name for c in cases)) == len(cases) == 24
    assert all(4 <= token < 254 for c in cases for token in c.prompt_ids)
    chat = groups["chat"]
    for old, new in zip(chat[:-1], chat[1:], strict=True):
        assert new.prompt_ids[: len(old.prompt_ids)] == old.prompt_ids
    base, changed, other, repeat = groups["mixed"]
    assert base.prompt_ids == other.prompt_ids == repeat.prompt_ids
    assert base.scope == changed.scope == repeat.scope != other.scope
    pairs = zip(base.prompt_ids, changed.prompt_ids, strict=True)
    assert [i for i, (a, b) in enumerate(pairs) if a != b] == [64]
    assert ideal_hits(groups["mixed"], 32) == [0, 64, 0, 96]


def test_previous_full_block_can_be_used_only_when_there_is_a_tail():
    short = Case("short", "a", (4, 5, 6, 7))
    longer = Case("longer", "a", (4, 5, 6, 7, 8))
    changed = Case("changed", "a", (4, 5, 9, 7, 8))
    assert ideal_hits((short, short, longer, changed), 4) == [0, 0, 4, 0]
    assert ideal_hits((longer, short, changed), 1) == [0, 3, 2]
    with pytest.raises(ValueError, match="empty prompt"):
        ideal_hits((Case("empty", "a", ()),))


@pytest.mark.parametrize("size", [False, 0, -1, 2.0])
def test_invalid_block_size(size):
    with pytest.raises(ValueError, match="block_size"):
        ideal_hits(workloads()["zero"], size)


def test_report_matches_independent_single_request_greedy(monkeypatch, tmp_path):
    out = tmp_path / "new" / "baseline.json"
    monkeypatch.setattr(sys, "argv", ["baseline", "--output", str(out)])
    threads = torch.get_num_threads()
    try:
        main()
        report = json.loads(out.read_text())
        assert report["prefix_caching"] is False and report["threads"] == 1
        assert report["block_size"] == 16 and report["output_tokens"] == 4
        assert (
            report["trace_sha256"]
            == "ca49cb337b34ccb3fdd305368d92b22202174ee4114a35dccce7c839323d68e3"
        )
        for name in ("muse", "qwen3_8"):
            # Build fresh weights and use a contiguous cache instead of LLMEngine's pages.
            model = tiny_model(name)
            for group, cases in workloads().items():
                data = report["workloads"][group]
                assert data["prompt_tokens"] == sum(len(c.prompt_ids) for c in cases)
                assert data["ideal_hit_rate"] == sum(ideal_hits(cases)) / data["prompt_tokens"]
                rows = data["cache_off"][name]
                for case, raw, row in zip(cases, data["cases"], rows, strict=True):
                    assert case.name == raw["name"] == row["name"]
                    assert case.scope == raw["scope"] and list(case.prompt_ids) == raw["prompt_ids"]
                    assert 0 < row["ttft_ms"] <= row["latency_ms"]
                    assert row["output_ids"] == greedy(model, case.prompt_ids, 4, stop_at_eos=False)
    finally:
        torch.set_num_threads(threads)
