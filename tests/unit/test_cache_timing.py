import math

import pytest

from engine.cache.manager import PagedCacheManager, PagedCacheView
from tools.cache_timing import measure_decode


def test_samples_and_payload(monkeypatch):
    original = PagedCacheManager.view
    seen = []

    def count(self, batch):
        if not batch.is_prefill:
            seen.append(batch.num_tokens)
        return original(self, batch)

    monkeypatch.setattr(PagedCacheManager, "view", count)
    row = measure_decode(9, 4, True, warmup=2, repeats=3)
    assert seen == [1] * 5
    assert row["context"] == 9 and row["block_size"] == 4 and row["fragmented"] is True
    assert row["warmup"] == 2 and row["repeats"] == 3
    assert row["index_bytes"] == 72 and row["gather_bytes"] == 576
    for name in ("view_median_ns", "append_median_ns", "gather_median_ns"):
        assert math.isfinite(row[name]) and row[name] >= 0
    short = measure_decode(1, 4, False, warmup=0, repeats=2)
    assert short["gather_bytes"] == 64 and short["index_bytes"] == 8


def test_bad_contents_never_reported(monkeypatch):
    original = PagedCacheView.append_kv

    def corrupt(self, *args):
        k, v = original(self, *args)
        return k + 1, v

    monkeypatch.setattr(PagedCacheView, "append_kv", corrupt)
    with pytest.raises(RuntimeError):
        measure_decode(1, 4, False, warmup=0, repeats=1)


@pytest.mark.parametrize("warmup,repeats", [(-1, 1), (0, 0), (True, 1), (1, 0.5)])
def test_bad_sample_counts(warmup, repeats):
    with pytest.raises(ValueError):
        measure_decode(4, 4, False, warmup=warmup, repeats=repeats)
