"""Check visible rows and actual payload bytes independently of the timing harness."""

import pytest
import torch

from tools.m7.offload import lookup


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hot_rows,hits", [(0, 0), (2, 3), (5, 6)])
def test_cpu_lookup_preserves_order_and_duplicate_occurrences(dtype, hot_rows, hits):
    table = torch.arange(20, dtype=dtype).reshape(5, 4)
    ids = torch.tensor([1, 4, 1, 0, 3, 4])
    before = table.clone()
    result, measured, moved = lookup(table, ids, hot_rows=hot_rows)
    assert result.dtype == dtype and result.device.type == "cpu"
    assert torch.equal(result, before.index_select(0, ids))
    assert torch.equal(table, before)
    assert measured == hits
    # The simulation must never produce a fictitious PCIe bandwidth.
    assert moved == 0


def test_empty_query_retains_feature_dimension():
    table = torch.ones(4, 7)
    result, hits, moved = lookup(table, torch.empty(0, dtype=torch.long), hot_rows=3)
    assert result.shape == (0, 7) and result.dtype == table.dtype
    assert hits == moved == 0


@pytest.mark.parametrize("ids", [torch.tensor([-1]), torch.tensor([0, 4])])
def test_rows_cannot_wrap_or_exceed_host_table(ids):
    with pytest.raises((ValueError, IndexError)):
        lookup(torch.ones(4, 8), ids, hot_rows=2)


@pytest.mark.parametrize(
    "table,ids",
    [
        (torch.ones(4), torch.tensor([1])),
        (torch.ones(4, 2, 2), torch.tensor([1])),
        (torch.ones(4, 2), torch.tensor([[1, 2]])),
        (torch.ones(4, 2), torch.tensor([1], dtype=torch.int32)),
        (torch.ones(4, 2), torch.tensor([0.5])),
    ],
)
def test_only_flat_long_ids_and_2d_table(table, ids):
    with pytest.raises((ValueError, TypeError)):
        lookup(table, ids)


@pytest.mark.parametrize("hot_rows", [-1, 5, 1.5, True])
def test_resident_count_must_fit(hot_rows):
    with pytest.raises((ValueError, TypeError)):
        lookup(torch.ones(4, 3), torch.tensor([1]), hot_rows=hot_rows)


def test_cpu_rejects_pinned_transfer():
    with pytest.raises(ValueError):
        lookup(torch.ones(4, 3), torch.tensor([1]), pinned=True)


@pytest.mark.gpu
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("hot_rows,hits", [(0, 0), (2, 3), (5, 6)])
def test_cuda_traffic_counts_only_nonresident_payload(pinned, hot_rows, hits):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    table = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    ids = torch.tensor([1, 4, 1, 0, 3, 4])
    result, measured, moved = lookup(table, ids, device="cuda", pinned=pinned, hot_rows=hot_rows)
    assert result.is_cuda and result.dtype == table.dtype
    assert torch.equal(result.cpu(), table.index_select(0, ids))
    assert measured == hits
    assert moved == (ids.numel() - hits) * table.shape[1] * table.element_size()
