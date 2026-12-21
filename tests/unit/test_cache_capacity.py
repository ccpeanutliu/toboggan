import pytest
import torch

from engine.cache.spec import CacheSpec, StateShape
from tools.cache_capacity import capacity_rows


def test_reservation_cliff_and_deficit():
    spec = CacheSpec(
        [0], 1, 2, torch.float32, [StateShape(1, (2,), torch.float16, (3,), torch.float32)]
    )
    rows = capacity_rows(spec, 144, 4, [1, 2, 6, 1])
    assert rows[0] == dict(
        slots=1, gdn_bytes=16, block_bytes=64, blocks=2, kv_tokens=8, fits=True, deficit_bytes=0
    )
    assert rows[1]["blocks"] == 1 and rows[1]["kv_tokens"] == 4
    assert rows[2] == dict(
        slots=6, gdn_bytes=96, block_bytes=64, blocks=0, kv_tokens=0, fits=False, deficit_bytes=16
    )
    assert rows[0] == rows[-1]


def test_no_state_no_rounding():
    spec = CacheSpec([0], 1, 1, torch.float16, [])
    assert capacity_rows(spec, 2**60 - 1, 1, [1])[0]["blocks"] == 2**58 - 1
    assert capacity_rows(spec, 0, 1, [1])[0]["deficit_bytes"] == 4


@pytest.mark.parametrize(
    "args", [(-1, 4, [1]), (9, 0, [2]), (32, 4, []), (32, 4, [0]), (True, 4, [1]), (32, 4, [1.5])]
)
def test_invalid(args):
    with pytest.raises(ValueError):
        capacity_rows(CacheSpec([0], 1, 1, torch.float16, []), *args)


def test_unsupported_specs():
    for spec in [
        CacheSpec([], 1, 1, torch.float32, []),
        CacheSpec([0], 1, 1, torch.float32, [], aux_bytes_per_block=4),
        CacheSpec([0], 1, 1, torch.float32, [], host_tables={"table": 8}),
    ]:
        with pytest.raises(ValueError):
            capacity_rows(spec, 64, 4, [1])
