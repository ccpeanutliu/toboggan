import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.spec import CacheSpec, StateShape
from engine.core.sequence import Sequence
from tools.cache_memory import pool_bytes


def test_mixed_dtypes_assignment_and_release():
    state = StateShape(1, (2, 3), torch.bfloat16, (2, 2), torch.float32)
    spec = CacheSpec([0, 2], 1, 2, torch.float32, [state])
    cm = PagedCacheManager(spec, 5, 4, 3)
    empty = pool_bytes(cm)
    seq = Sequence([1] * 5)
    cm.allocate(seq, 5)
    cm.conv[1][seq.state_slot].fill_(3)
    assert pool_bytes(cm) == dict(
        kv_bytes=640,
        conv_bytes=36,
        recurrent_bytes=48,
        gdn_bytes=84,
        total_bytes=724,
        assigned_kv_bytes=256,
        assigned_gdn_bytes=28,
        idle_gdn_bytes=56,
    )
    assert cm.num_free_blocks == 3 and cm.num_free_slots == 2
    assert cm.conv[1][seq.state_slot].sum().item() == 18
    cm.free(seq)
    cm.check_idle()
    assert pool_bytes(cm) == empty
    assert empty["assigned_kv_bytes"] == 0 and empty["idle_gdn_bytes"] == 84


def test_pure_kv():
    cm = PagedCacheManager(CacheSpec([2], 1, 1, torch.float16, []), 1, 1, 1)
    report = pool_bytes(cm)
    assert report["total_bytes"] == 4
    assert report["assigned_gdn_bytes"] == report["idle_gdn_bytes"] == 0
