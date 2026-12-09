"""PagedCacheManager：配置、歸還、view 的位置換算、snapshot 與 restore。"""

from __future__ import annotations

import pytest
import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.spec import CacheSpec, StateShape
from engine.cache.view import CacheFullError
from engine.core.sequence import Batch, Sequence

SPEC = CacheSpec(
    kv_layers=[3],
    kv_heads=2,
    head_dim=4,
    kv_dtype=torch.float32,
    state_shapes=[StateShape(0, (6, 3), torch.float32, (2, 4, 4), torch.float32)],
)


def manager(blocks=8, bs=4, slots=2) -> PagedCacheManager:
    return PagedCacheManager(SPEC, num_blocks=blocks, block_size=bs, num_slots=slots)


def test_allocate_and_free_return_everything():
    cm = manager()
    a, b = Sequence([1] * 5), Sequence([1] * 9)
    cm.allocate(a, 5)
    cm.allocate(b, 9)
    assert len(a.kv_blocks) == 2 and len(b.kv_blocks) == 3
    assert {a.state_slot, b.state_slot} == {0, 1}
    assert cm.num_free_blocks == 3 and cm.num_free_slots == 0
    a.num_computed = 5
    assert cm.blocks_needed(a, 3) == 0 and cm.blocks_needed(a, 4) == 1
    cm.free(a)
    cm.free(b)
    cm.free(b)  # 重複呼叫沒有作用
    assert a.kv_blocks == [] and a.state_slot is None
    cm.check_idle()


def test_admission_needs_both_blocks_and_a_slot():
    cm = manager(blocks=4, slots=1)
    a = Sequence([1] * 3)
    assert cm.can_admit(a, 16) and not cm.can_admit(a, 17)
    cm.allocate(a, 3)
    b = Sequence([1])
    assert not cm.can_admit(b, 1)  # block 有，slot 沒有
    with pytest.raises(CacheFullError, match="slot"):
        cm.allocate(b, 1)
    assert b.kv_blocks == [] and b.state_slot is None  # 失敗時什麼都沒配


def test_check_idle_detects_leaks():
    cm = manager()
    s = Sequence([1])
    cm.allocate(s, 1)
    with pytest.raises(AssertionError, match="block"):
        cm.check_idle()
    cm.free(s)
    cm._free_blocks.append(0)  # 模擬重複歸還
    with pytest.raises(AssertionError, match="不重複"):
        cm.check_idle()


def test_slot_is_cleared_when_handed_out():
    cm = manager(slots=1)
    a = Sequence([1])
    cm.allocate(a, 1)
    cm.recurrent[0][a.state_slot].fill_(7)
    cm.free(a)
    b = Sequence([1])
    cm.allocate(b, 1)
    assert b.state_slot == 0 and cm.recurrent[0][0].abs().sum() == 0


def test_view_writes_kv_at_the_right_block_offsets():
    cm = manager(blocks=8, bs=4)
    cm._free_blocks = [1, 6, 3, 0, 7, 2, 5, 4]  # 打亂，pop() 依序拿到 4、5、2、7…
    s = Sequence(list(range(6)))
    cm.allocate(s, 6)
    assert s.kv_blocks == [4, 5]
    k = torch.arange(6 * 8, dtype=torch.float32).view(6, 2, 4)
    view = cm.view(Batch.from_seqs([s], is_prefill=True))
    k_all, v_all = view.append_kv(3, 0, k, -k)
    assert torch.equal(k_all, k) and torch.equal(v_all, -k)
    assert torch.equal(cm.k[3][4], k[0:4]) and torch.equal(cm.k[3][5][:2], k[4:6])
    view.forward_done([6])
    with pytest.raises(RuntimeError, match="用過"):
        view.append_kv(3, 0, k, k)

    # decode：位置 6 寫進第二個 block 的第 3 格，讀回 0..6
    s.num_computed = 6
    s.output_ids.append(9)
    cm.allocate(s, 1)
    view = cm.view(Batch.from_seqs([s], is_prefill=False))
    k_all, _ = view.append_kv(3, 0, torch.full((1, 2, 4), -1.0), torch.zeros(1, 2, 4))
    assert torch.equal(k_all[:6], k) and (k_all[6] == -1).all()
    assert (cm.k[3][5][2] == -1).all()


def test_view_rejects_a_batch_without_enough_blocks():
    cm = manager(bs=4)
    s = Sequence(list(range(6)))
    cm.allocate(s, 4)
    with pytest.raises(CacheFullError, match="block"):
        cm.view(Batch.from_seqs([s], is_prefill=True))


def test_snapshot_and_restore():
    cm = manager()
    s = Sequence([1, 2, 3])
    cm.allocate(s, 3)
    s.num_computed = 3
    cm.recurrent[0][s.state_slot].fill_(1.5)
    cm.conv[0][s.state_slot].fill_(-2)
    h = cm.snapshot_state(s, device="cpu")
    assert h.num_tokens == 3 and h.nbytes == (6 * 3 + 2 * 4 * 4) * 4
    cm.recurrent[0][s.state_slot].fill_(9)
    s.output_ids += [4, 5]
    s.num_computed = 5
    cm.allocate(s, 0)
    cm.restore_state(s, h)
    assert s.num_computed == 3
    assert (cm.recurrent[0][s.state_slot] == 1.5).all() and (cm.conv[0][s.state_slot] == -2).all()
    # snapshot 是複本，不會跟著 slot 變
    cm.recurrent[0][s.state_slot].fill_(0)
    assert (h.recurrent[0] == 1.5).all()


def test_restore_checks():
    cm = manager()
    s = Sequence([1])
    with pytest.raises(ValueError, match="slot"):
        cm.snapshot_state(s)
    cm.allocate(s, 1)
    s.num_computed = 1
    h = cm.snapshot_state(s)
    other = Sequence([1])
    cm.allocate(other, 1)
    with pytest.raises(ValueError, match="已經算過"):
        cm.restore_state(other, h)  # other 還沒算過任何位置，KV 是空的
