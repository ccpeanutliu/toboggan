"""Scheduler：admission control、batch 的組法、結束條件、搶占。不跑 model，token 由測試給。"""

from __future__ import annotations

import pytest
import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.spec import CacheSpec, StateShape
from engine.core.scheduler import Scheduler, SchedulerConfig
from engine.core.sequence import Batch, SamplingParams, Sequence

SPEC = CacheSpec(
    kv_layers=[1],
    kv_heads=1,
    head_dim=2,
    kv_dtype=torch.float32,
    state_shapes=[StateShape(0, (2, 3), torch.float32, (1, 2, 2), torch.float32)],
)
EOS = 99


def make(blocks=16, bs=4, slots=4, **cfg) -> Scheduler:
    cfg = {"max_num_seqs": 4, "max_num_batched_tokens": 64, "max_model_len": 32} | cfg
    cm = PagedCacheManager(SPEC, num_blocks=blocks, block_size=bs, num_slots=slots)
    return Scheduler(SchedulerConfig(**cfg), cm, eos_token_ids=(EOS,))


def seq(n, **sp) -> Sequence:
    return Sequence(
        list(range(1, n + 1)), SamplingParams(temperature=0, **({"max_tokens": 100} | sp))
    )


def run_step(s: Scheduler, token=7) -> tuple[Batch | None, list[Sequence]]:
    batch = s.schedule()
    if batch is None:
        return None, []
    return batch, s.commit(batch, [[token]] * len(batch.seqs))


def test_prefill_first_then_decode():
    s = make()
    a, b = seq(3), seq(5)
    s.add(a)
    s.add(b)
    batch, _ = run_step(s)
    assert batch.is_prefill and batch.seqs == [a, b]
    assert batch.input_ids.tolist() == [1, 2, 3, 1, 2, 3, 4, 5]
    assert batch.positions.tolist() == [0, 1, 2, 0, 1, 2, 3, 4]
    assert batch.cu_seqlens.tolist() == [0, 3, 8]
    assert a.num_computed == 3 and a.output_ids == [7]
    batch, _ = run_step(s)
    assert not batch.is_prefill and batch.input_ids.tolist() == [7, 7]
    assert batch.positions.tolist() == [3, 5]
    c = seq(2)
    s.add(c)
    batch, _ = run_step(s)
    assert batch.is_prefill and batch.seqs == [c]  # 新來的先 prefill


def test_limits_on_seqs_and_tokens():
    s = make(max_num_seqs=2, max_num_batched_tokens=6)
    seqs = [seq(4), seq(4), seq(1)]
    for x in seqs:
        s.add(x)
    batch, _ = run_step(s)
    assert batch.seqs == seqs[:1]  # 4 + 4 > 6
    batch, _ = run_step(s)
    assert batch.seqs == seqs[1:2]
    batch, _ = run_step(s)
    assert not batch.is_prefill  # max_num_seqs=2，第三條要等
    # 比 max_num_batched_tokens 長的 prompt 單獨成一個 batch
    s2 = make(max_num_batched_tokens=4)
    long = seq(10)
    s2.add(long)
    s2.add(seq(1))
    batch, _ = run_step(s2)
    assert batch.seqs == [long]


def test_admission_waits_for_space_in_arrival_order():
    s = make(blocks=8, bs=4, slots=2, max_model_len=32)
    a, b, c = seq(20), seq(9), seq(1)  # a 用 6 個 block（含下一步 decode 的位置），b 要 3 個
    for x in (a, b, c):
        s.add(x)
    batch, _ = run_step(s)
    assert batch.seqs == [a]  # b 放不下，c 不會插隊
    assert list(s.waiting) == [b, c]
    s.abort([a])
    batch, _ = run_step(s)
    assert batch.seqs == [b, c]


def test_stop_conditions():
    s = make(max_model_len=8, max_num_seqs=5, slots=5)
    eos, stop, ignore, length, ctx = (
        seq(2),
        seq(2, stop_token_ids=[7]),
        seq(2, ignore_eos=True, max_tokens=3),
        seq(2, max_tokens=2),
        seq(5),
    )
    for x in (eos, stop, ignore, length, ctx):
        s.add(x)
    batch = s.schedule()
    done = s.commit(batch, [[EOS], [7], [EOS], [1], [1]])
    assert done == [eos, stop]
    assert eos.finish_reason == "stop" and stop.finish_reason == "stop"
    assert eos.state_slot is None and eos.kv_blocks == []
    _, done = run_step(s, token=1)
    assert done == [length] and length.finish_reason == "length"
    _, done = run_step(s, token=1)
    assert done == [ignore, ctx]  # max_tokens=3；5 + 3 = max_model_len
    assert ignore.output_ids == [EOS, 1, 1] and ctx.finish_reason == "length"
    assert not s.has_unfinished()
    s.cache.check_idle()


def test_rejects_what_can_never_run():
    with pytest.raises(ValueError, match="max_model_len"):
        make(blocks=4, bs=4, max_model_len=32)
    s = make(max_model_len=8)
    with pytest.raises(ValueError, match="max_model_len"):
        s.add(seq(8))
    used = seq(1)
    used.num_computed = 1
    with pytest.raises(ValueError, match="不是新的"):
        s.add(used)


def test_preemption_recomputes_the_newest_sequence():
    s = make(blocks=8, bs=4, slots=4, max_model_len=32)
    a, b = seq(7), seq(7)
    s.add(a)
    s.add(b)
    run_step(s)  # 兩條都 prefill：各 2 個 block（含下一步）
    assert len(a.kv_blocks) == 2 and s.cache.num_free_blocks == 4
    steps = 0
    while not b.num_preemptions:
        batch, _ = run_step(s)
        steps += 1
        assert steps < 40
    # b 是最後進來的，被搶占：block 與 slot 已歸還，回到 waiting 最前面，之後連同 output 重新 prefill
    assert b.status == "waiting" and b.kv_blocks == [] and b.state_slot is None
    assert b.num_computed == 0 and s.waiting[0] is b
    assert a.status == "running"
    n_out = len(b.output_ids)
    s.abort([a])
    batch, _ = run_step(s)
    assert batch.is_prefill and batch.seqs == [b]
    assert batch.input_ids.tolist() == b.prompt_ids + [7] * n_out
    s.abort([b])
    s.cache.check_idle()


def test_admission_leaves_room_for_the_next_decode():
    # 只剩剛好放得下 prompt 的 block 時不收：收了下一步 decode 就得搶占它
    s = make(blocks=8, bs=4, slots=4, max_model_len=32)
    a = seq(16)
    s.add(a)
    run_step(s)
    assert len(a.kv_blocks) == 4
    b = seq(16)  # 要 4 個 block 放 prompt，加上第一次 decode 共 5 個；a 下一步還要 1 個
    s.add(b)
    batch, _ = run_step(s)
    assert not batch.is_prefill and batch.seqs == [a]
    assert s.num_preemptions == 0


def test_several_preemptions_keep_arrival_order():
    s = make(blocks=8, bs=4, slots=4, max_num_seqs=4, max_model_len=32)
    seqs = [seq(3) for _ in range(4)]
    for x in seqs:
        s.add(x)
    run_step(s)  # 4 條各 1 個 block，下一步不用新 block
    while not s.waiting:
        run_step(s)
    preempted = list(s.waiting)
    # 最後進來的先被搶占；被搶占的依到達順序排在 waiting 最前面
    assert preempted == sorted(preempted, key=lambda x: x.seq_id)
    assert preempted[-1] is seqs[-1]
    assert all(x in s.running for x in seqs[: 4 - len(preempted)])


def test_guards_against_misuse():
    s = make()
    a = seq(2)
    s.add(a)
    with pytest.raises(ValueError, match="已經在"):
        s.add(a)
    batch = s.schedule()
    s.commit(batch, [[7]])
    with pytest.raises(ValueError, match="重複 commit"):
        s.commit(batch, [[7]])
    # schedule 之後被 abort 的 sequence，commit 時結果丟掉
    batch = s.schedule()
    s.abort([a])
    assert s.commit(batch, [[7]]) == [] and a.output_ids == [7]
    s.cache.check_idle()
