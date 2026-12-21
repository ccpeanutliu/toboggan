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


def test_sustained_prefill_arrivals_do_not_starve_decode():
    """兩個 slot 下持續湧入 1-token 短請求，長對話的 decode 間隔有上界且能如期完成。"""
    s = make(blocks=16, bs=4, slots=2, max_num_seqs=2, max_model_len=32)
    chat = seq(4, max_tokens=8)
    s.add(chat)
    batch, done = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [chat]
    assert len(chat.output_ids) == 1 and not done

    short_jobs: list[Sequence] = []
    completed_shorts = 0
    shorts_before_chat_done = 0
    chat_finish_step: int | None = None
    max_prefill_streak = 0
    prefill_streak = 0

    for step in range(1, 65):
        job = seq(1, max_tokens=1)
        short_jobs.append(job)
        s.add(job)
        chat_was_running = chat in s.running
        batch, done = run_step(s)
        assert batch is not None
        if chat_was_running:
            if batch.is_prefill:
                prefill_streak += 1
                max_prefill_streak = max(max_prefill_streak, prefill_streak)
            else:
                prefill_streak = 0
        for finished_seq in done:
            if finished_seq is chat:
                chat_finish_step = step
            else:
                completed_shorts += 1
                if chat_finish_step is None:
                    shorts_before_chat_done += 1

    assert chat.finished and chat.finish_reason == "length"
    assert len(chat.output_ids) == 8
    assert chat_finish_step == 14
    assert max_prefill_streak == 1
    assert shorts_before_chat_done > 0

    drain_steps = 0
    while s.has_unfinished():
        batch, done = run_step(s)
        assert batch is not None
        completed_shorts += sum(1 for x in done if x is not chat)
        drain_steps += 1
        assert drain_steps < 64

    assert completed_shorts == len(short_jobs)
    assert all(j.finished for j in short_jobs)
    assert s.schedule() is None
    s.cache.check_idle()


def test_fairness_resets_after_idle_and_abort():
    """abort 或自然跑完進入閒置後，不殘留上一輪的 decode 偏好狀態。"""
    s = make(max_num_seqs=4, slots=4)
    a, b = seq(2, max_tokens=5), seq(2, max_tokens=5)
    s.add(a)
    run_step(s)
    s.add(b)
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [b]
    # 此時剛在已有 running 時做過一次 prefill，全部 abort 後狀態應歸零
    s.abort([a, b])
    assert not s.has_unfinished() and s.schedule() is None
    s.cache.check_idle()

    c, d, e = seq(2, max_tokens=5), seq(2, max_tokens=5), seq(2, max_tokens=5)
    s.add(c)
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [c]
    s.add(d)
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [d]
    s.add(e)
    batch, _ = run_step(s)
    assert batch is not None and not batch.is_prefill and batch.seqs == [c, d]
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [e]
    while s.has_unfinished():
        run_step(s, token=EOS)
    s.cache.check_idle()

    # 自然跑完進入閒置後，下一段工作同樣允許在已有 running 時先放一次 prefill
    p, q = seq(2, max_tokens=4), seq(2, max_tokens=4)
    s.add(p)
    run_step(s)
    s.add(q)
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [q]
    s.abort([p, q])
    s.cache.check_idle()


def test_no_admission_room_falls_back_to_decode_without_wasting_step():
    """waiting 有請求但 slot 已滿時，直接排 decode 不浪費步數，有空位後立刻 prefill。"""
    s = make(blocks=8, bs=4, slots=2, max_num_seqs=2, max_model_len=32)
    a, b, c = seq(4, max_tokens=3), seq(4, max_tokens=3), seq(2, max_tokens=2)
    s.add(a)
    s.add(b)
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [a, b]
    s.add(c)
    batch, _ = run_step(s)
    assert batch is not None and not batch.is_prefill and batch.seqs == [a, b]
    batch, done = run_step(s)
    assert batch is not None and not batch.is_prefill and done == [a, b]
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [c]
    batch, done = run_step(s)
    assert batch is not None and not batch.is_prefill and done == [c]
    assert s.schedule() is None
    s.cache.check_idle()


def test_max_num_batched_tokens_is_soft_prefill_packing_budget():
    """max_num_batched_tokens 為軟性併批預算：超長單條可單獨執行，其餘照 FIFO 與總量上限併批。"""
    # 17 token prompt 對預算 4：單獨成批，不併入第二條；後續短請求依正常總量上限併批
    s = make(blocks=16, bs=4, slots=4, max_num_seqs=4, max_num_batched_tokens=4, max_model_len=32)
    oversized = seq(17, max_tokens=2)
    small1, small2, small3 = seq(2, max_tokens=2), seq(2, max_tokens=2), seq(1, max_tokens=2)
    for x in (oversized, small1, small2, small3):
        s.add(x)
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [oversized]
    assert batch.num_tokens == 17
    assert list(s.waiting) == [small1, small2, small3]
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [small1, small2]
    assert batch.num_tokens == 4
    assert list(s.waiting) == [small3]
    batch, done = run_step(s)
    assert batch is not None and not batch.is_prefill and done == [oversized, small1, small2]
    batch, _ = run_step(s)
    assert batch is not None and batch.is_prefill and batch.seqs == [small3]
    batch, done = run_step(s)
    assert batch is not None and not batch.is_prefill and done == [small3]
    s.cache.check_idle()

    # FIFO 順序：前面是短請求、後面是超長請求時不插隊，超長請求輪到時單獨成批
    s2 = make(blocks=16, bs=4, slots=4, max_num_seqs=4, max_num_batched_tokens=4, max_model_len=32)
    first, oversized2, third = seq(2, max_tokens=3), seq(17, max_tokens=2), seq(1, max_tokens=2)
    for x in (first, oversized2, third):
        s2.add(x)
    batch, _ = run_step(s2)
    assert batch is not None and batch.is_prefill and batch.seqs == [first]
    assert list(s2.waiting) == [oversized2, third]
    batch, _ = run_step(s2)
    assert batch is not None and batch.is_prefill and batch.seqs == [oversized2]
    assert batch.num_tokens == 17 and list(s2.waiting) == [third]
    batch, done = run_step(s2)
    assert batch is not None and not batch.is_prefill and done == [oversized2]
    batch, _ = run_step(s2)
    assert batch is not None and batch.is_prefill and batch.seqs == [third]
    while s2.has_unfinished():
        run_step(s2)
    s2.cache.check_idle()

    # 搶占後的 recompute 若超過預算，同樣允許單獨重新 prefill，不併入後面的請求
    s3 = make(blocks=4, bs=4, slots=4, max_num_seqs=4, max_num_batched_tokens=4, max_model_len=16)
    a, b = seq(3, max_tokens=10), seq(3, max_tokens=10)
    s3.add(a)
    s3.add(b)
    run_step(s3)
    run_step(s3)
    steps = 0
    while not b.num_preemptions:
        run_step(s3)
        steps += 1
        assert steps < 20
    recompute_tokens = b.num_tokens
    c = seq(1, max_tokens=2)
    s3.add(c)
    s3.abort([a])
    batch, _ = run_step(s3)
    assert batch is not None and batch.is_prefill and batch.seqs == [b]
    assert batch.num_tokens == recompute_tokens and batch.num_tokens > 4
    assert list(s3.waiting) == [c]
    s3.abort([b, c])
    s3.cache.check_idle()
