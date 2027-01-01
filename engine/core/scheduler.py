"""Scheduler：決定每一步跑哪些 sequence（計畫第 5 節：add、schedule、commit）。

規則：
- 一次只回 prefill 或 decode 其中一種 batch。已有 running sequence 且可繼續 decode 時，最多只先放一次
  prefill batch，下一步就輪到 decode（兩邊都能跑時輪流，只有一邊能跑就直接排，不浪費步數）。
- Admission control：先向 CacheManager 確認空間（KV block 與 state slot）才讓 sequence 進 running；
  放不下就留在 waiting，照到達順序，不跳過前面的。確認時多留下一次 decode 要用的 block，
  避免剛 prefill 完的 sequence 下一步就被搶占（反覆 prefill 又搶占）。
- Decode 前每條 running sequence 要能再寫一個位置。block 不夠時搶占最後進來的 running sequence
  （recompute：歸還它的 block 與 slot，放回 waiting 最前面，之後連同已產生的 token 重新 prefill）。
- 建構時確認 max_model_len 個位置放得進整個 KV pool；add 時確認 prompt 比 max_model_len 短
  （output 到 max_model_len 就以 "length" 結束）。所以任何一條 sequence 單獨都跑得完，搶占一定能讓
  剩下的 sequence 繼續前進。
- 預設可單獨處理超過預算的長輸入。選用 chunked_prefill 時，整條預留 KV、每步只讀取一段，
  並讓既有 decode 穿插執行。搶占後先依原分段恢復 prompt，再逐步恢復已產生的輸出。

只看 CacheSpec 換算出來的數字（block 與 slot），不知道模型架構。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from engine.cache.manager import PagedCacheManager
from engine.core.sequence import Batch, Sequence


@dataclass(frozen=True)
class SchedulerConfig:
    max_num_seqs: int = 32  # 同時在 running 的 sequence 上限
    # 開啟分段時是每次 prefill 的上限，否則只是併批預算。
    max_num_batched_tokens: int = 8192
    max_model_len: int = 4096  # prompt 加 output 的位置上限

    chunked_prefill: bool = False

    def __post_init__(self) -> None:
        if min(self.max_num_seqs, self.max_num_batched_tokens, self.max_model_len) < 1:
            raise ValueError("SchedulerConfig 的欄位都必須 >= 1")


class Scheduler:
    def __init__(
        self,
        config: SchedulerConfig,
        cache: PagedCacheManager,
        eos_token_ids: tuple[int, ...] = (),
        device=None,
    ):
        if cache.blocks_for(config.max_model_len) > cache.num_blocks:
            raise ValueError(
                f"KV pool 只有 {cache.num_blocks} 個 block（每個 {cache.block_size} 個位置），"
                f"放不下一條 max_model_len={config.max_model_len} 的 sequence"
            )
        self.config = config
        self.cache = cache
        self.eos_token_ids = tuple(eos_token_ids)
        self.device = device
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self._partial: Sequence | None = None
        self._prefer_decode = (
            False  # 剛在已有 running sequence 時先跑過一次 prefill，下一步讓 decode 先跑
        )

    # ---- 介面 ----

    def validate(self, seq: Sequence) -> None:
        """只看設定的檢查，不改狀態。"""
        limit = self.config.max_model_len
        if seq.num_tokens >= limit:
            raise ValueError(
                f"prompt 有 {seq.num_tokens} 個 token，max_model_len 是 {limit}，沒有空間產生 output"
            )

    def add(self, seq: Sequence) -> None:
        self.validate(seq)
        if seq in self.waiting or seq in self.running:
            raise ValueError(f"sequence {seq.seq_id} 已經在 Scheduler 裡")
        if (
            seq.status != "waiting"
            or seq.num_computed
            or seq.kv_blocks
            or seq.state_slot is not None
        ):
            raise ValueError(f"sequence {seq.seq_id} 不是新的 sequence")
        self.waiting.append(seq)

    def schedule(self) -> Batch | None:
        if self._prefer_decode:
            batch = self._schedule_decode()
            self._prefer_decode = False
            if batch is not None:
                return batch
        had_running = bool(self.running)
        batch = self._schedule_prefill()
        if batch is not None:
            self._prefer_decode = had_running
            return batch
        batch = self._schedule_decode()
        if batch is not None:
            self._prefer_decode = False
        return batch

    def commit(self, batch: Batch, new_tokens: list[list[int]]) -> list[Sequence]:
        """forward 與取樣完成後呼叫：更新每條 sequence，回傳這一步結束的 sequence（block 與 slot 已歸還）。"""
        if len(new_tokens) != len(batch.seqs):
            raise ValueError(
                f"batch 有 {len(batch.seqs)} 條 sequence，收到 {len(new_tokens)} 組 token"
            )
        starts = batch.positions[batch.cu_seqlens[:-1].long()].tolist()
        for seq, start in zip(batch.seqs, starts, strict=True):  # 先全部檢查，避免只 commit 一半
            if seq.finished:
                continue  # schedule 之後被 abort 的，結果丟掉
            if seq.status != "running":
                raise ValueError(
                    f"sequence {seq.seq_id} 不在 running（{seq.status}），這個 batch 不能 commit"
                )
            if start != seq.num_computed:
                raise ValueError(
                    f"sequence {seq.seq_id} 已經不在這個 batch 的位置（重複 commit？）"
                )
        if batch.partial_prefill:
            seq = batch.seqs[0]
            if not seq.finished:
                if seq is not self._partial or new_tokens != [[]]:
                    raise ValueError("intermediate prefill cannot emit tokens")
                seq.num_computed += batch.num_tokens
            return []
        if self._partial is not None and self._partial in batch.seqs:
            self._partial = None
        finished = []
        for seq, tokens in zip(batch.seqs, new_tokens, strict=True):
            if seq.finished:
                continue
            seq.num_computed = seq.num_tokens
            for t in tokens:
                seq.output_ids.append(t)
                reason = self._stop_reason(seq, t)
                if reason is not None:
                    self._finish(seq, reason)
                    finished.append(seq)
                    break
        return finished

    # ---- 其他 ----

    def abort(
        self, seqs: list[Sequence], reason: str = "abort", error: BaseException | None = None
    ) -> None:
        for seq in seqs:
            if seq.finished:
                continue
            if seq in self.waiting:
                self.waiting.remove(seq)
            seq.error = error
            self._finish(seq, reason)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _stop_reason(self, seq: Sequence, token: int) -> str | None:
        p = seq.sampling
        if not p.ignore_eos and token in self.eos_token_ids:
            return "stop"
        if token in p.stop_token_ids:
            return "stop"
        if len(seq.output_ids) >= p.max_tokens or seq.num_tokens >= self.config.max_model_len:
            return "length"
        return None

    def _finish(self, seq: Sequence, reason: str) -> None:
        if self._partial is seq:
            self._partial = None
        self.cache.free(seq)
        if seq in self.running:
            self.running.remove(seq)
        if not self.running:
            self._prefer_decode = False  # 沒有 running sequence 時清除偏好，避免影響下一段工作
        seq.status = "finished"
        seq.finish_reason = reason

    def _next_decode_blocks(self, seq: Sequence) -> int:
        """running 的 seq 下一次 decode（寫位置 num_tokens - 1）還要幾個 block。"""
        return max(0, self.cache.blocks_for(seq.num_tokens) - len(seq.kv_blocks))

    def resume_prefill(self, seq: Sequence) -> Batch:
        if self._partial is not seq or not 0 < seq.num_computed < len(seq.prompt_ids):
            raise RuntimeError("invalid resumed prefill")
        return self._chunk(seq)

    def _chunk(self, seq: Sequence) -> Batch:
        # Use the same cursor and KV/state slot as normal prefill. Rebuilding
        # existing output tokens must preserve their original decode boundaries.
        start = seq.num_computed
        if start < len(seq.prompt_ids):
            end = min(start + self.config.max_num_batched_tokens, len(seq.prompt_ids))
            ids = seq.prompt_ids[start:end]
        else:
            ids = [seq.output_ids[start - len(seq.prompt_ids)]]
        batch = Batch.single(ids, start, is_prefill=True, device=self.device)
        batch.seqs = [seq]
        return batch

    def _schedule_prefill(self) -> Batch | None:
        if self._partial is not None:
            return self._chunk(self._partial)
        cfg = self.config
        cache = self.cache
        # 新的 sequence 進來後，下一次 decode 不能因為它而需要搶占：
        # 留下 running 的 sequence 下一步要用的 block，新的 sequence 也要多算它第一次 decode 的位置
        budget = cache.num_free_blocks - sum(self._next_decode_blocks(r) for r in self.running)
        picked: list[Sequence] = []
        tokens = 0
        while self.waiting and len(self.running) + len(picked) < cfg.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_uncomputed
            split = cfg.chunked_prefill and (n > cfg.max_num_batched_tokens or bool(seq.output_ids))
            if picked and (split or tokens + n > cfg.max_num_batched_tokens):
                break
            need = cache.blocks_for(seq.num_tokens + 1) - len(seq.kv_blocks)
            if cache.prefix is not None and cache.num_free_slots and need > budget:
                before = cache.num_free_blocks
                cache.prefix.make_room(before + need - budget)
                budget += cache.num_free_blocks - before
            if cache.num_free_slots == 0 or need > budget:
                break
            cache.allocate(seq, n)
            budget -= need
            self.waiting.popleft()
            if split:
                seq.status = "running"
                self.running.append(seq)
                self._partial = seq
                return self._chunk(seq)
            picked.append(seq)
            tokens += n
        if not picked:
            return None
        for seq in picked:
            seq.status = "running"
        self.running.extend(picked)
        return Batch.from_seqs(picked, is_prefill=True, device=self.device)

    def _schedule_decode(self) -> Batch | None:
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            if seq is self._partial:
                i += 1
                continue
            if self.cache.prefix is not None and not self.cache.can_admit(seq, 1):
                self.cache.prefix.make_room(self.cache.blocks_needed(seq, 1))
            while not self.cache.can_admit(seq, 1):
                victim = self.running[-1]
                self._preempt(victim)
                if victim is seq:
                    break
            else:
                self.cache.allocate(seq, 1)
                i += 1
        ready = [s for s in self.running if s is not self._partial]
        if not ready:
            return None
        return Batch.from_seqs(ready, is_prefill=False, device=self.device)

    def _preempt(self, seq: Sequence) -> None:
        if self._partial is seq:
            self._partial = None
        self.cache.free(seq)
        self.running.remove(seq)
        seq.num_computed = 0
        seq.status = "waiting"
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)
