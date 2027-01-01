"""Engine loop：Scheduler 組 batch → model forward → Sampler → Scheduler.commit（計畫第 4 節）。

單一 thread、同步執行。M3 的 server 會在另一條 thread 呼叫 `step()`，API 用 asyncio。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from time import monotonic

import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.prefix import ExactPromptStore, PrefixStore
from engine.core.sampler import Sampler
from engine.core.scheduler import Scheduler, SchedulerConfig
from engine.core.sequence import Batch, SamplingParams, Sequence

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineConfig:
    num_kv_blocks: int
    block_size: int = 16
    num_state_slots: int | None = None  # 預設等於 max_num_seqs
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    seed: int | None = None  # 沒有 seed 的 request 共用的亂數來源
    eos_token_ids: tuple[int, ...] | None = (
        None  # 預設用模型 config 的；server 會加上 tokenizer 的 eos
    )

    prefix_entries: int = 0
    prefix_interval: int = 256

    @property
    def slots(self) -> int:
        return self.scheduler.max_num_seqs if self.num_state_slots is None else self.num_state_slots


class LLMEngine:
    def __init__(self, model, config: EngineConfig):
        alignment = getattr(model, "prefill_alignment", 1)
        if type(config.prefix_entries) is not int or config.prefix_entries < 0:
            raise ValueError("prefix_entries must be a nonnegative integer")
        exact = config.prefix_entries and model.dtype != torch.float32
        if config.prefix_entries:
            stride = config.prefix_interval
            if (
                type(stride) is not int
                or stride <= 0
                or stride > config.scheduler.max_num_batched_tokens
                or stride % alignment
                or config.block_size <= 0
                or stride % config.block_size
            ):
                raise ValueError(
                    "prefix_interval must fit the budget and align with model and block"
                )
            if exact and not getattr(model, "request_local", False):
                raise ValueError("low precision prefix caching requires request_local=True")
            # Identical chunk boundaries on a miss and when resuming a saved prefix.
            if exact:
                # Changing prefill shapes changed BF16 answers even on a miss.
                # Preserve the original prompt geometry and replay only exact inputs.
                if config.scheduler.chunked_prefill:
                    raise ValueError("low precision prefix caching cannot use chunked prefill")
            else:
                config = replace(
                    config,
                    scheduler=replace(
                        config.scheduler, chunked_prefill=True, max_num_batched_tokens=stride
                    ),
                )
        if config.scheduler.chunked_prefill and config.scheduler.max_num_batched_tokens % alignment:
            raise ValueError(
                f"chunked prefill requires max_num_batched_tokens divisible by {alignment}"
            )
        self.model = model
        self.config = config
        manager = getattr(model, "cache_manager_cls", PagedCacheManager)
        self.cache = manager(
            model.cache_spec,
            num_blocks=config.num_kv_blocks,
            block_size=config.block_size,
            num_slots=config.slots,
            device=model.device,
        )
        if config.prefix_entries:
            store = ExactPromptStore if exact else PrefixStore
            store(self.cache, interval=config.prefix_interval, max_entries=config.prefix_entries)
        self.scheduler = Scheduler(
            config.scheduler,
            self.cache,
            eos_token_ids=tuple(
                model.cfg.eos_token_ids if config.eos_token_ids is None else config.eos_token_ids
            ),
            device=model.device,
        )
        self.sampler = Sampler(seed=config.seed, device=model.device)
        self.num_steps = 0
        self.last_step_ran = False
        self.last_batch: list[Sequence] = []
        self.last_batch_scheduled_at: float | None = None

    def validate(self, seq: Sequence) -> None:
        """只看設定的檢查（token id 範圍、長度），不改任何狀態。不通過丟 ValueError。"""
        vocab = self.model.cfg.vocab_size
        if min(seq.prompt_ids) < 0 or max(seq.prompt_ids) >= vocab:
            raise ValueError(f"prompt 有超出詞表（0..{vocab - 1}）的 token id")
        self.scheduler.validate(seq)

    def _prepare_request(
        self, prompt_ids: list[int], params: SamplingParams | None = None
    ) -> Sequence:
        seq = Sequence(prompt_ids, params or SamplingParams())
        self.validate(seq)
        if seq.sampling.seed is not None:
            seq.generator = torch.Generator(device=self.model.device).manual_seed(seq.sampling.seed)
        return seq

    def add_request(self, prompt_ids: list[int], params: SamplingParams | None = None) -> Sequence:
        seq = self._prepare_request(prompt_ids, params)
        self.scheduler.add(seq)
        return seq

    def abort(self, seq: Sequence) -> None:
        self.scheduler.abort([seq], "abort")

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def _restore_prefixes(self, batch: Batch) -> torch.Tensor:
        """M4-E 逐請求模式搶占後，依原本的 prefill 和逐步 decode 邊界重建快取。

        將 prompt 和既有輸出合在一次 prefill 會改變 BF16 的結果。暫用相同
        block 和 slot，只推進副本的計算位置，不重抽樣或重送已經產生的 token。
        同批可能還有新請求。依原順序各留最後一列，再由 step 一起取樣。
        """
        rows = []
        for seq in batch.seqs:
            cursor = replace(seq, output_ids=[])
            part = Batch.from_seqs([cursor], is_prefill=True, device=self.model.device)
            hidden = self.model.forward(part, self.cache.view(part))
            for token in seq.output_ids:
                cursor.num_computed = cursor.num_tokens
                cursor.output_ids.append(token)
                part = Batch.from_seqs([cursor], is_prefill=False, device=self.model.device)
                hidden = self.model.forward(part, self.cache.view(part))
            rows.append(hidden)
        return torch.cat(rows, dim=0)

    def _exact_prompts(self, batch: Batch, store: ExactPromptStore) -> torch.Tensor:
        """Keep the scheduled cursor unchanged until commit (including on hits)."""
        rows = []
        for seq in batch.seqs:
            if seq.output_ids:
                rows.append(
                    self._restore_prefixes(
                        Batch.from_seqs([seq], is_prefill=True, device=self.model.device)
                    )
                )
                continue
            cursor = replace(seq)
            row = store.restore_prompt(cursor)
            if row is None:
                part = Batch.from_seqs([cursor], is_prefill=True, device=self.model.device)
                row = self.model.forward(part, self.cache.view(part))
                cursor.num_computed = len(seq.prompt_ids)
                store.publish_prompt(cursor, row)
            else:
                seq.prefix_hit_tokens = cursor.num_computed
            # The cursor shares this sequence's slot and mutable block list.
            seq.shared_until = cursor.shared_until
            rows.append(row)
        return torch.cat(rows)

    @torch.inference_mode()
    def step(self) -> list[Sequence]:
        """跑一步，回傳這一步結束的 sequence。

        forward 或取樣出錯時，這個 batch 的 sequence 都以 finish_reason="error" 結束（它們的 GDN state 可能
        只更新了一部分），其他 sequence 不受影響。
        """
        batch = self.scheduler.schedule()
        self.last_step_ran = batch is not None
        self.last_batch = [] if batch is None else list(batch.seqs)
        self.last_batch_scheduled_at = monotonic() if self.last_batch else None
        if batch is None:
            return []
        self.num_steps += 1
        try:
            prefix = self.cache.prefix
            if prefix is not None and batch.is_prefill and not isinstance(prefix, ExactPromptStore):
                for seq in batch.seqs:
                    if seq.num_computed == 0 and not seq.output_ids:
                        hit = prefix.restore(seq)
                        if hit:
                            # Only split prompts have a full checkpoint plus a tail.
                            seq.prefix_hit_tokens = hit
                            batch = self.scheduler.resume_prefill(seq)
            if batch.is_prefill and isinstance(prefix, ExactPromptStore):
                hidden = self._exact_prompts(batch, prefix)
            elif (
                batch.is_prefill and self.scheduler.config.chunked_prefill and len(batch.seqs) == 1
            ):
                # A preempted sequence is restored in its original order. Decode
                # previously generated tokens without sampling or dispatching them.
                seq = batch.seqs[0]
                part = (
                    replace(batch, is_prefill=False)
                    if seq.num_computed >= len(seq.prompt_ids)
                    else batch
                )
                hidden = self.model.forward(part, self.cache.view(part))
            elif (
                batch.is_prefill
                and getattr(self.model, "request_local", False)
                and any(seq.output_ids for seq in batch.seqs)
            ):
                hidden = self._restore_prefixes(batch)
            else:
                hidden = self.model.forward(batch, self.cache.view(batch))
            if batch.partial_prefill:
                result = self.scheduler.commit(batch, [[]])
                seq = batch.seqs[0]
                if prefix is not None and not seq.output_ids and not seq.finished:
                    prefix.publish(seq)
                return result
            logits = self.model.logits(hidden).float()
            tokens = self.sampler(logits, batch.seqs)
        except BaseException as exc:
            # 中斷（KeyboardInterrupt、取消）也一樣：GDN state 已經部分更新，這些 sequence 不能再跑
            log.exception(
                "step %d 失敗，結束這個 batch 的 %d 條 sequence", self.num_steps, len(batch.seqs)
            )
            self.scheduler.abort(batch.seqs, "error", exc)
            if not isinstance(exc, Exception):
                raise
            return list(batch.seqs)
        return self.scheduler.commit(batch, [[t] for t in tokens])

    def generate(
        self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams] | None = None
    ) -> list[Sequence]:
        """一次加入全部 prompt，跑到全部結束，照輸入順序回傳。"""
        if not isinstance(params, list):
            params = [params or SamplingParams()] * len(prompts)
        seqs = [self._prepare_request(p, sp) for p, sp in zip(prompts, params, strict=True)]
        for seq in seqs:
            self.scheduler.add(seq)
        while self.has_unfinished():
            self.step()
            if not self.last_step_ran:
                # 有 sequence 沒結束卻排不出 batch：只會發生在 cache 被 engine 以外的人佔走時
                raise RuntimeError("還有 sequence 沒結束，但 Scheduler 排不出 batch")
        return seqs
