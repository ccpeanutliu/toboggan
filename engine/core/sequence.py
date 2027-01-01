"""Sequence、SamplingParams 與 Batch（計畫第 5 節的介面）。

Sequence 由 Scheduler 管理狀態；CacheManager 只動 `kv_blocks` 與 `state_slot`；model file 只看 Batch。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Literal

import torch

# 照 vLLM v0.35.0 的 vllm/sampling_params.py：temperature 小於 SAMPLING_EPS 是 greedy；
# 0 < temperature < MIN_TEMPERATURE 會被調成 MIN_TEMPERATURE（太小會在 softmax 產生 nan 或 inf），所以只有 0 是 greedy
SAMPLING_EPS = 1e-5
MIN_TEMPERATURE = 1e-2


@dataclass(frozen=True)
class SamplingParams:
    """一個 request 的取樣參數。欄位與語意照 vLLM 的 SamplingParams；這裡只有計畫第 7 節列出的欄位。

    預設值是 vLLM 的預設值（temperature 1.0、不做 top-k/top-p）。模型建議的預設值
    （generation_config.json）由 M3 的 API 層決定要不要套用，不在這裡。
    """

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 或 -1 代表不限制
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    max_tokens: int = 16
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        errors = []
        if not self.temperature >= 0:
            errors.append(f"temperature 必須 >= 0，收到 {self.temperature}")
        if not 0 < self.top_p <= 1:
            errors.append(f"top_p 必須在 (0, 1]，收到 {self.top_p}")
        if self.top_k < -1:
            errors.append(f"top_k 必須是 -1、0 或正整數，收到 {self.top_k}")
        if not 0 <= self.min_p <= 1:
            errors.append(f"min_p 必須在 [0, 1]，收到 {self.min_p}")
        if not -2 <= self.presence_penalty <= 2:
            errors.append(f"presence_penalty 必須在 [-2, 2]，收到 {self.presence_penalty}")
        if not self.repetition_penalty > 0:
            errors.append(f"repetition_penalty 必須 > 0，收到 {self.repetition_penalty}")
        if self.max_tokens < 1:
            errors.append(f"max_tokens 必須 >= 1，收到 {self.max_tokens}")
        if errors:
            raise ValueError("；".join(errors))
        object.__setattr__(self, "stop_token_ids", tuple(self.stop_token_ids))
        if 0 < self.temperature < MIN_TEMPERATURE:
            object.__setattr__(self, "temperature", MIN_TEMPERATURE)
        if self.seed == -1:
            object.__setattr__(self, "seed", None)

    @property
    def greedy(self) -> bool:
        return self.temperature < SAMPLING_EPS

    @property
    def uses_penalties(self) -> bool:
        return self.presence_penalty != 0.0 or self.repetition_penalty != 1.0


Status = Literal["waiting", "running", "finished"]
_ids = itertools.count()


@dataclass(eq=False)
class Sequence:
    prompt_ids: list[int]
    sampling: SamplingParams = field(default_factory=SamplingParams)
    seq_id: int = field(default_factory=lambda: next(_ids))
    output_ids: list[int] = field(default_factory=list)
    num_computed: int = 0  # 已經進過 forward、寫進 cache 的 token 數
    kv_blocks: list[int] = field(default_factory=list)  # CacheManager 配的 paged KV block
    state_slot: int | None = None  # CacheManager 配的 GDN state slot
    status: Status = "waiting"
    finish_reason: str | None = None  # "stop"、"length"、"abort"、"error"
    error: BaseException | None = None
    num_preemptions: int = 0
    generator: torch.Generator | None = None  # 有 seed 時由 engine 建立
    prefix_hit_tokens: int = field(default=0, init=False)
    shared_until: int = field(default=0, init=False)  # immutable KV lower bound until free
    prefix_scope: str = "default"  # trusted engine caller, never from HTTP payload

    def __post_init__(self) -> None:
        self.prompt_ids = list(self.prompt_ids)
        if not self.prompt_ids:
            raise ValueError("prompt 至少要有一個 token")

    @property
    def token_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def num_uncomputed(self) -> int:
        """下一次 forward 要送進去的 token 數：prefill 時是整段（被搶占後是 prompt 加已產生的），decode 時是 1。"""
        return self.num_tokens - self.num_computed

    @property
    def finished(self) -> bool:
        return self.status == "finished"


@dataclass
class Batch:
    input_ids: torch.Tensor  # [total_tokens]，所有 sequence 攤平
    positions: torch.Tensor  # [total_tokens]
    cu_seqlens: torch.Tensor  # [num_seqs + 1]，每條 sequence 在攤平後的邊界
    is_prefill: bool
    seqs: list[Sequence] = field(default_factory=list)  # Scheduler 組的 batch 才有；model 不看

    @property
    def partial_prefill(self) -> bool:
        """Only an oversized prompt or a preempted request is split, one at a time."""
        return (
            self.is_prefill
            and len(self.seqs) == 1
            and self.num_tokens < self.seqs[0].num_uncomputed
        )

    @property
    def num_seqs(self) -> int:
        return self.cu_seqlens.numel() - 1

    @property
    def num_tokens(self) -> int:
        return self.input_ids.numel()

    @classmethod
    def single(cls, token_ids, start: int, is_prefill: bool, device=None) -> Batch:
        """單一 sequence：token_ids 是位置 start 開始的 token。M1 的工具（greedy、layerdiff）用。"""
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=device).reshape(-1)
        n = ids.numel()
        if n == 0:
            raise ValueError("Batch 至少要有一個 token")
        return cls(
            input_ids=ids,
            positions=torch.arange(start, start + n, dtype=torch.long, device=ids.device),
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32, device=ids.device),
            is_prefill=is_prefill,
        )

    @classmethod
    def from_seqs(cls, seqs: list[Sequence], is_prefill: bool, device=None) -> Batch:
        """每條 sequence 送 `token_ids[num_computed:]`，位置從 num_computed 開始。"""
        if not seqs:
            raise ValueError("Batch 至少要有一條 sequence")
        ids: list[int] = []
        pos: list[int] = []
        cu = [0]
        for s in seqs:
            new = s.token_ids[s.num_computed :]
            if not new:
                raise ValueError(f"sequence {s.seq_id} 沒有要計算的 token")
            if not is_prefill and len(new) != 1:
                raise ValueError(
                    f"decode batch 每條 sequence 只能有 1 個 token，{s.seq_id} 有 {len(new)} 個"
                )
            ids += new
            pos += range(s.num_computed, s.num_tokens)
            cu.append(len(ids))
        return cls(
            input_ids=torch.tensor(ids, dtype=torch.long, device=device),
            positions=torch.tensor(pos, dtype=torch.long, device=device),
            cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=device),
            is_prefill=is_prefill,
            seqs=list(seqs),
        )
