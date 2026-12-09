"""單一 sequence 的 greedy decode，M1 驗收用（對 HF golden 的 greedy 輸出）。

M2 的 engine loop 與 Sampler 會取代這個檔案。argmax 的做法照 HF `generate()`：logits 轉 fp32 後取
argmax，同分時取 index 最小的（torch.argmax 的定義）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from engine.cache.contiguous import SequenceCache
from engine.core.sequence import Batch


@torch.inference_mode()
def greedy(
    model,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    eos_ids: Sequence[int] = (),
    stop_at_eos: bool = True,
    on_logits: Callable[[torch.Tensor], None] | None = None,
) -> list[int]:
    """on_logits：每一步取 argmax 之前，把該步的 logits（fp32、[vocab]）交給它。layerdiff 用來看分歧點的差距。"""
    cache = SequenceCache.for_model(model, len(prompt_ids) + max_new_tokens)
    hidden = model.forward(Batch.single(prompt_ids, 0, True, model.device), cache)
    out: list[int] = []
    pos = len(prompt_ids)
    while len(out) < max_new_tokens:
        logits = model.logits(hidden).float()[-1]
        if on_logits is not None:
            on_logits(logits.cpu())
        token = int(logits.argmax())
        out.append(token)
        if stop_at_eos and token in eos_ids:
            break
        if len(out) == max_new_tokens:
            break
        hidden = model.forward(Batch.single([token], pos, False, model.device), cache)
        pos += 1
    return out
