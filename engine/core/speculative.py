"""Single-request greedy draft verification with private, reversible model state.

Use the same one-token target geometry as ordinary decode. This reference
verifies a whole proposal before committing its longest correct prefix. It
does not assume a multi-token prefill gives identical BF16 results.
"""

from dataclasses import dataclass

import torch

from engine.cache.manager import PagedCacheManager
from engine.cache.muse import MuseCacheManager
from engine.core.sequence import Batch, Sequence


@dataclass
class Verification:
    output_ids: list[int]
    finish_reason: str = "length"
    proposed: int = 0
    accepted: int = 0
    rounds: int = 0
    replayed: int = 0
    target_calls: int = 0


@torch.inference_mode()
def generate_speculative(
    model,
    prompt_ids,
    *,
    max_tokens,
    proposer=None,
    draft_length=0,
    stop_ids=(),
    block_size=16,
    packed=False,
):
    """Greedy only. Pass all desired stops (including EOS) explicitly.

    packed=True is a benchmark candidate only. It changes BF16 geometry
    and must be checked against the ordinary result before use.

    A successful round emits accepted tokens and, if space permits, one
    extra target token. Tentative tokens never leave this function. The
    proposer receives computed hidden rows plus the pending token in ids.
    """
    if type(packed) is not bool:
        raise ValueError("expected boolean packed")
    if any(type(n) is not int or n < 1 for n in (max_tokens, block_size)):
        raise ValueError("positive max_tokens and block_size required")
    if (
        type(draft_length) is not int
        or not 0 <= draft_length <= 3
        or (proposer is None) != (draft_length == 0)
    ):
        raise ValueError("use length 0 without a proposer or 1..3 with a proposer")

    def validate(tokens):
        if any(type(t) is not int or not 0 <= t < model.cfg.vocab_size for t in tokens):
            raise ValueError("invalid token id")

    seq = Sequence(list(prompt_ids))
    stops = tuple(stop_ids)
    validate(seq.prompt_ids)
    validate(stops)
    capacity = len(seq.prompt_ids) + max_tokens
    limit = getattr(model.cfg, "max_position_embeddings", None)
    if limit and capacity > limit:
        raise ValueError("requested generation exceeds context")
    manager = getattr(model, "cache_manager_cls", PagedCacheManager)
    cm = manager(
        model.cache_spec,
        num_blocks=(capacity + block_size - 1) // block_size,
        block_size=block_size,
        num_slots=1,
        device=model.device,
    )
    result = Verification([])

    def forward(prefill=False):
        batch = Batch.from_seqs([seq], is_prefill=prefill, device=model.device)
        h = model.forward(batch, cm.view(batch), all_positions=prefill and proposer is not None)
        seq.num_computed = seq.num_tokens
        result.target_calls += 1
        return h

    def choose(h):
        return int(model.logits(h[-1:]).float().argmax(-1).item())

    def emit(token):
        result.output_ids.append(token)
        if token in stops:
            result.finish_reason = "stop"
            return True
        return len(result.output_ids) == max_tokens

    cm.allocate(seq, capacity)
    try:
        hidden = forward(True)
        if emit(choose(hidden)):
            return result
        while True:
            seq.output_ids = result.output_ids.copy()
            if proposer is None:
                if emit(choose(forward())):
                    return result
                continue
            budget = min(draft_length, max_tokens - len(result.output_ids))
            drafts = proposer.propose(seq.token_ids, hidden, budget)
            if not isinstance(drafts, list) or not 1 <= len(drafts) <= budget:
                raise ValueError("invalid proposal length")
            validate(drafts)
            result.rounds += 1
            result.proposed += len(drafts)
            ring = isinstance(cm, MuseCacheManager)
            state = cm.save_prefix_state(seq) if ring else cm.snapshot_state(seq)
            # The first row consumes the previous pending token. Every
            # subsequent row consumes a guess and may have to be discarded.
            committed = len(result.output_ids) - 1
            if packed:
                seq.output_ids.extend(drafts)
                rows = list(forward(True).split(1))
            else:
                rows = [forward()]
                for guess in drafts:
                    seq.output_ids.append(guess)
                    rows.append(forward())
            for i, guess in enumerate(drafts):
                actual = choose(rows[i])
                if actual != guess:
                    if emit(actual):
                        return result
                    if ring:
                        cm.load_prefix_state(seq, state)
                    else:
                        cm.restore_state(seq, state)
                    # Rebuild only the authoritative branch. Never re-emit.
                    seq.output_ids = result.output_ids[:committed]
                    rows = []
                    for t in result.output_ids[committed:-1]:
                        seq.output_ids.append(t)
                        rows.append(forward())
                        result.replayed += 1
                    break
                result.accepted += 1
                if emit(actual):
                    return result
            else:
                if emit(choose(rows[-1])):
                    return result
            hidden = torch.cat([hidden, *rows])
    finally:
        cm.free(seq)
        cm.check_idle()
