"""M6-H1：用已知答案故意猜錯，檢查 GDN 與已繞回的滑動視窗。
測試用的提案器只能驗證接受與回復，不能作為草稿模型或效能證據。
"""

import pytest
import torch

from engine.core.engine import EngineConfig, LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.core.speculative import generate_speculative
from engine.loader.muse import load_muse
from engine.loader.safetensors import load_qwen3_8
from engine.models.muse import MuseForCausalLM
from tests.support.tiny import build_tiny_muse

STEPS = 12


@pytest.fixture(
    scope="module",
    params=[
        (family, dtype) for family in ("muse", "qwen") for dtype in (torch.float32, torch.bfloat16)
    ],
)
def model(request, tmp_path_factory, tiny_qwen3_8):
    family, dtype = request.param
    if family == "qwen":
        return load_qwen3_8(tiny_qwen3_8, dtype, request_local=True)[0]
    root = tmp_path_factory.mktemp("rollback")
    build_tiny_muse().save_pretrained(root)
    return MuseForCausalLM(load_muse(root, dtype))


def ordinary(model, prompt, stop_ids=()):
    limit = len(prompt) + STEPS
    engine = LLMEngine(
        model,
        EngineConfig(
            num_kv_blocks=(limit + 15) // 16,
            scheduler=SchedulerConfig(max_model_len=limit, max_num_seqs=1),
        ),
    )
    params = SamplingParams(
        temperature=0, max_tokens=STEPS, ignore_eos=True, stop_token_ids=stop_ids
    )
    (seq,) = engine.generate([prompt], params)
    engine.cache.check_idle()
    assert seq.error is None and seq.finished
    return seq


class Script:
    def __init__(self, model, expected, wrong_at):
        self.model = model
        self.expected = expected
        self.wrong_at = wrong_at
        self.calls = self.tokens = 0

    def propose(self, ids, hidden, max_tokens):
        self.calls += 1
        pos = len(ids) - len(self.expected.prompt_ids)
        assert pos >= 1 and list(ids) == self.expected.token_ids[: len(ids)]
        assert hidden.shape == (len(ids) - 1, self.model.cfg.hidden_size)
        assert hidden.isfinite().all()
        assert 1 <= max_tokens <= 3
        draft = self.expected.output_ids[pos : pos + max_tokens]
        if self.wrong_at is not None and self.wrong_at < len(draft):
            draft[self.wrong_at] = (draft[self.wrong_at] + 1) % self.model.cfg.vocab_size
        self.tokens += len(draft)
        return draft


@pytest.mark.parametrize(("length", "wrong_at"), [(2047, 0), (2051, 1), (2051, None)])
def test_wrong_partial_and_correct_drafts_match_standard_engine(model, length, wrong_at):
    prompt = torch.randint(
        4, 240, (length,), generator=torch.Generator().manual_seed(length)
    ).tolist()
    expected = ordinary(model, prompt)
    script = Script(model, expected, wrong_at)
    result = generate_speculative(model, prompt, max_tokens=STEPS, proposer=script, draft_length=3)
    assert result.output_ids == expected.output_ids
    assert result.finish_reason == expected.finish_reason == "length"
    assert result.rounds == script.calls > 0
    assert result.proposed == script.tokens > 0
    assert result.target_calls > 0
    if wrong_at is None:
        assert result.accepted == result.proposed and result.replayed == 0
    else:
        assert result.replayed > 0 and result.accepted < result.proposed
        assert (result.accepted == 0) == (wrong_at == 0)


def test_verified_stop_token_included_after_rejection(model):
    prompt = [13, 29, 32, 34, 87, 108]
    full = ordinary(model, prompt)
    stop = next(i for i in full.output_ids[3:] if i not in full.output_ids[:3])
    expected = ordinary(model, prompt, (stop,))
    script = Script(model, full, 1)
    result = generate_speculative(
        model, prompt, max_tokens=STEPS, proposer=script, draft_length=3, stop_ids=(stop,)
    )
    assert result.output_ids == expected.output_ids and result.output_ids[-1] == stop
    assert result.finish_reason == expected.finish_reason == "stop"
    assert result.replayed > 0
