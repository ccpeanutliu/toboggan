import pytest
import torch

from tools.cache_gather import decode_case


@pytest.mark.parametrize("context", [1, 4, 5, 11])
@pytest.mark.parametrize("fragmented", [False, True])
def test_content_order_and_cleanup(context, fragmented):
    with decode_case(context, 4, fragmented) as (cm, batch, k, v):
        seq = batch.seqs[0]
        assert not batch.is_prefill and batch.num_tokens == 1 and seq.num_computed == context - 1
        assert cm.num_slots == 3 and cm.spec.state_bytes_per_seq == 28
        blocks = seq.kv_blocks
        assert len(blocks) == (context + 3) // 4
        for a, b in zip(blocks, blocks[1:], strict=False):
            if fragmented:
                assert abs(a - b) > 1
            else:
                assert b == a + 1
        view = cm.view(batch)
        keys, values = view.append_kv(0, 0, k, v)
        expected = torch.arange(context * 8, dtype=torch.float32).view(context, 2, 4)
        assert torch.equal(keys, expected) and torch.equal(values, -expected)
        view.forward_done([1])
    cm.check_idle()


def test_exception_frees_pool():
    with pytest.raises(RuntimeError, match="caller"):
        with decode_case(7, 2, True) as (cm, *_):
            raise RuntimeError("caller")
    cm.check_idle()


@pytest.mark.parametrize(
    "args",
    [(0, 4, True), (65537, 4, False), (1, 0, True), (1, 1025, False), (True, 4, False), (1, 2, 1)],
)
def test_invalid_cases(args):
    with pytest.raises(ValueError):
        with decode_case(*args):
            pytest.fail("invalid shape")
