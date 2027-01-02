import pytest
import torch

from tools.m7.quality import compare


def test_quality_overlap_and_nll():
    logits = torch.arange(12).float().reshape(2, 6)
    targets = torch.tensor([5, 5])
    assert compare(logits, logits, targets)["numerical_screen"]
    new = logits.clone()
    new[0] = new[0].flip(0)
    got = compare(logits, new, targets)
    assert got["top1"] == 0.5 and got["top5"] == 0.9
    assert got["ppl_change"] == pytest.approx(torch.expm1(torch.tensor(2.5)).item())
    assert not got["numerical_screen"]


def test_missing_denominator():
    with pytest.raises(ValueError):
        compare(torch.zeros(1, 5), torch.ones(1, 5), torch.tensor([0]))


@pytest.mark.parametrize("target", [-100, 5, 1])
def test_ignored_or_infinite_perplexity_rejected(target):
    x = torch.tensor([[999.0, 0, 0, 0, 0]])
    with pytest.raises(ValueError):
        compare(x, x, torch.tensor([target]))
