"""M3 驗收：M0 從真實 vLLM 錄下的 fixture 全部通過 schema 與欄位比對（計畫第 6、8 節）。

fixture 要在 GPU 環境跑完 M0 才會有（docs/m0-runbook.md），解到 tests/conformance/fixtures/ 之後這個測試才會真的跑。
Qwen4 的 fixture 用 qwen4 parser，在 M5 才比。
"""

from __future__ import annotations

import pytest

from tests.conformance.harness import fixture_sets, replay

SETS = fixture_sets()


@pytest.mark.skipif(
    not SETS, reason="還沒有 M0 的 fixture（要在 GPU 環境錄，見 docs/m0-runbook.md）"
)
@pytest.mark.parametrize("fs", SETS, ids=[str(s.dir.name) for s in SETS])
def test_fixture_set(fs, tiny_qwen3_8):
    if "qwen4" in fs.model.lower():
        pytest.skip("Qwen4 的 parser 在 M5")
    from engine.frontend.tokenizer import Tokenizer

    reports, missing = replay(fs, Tokenizer(tiny_qwen3_8))
    failed = [r for r in reports if r.problems]
    if missing:
        print("vLLM 有、本引擎沒有的 metrics：", ", ".join(missing))
    assert not failed, "\n".join(f"[{r.case}] " + "；".join(r.problems) for r in failed)
