"""驗證 Muse 固定題組、跨窗長度與兩個詞表的判定規則，無須下載權重。"""

import hashlib
import json
from types import SimpleNamespace

import pytest

from tools.golden import muse_prompts as suite
from tools.golden.prompts import PROMPTS


def test_fixed_cases_cover_two_windows_and_18_mixed_prompts():
    prompts = suite.muse_prompts()
    assert tuple(p.id for p in prompts) == suite.CASE_IDS
    assert len(set(suite.CASE_IDS)) == 20
    assert len(set(suite.MIXED_IDS)) == 18
    assert suite.LONG_IDS == ("chat_long_doc", "raw_long")
    assert tuple(k for k, v in suite.TOKEN_COUNTS.items() if v <= 2048) == suite.MIXED_IDS
    assert [suite.TOKEN_COUNTS[k] for k in suite.LONG_IDS] == [2284, 2515]
    assert max(suite.TOKEN_COUNTS.values()) + 256 <= 8192
    assert {"raw_eos", "chat_zh", "chat_multiturn", "chat_tool_result"} <= set(suite.MIXED_IDS)
    assert {p.id for p in PROMPTS} - set(suite.CASE_IDS) == {"chat_hello_nothink"}
    assert "record 0042" in prompts[-2].messages[0]["content"]


def test_tiny_id_collisions_never_create_reserved_ids():
    ordinary = [n for n in range(202048) if n not in {200000, 200001, 200008, 200018}]
    assert set(suite._tiny_ids(ordinary)) == set(range(4, 254))
    assert suite._tiny_ids([200018, 200000, 200001, 200008]) == [0, 1, 2, 3]
    assert suite._tiny_ids([200000, 19873, 200001, 40732, 58612]) == [1, 127, 2, 236, 116]


def _digest(cases):
    return hashlib.sha256(json.dumps(cases, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("mutation", ["reordered", "missing", "length", "token"])
def test_case_changes_are_rejected(mutation):
    cases = {name: [1] * size for name, size in suite.TOKEN_COUNTS.items()}
    digest = _digest(cases)
    suite._verify(cases, digest)
    if mutation == "reordered":
        cases = dict(reversed(cases.items()))
    elif mutation == "missing":
        del cases["chat_tool_result"]
    elif mutation == "length":
        cases["chat_long_doc"].pop()
    else:
        cases["raw_one_word"][1] = 7
    with pytest.raises(ValueError, match="Muse"):
        suite._verify(cases, digest)


def test_offline_input_path_honors_template_and_checks_both_digests(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    from tools import muse_preflight

    calls = []
    expected = iter(suite.muse_prompts())

    class FakeHF:
        def __call__(self, text):
            p = next(expected)
            assert p.kind == "raw" and p.text == text
            return SimpleNamespace(input_ids=[200000] * suite.TOKEN_COUNTS[p.id])

        def apply_chat_template(self, messages, **kwargs):
            p = next(expected)
            assert p.kind == "chat" and list(p.messages) == messages
            assert kwargs == {
                "current_date": "2027-01-01",
                "reasoning_effort": "high" if p.id == "chat_math_think" else "low",
                "tools": list(p.tools) if p.tools else None,
                "tokenize": True,
                "add_generation_prompt": True,
                "return_dict": True,
            }
            return SimpleNamespace(input_ids=[200000] * suite.TOKEN_COUNTS[p.id])

    def load(root, **kwargs):
        assert calls == [root] == [tmp_path]
        assert kwargs == {"local_files_only": True, "trust_remote_code": False}
        return FakeHF()

    monkeypatch.setattr(muse_preflight, "verify_metadata", calls.append)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    full = {key: [200000] * size for key, size in suite.TOKEN_COUNTS.items()}
    tiny = {key: [1] * size for key, size in suite.TOKEN_COUNTS.items()}
    monkeypatch.setattr(suite, "MUSE_SHA256", _digest(full))
    monkeypatch.setattr(suite, "TINY_SHA256", _digest(tiny))
    assert suite.tiny_cases(tmp_path) == tiny
    monkeypatch.setattr(suite, "muse_cases", lambda root: full)
    monkeypatch.setattr(suite, "TINY_SHA256", "invalid")
    with pytest.raises(ValueError, match="摘要"):
        suite.tiny_cases(tmp_path)
