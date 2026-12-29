"""M4-G workload, coverage and reporting invariants without requiring CUDA."""

from itertools import product

import pytest

from tools.graph_sweep import GAPS, LENGTHS, MODES, arrivals, schedule, summarize, validate


def test_same_inputs_across_all_cells_and_balanced_execution_order():
    names = [str(i) for i in range(18)]
    reference = arrivals(names, 0, 4)
    plan = list(schedule())
    assert len(plan) == 81 and len(set(plan)) == 81
    for gap, length in product(GAPS, LENGTHS):
        jobs = arrivals(names, gap, length)
        assert [j.name for j in jobs] == [j.name for j in reference]
        assert [(j.ms, j.length) for j in jobs] == [(i * gap, length) for i in range(18)]
        orders = [[m for g, n, r, m in plan if (g, n, r) == (gap, length, rep)] for rep in range(3)]
        for order in orders + list(zip(*orders, strict=True)):
            assert sorted(order) == sorted(MODES)
    with pytest.raises(ValueError):
        arrivals(["duplicate"] * 18, 0, 4)


def sample():
    jobs = arrivals([str(i) for i in range(18)], 150, 4)
    return jobs, dict(
        captures=[],
        net_bytes=0,
        preemptions=0,
        requests=[dict(name=j.name, tokens=4, reason="length") for j in jobs],
        decode={8: 5, 3: 4, 2: 1},
        replays=6,
    )


def test_only_eligible_shapes_count_and_http_output_must_be_complete():
    jobs, row = sample()
    validate(row, jobs, "shared")
    validate(dict(row, replays=0), jobs, "off")
    row["requests"][-1]["tokens"] = 3
    with pytest.raises(RuntimeError, match="HTTP result"):
        validate(row, jobs, "shared")


@pytest.mark.parametrize(
    "changes",
    [
        dict(captures=[8]),
        dict(net_bytes=1),
        dict(preemptions=1),
        dict(requests=[]),
        dict(decode={8: 5, 2: 1}),
        dict(replays=5),
    ],
)
def test_reject_partial_or_unwarmed_runs(changes):
    jobs, row = sample()
    with pytest.raises(RuntimeError):
        validate(row | changes, jobs, "shared")


def test_summary_preserves_slowdowns_and_rejects_missing_evidence():
    checks = {k: dict(matched=18, tokens=1152, resident_bytes=100) for k in MODES}
    rows = []
    for gap, length, rep, mode in schedule():
        duration = (2, 30, 4)[rep] + (mode == "shared")
        rows.append(
            dict(
                gap_ms=gap,
                length=length,
                rep=rep,
                mode=mode,
                seconds=duration,
                useful_tps=18 * length / duration,
                ttft_p95_ms=1,
                latency_p95_ms=2,
                peak_extra_bytes=rep + 1,
                decode={1: 2, 2: 5},
                replays=5 if mode != "off" else 0,
            )
        )
    cells = summarize(rows, checks)
    assert len(cells) == 9
    for cell in cells:
        assert cell["saving_pct"] == cell["vs_separate_pct"] == -25
        assert cell["shared"]["seconds"] == 5
        assert cell["shared"]["peak_above_base_bytes"] == 103
        assert (cell["shared"]["replays"], cell["shared"]["decode_steps"]) == (15, 21)
    with pytest.raises(RuntimeError, match="missing"):
        summarize(rows[:-1], checks)
    with pytest.raises(RuntimeError, match="duplicate"):
        summarize(rows[:-1] + rows[:1], checks)
    checks["shared"]["matched"] = 17
    with pytest.raises(RuntimeError, match="correctness gate"):
        summarize(rows, checks)
