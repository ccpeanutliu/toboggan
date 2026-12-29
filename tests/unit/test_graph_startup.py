"""Regressions for M4-H: cold capture invariants and measured break-even."""

import pytest

from tools.dynamic_graphs import Arrival
from tools.graph_startup import crossover, schedule, summarize, validate


@pytest.mark.parametrize(
    ("curve", "expected"),
    [
        ([1, 3], 2),
        ([-2, 0, 1], 6),
        ([1, -0.1, 0.5, 1], 6),
        ([-2, -1], None),
        ([0.1, 0], None),
    ],
)
def test_only_observed_boundaries_after_last_loss(curve, expected):
    assert crossover(curve, 2) == expected


def test_payback_uses_paired_cumulative_times_and_singleton_control():
    cases = {(1, 4): 3, (2, 4): 3}
    records = []
    for rep, n, length, order in schedule(cases):
        # Per-pair crossover at 2, 4, never. Pointwise median crosses at 4.
        cold = (2, 4, 9)[rep]
        records.append(
            dict(
                rep=rep,
                n=n,
                length=length,
                order=order,
                rows={
                    "off": [dict(seconds=3)] * 3,
                    "shared": [
                        dict(seconds=cold, build_s={2: 2} if n == 2 else {})
                        if n == 2
                        else dict(seconds=1, build_s={}),
                        dict(seconds=1),
                        dict(seconds=1),
                    ],
                },
            )
        )
    single, double = summarize(records, cases)
    assert single["payback_requests"] is None
    assert double["cumulative_s"] == [-1, 1, 3]
    assert double["payback_requests"] == 4
    assert double["by_rep"] == [2, 4, None]
    with pytest.raises(RuntimeError, match="incomplete"):
        summarize(records[:-1], cases)
    records[0]["rows"]["shared"].pop()
    with pytest.raises(RuntimeError, match="missing wave"):
        summarize(records, cases)


def test_validate_distinguishes_lazy_and_warm_graphs():
    jobs = [Arrival(str(i), 0, 4) for i in range(18)]
    row = dict(
        requests=[dict(name=j.name, tokens=4, reason="length") for j in jobs],
        decode={8: 6, 2: 3},
        preemptions=0,
        replays=9,
        captures=[2, 8],
        build_s={8: 0.5, 2: 0.2},
        net_bytes=123,
    )
    validate(row, jobs, "shared", 0)
    with pytest.raises(RuntimeError, match="capture"):
        validate(row, jobs, "shared", 1)
    warm = row | dict(captures=[], build_s={}, net_bytes=0)
    validate(warm, jobs, "shared", 1)
    validate(warm | dict(replays=0), jobs, "off", 0)
    for change in [
        dict(net_bytes=1),
        dict(preemptions=1),
        dict(decode={8: 6, 1: 6}),
        dict(replays=0),
        dict(requests=[]),
        dict(build_s={2: 1}),
    ]:
        with pytest.raises(RuntimeError):
            validate(warm | change, jobs, "shared", 1)


def test_process_payback_charges_launch_once():
    cases = {(18, 4): 2}
    pairs = []
    for rep, n, length, order in schedule(cases):
        pair = {}
        for mode, offset, duration in [("off", 4, 5), ("shared", 7, 3)]:
            pair[mode] = [
                dict(
                    seconds=duration,
                    process_done_s=offset + duration,
                    requests=[dict(start_offset_s=offset)],
                    build_s={"8": 0.7, "2": 0.3},
                ),
                dict(seconds=duration),
            ]
        pairs.append(dict(rep=rep, n=n, length=length, order=order, rows=pair))
    (result,) = summarize(pairs, cases)
    assert result["cumulative_s"] == [-1, 1]
    assert result["payback_requests"] == 36
    assert result["build_s"] == 1


@pytest.mark.parametrize(("n", "size"), [(1, 4), (2, 2), (8, 2)])
def test_only_eligible_sizes_build_on_first_use(n, size):
    jobs = [Arrival(str(i), 0, size) for i in range(n)]
    cold = dict(
        requests=[dict(name=j.name, tokens=size, reason="length") for j in jobs],
        decode={n: size - 1},
        preemptions=0,
        replays=0 if n == 1 else size - 1,
        captures=[] if n == 1 else [n],
        build_s={} if n == 1 else {n: 0.1},
        net_bytes=0,
    )
    validate(cold, jobs, "shared", 0)
    validate(cold | dict(captures=[], build_s={}), jobs, "shared", 1)
