import json

import pytest
import torch

from tools.cache_profile import main


def test_offline_profile(capsys):
    threads = torch.get_num_threads()
    assert (
        main(
            [
                "--contexts",
                "1",
                "9",
                "--block-size",
                "4",
                "--warmup",
                "0",
                "--repeats",
                "2",
                "--slots",
                "1",
                "3",
                "--budget-bytes",
                "300",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["device"] == "cpu" and report["synthetic"] is True
    assert report["torch_version"] == str(torch.__version__)
    assert report["threads"] == threads == torch.get_num_threads()
    assert report["budget_bytes"] == 300
    assert [row["blocks"] for row in report["capacity"]] == [1, 0]
    rows = report["rows"]
    assert [(r["context"], r["fragmented"]) for r in rows] == [
        (1, False),
        (1, True),
        (9, False),
        (9, True),
    ]
    for r in rows:
        assert r["pool"]["assigned_gdn_bytes"] == 28 and r["pool"]["idle_gdn_bytes"] == 56
        assert r["gather_bytes"] == 64 * r["context"] and r["index_bytes"] == 8 * r["context"]
        assert r["repeats"] == 2 and r["warmup"] == 0 and r["block_size"] == 4
        assert (
            r["view_median_ns"] >= 0 and r["append_median_ns"] >= 0 and r["gather_median_ns"] >= 0
        )


@pytest.mark.parametrize(
    "args",
    [
        ["--contexts", "4", "0"],
        ["--contexts", "65537"],
        ["--repeats", "0"],
        ["--warmup", "-1"],
        ["--slots", "0"],
        ["--budget-bytes", "-1"],
        ["--block-size", "0"],
    ],
)
def test_invalid_cli_no_partial_report(capsys, args):
    with pytest.raises(SystemExit) as caught:
        main(args)
    assert caught.value.code == 2 and not capsys.readouterr().out
