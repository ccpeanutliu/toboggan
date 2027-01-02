"""Synthetic host lookup experiment, independent of serving.

Reference: DeepSeek-V4.1-Flash-1214 8108c1f inference/model.py,
ParallelEngramEmbedding indexes 256-wide rows. Here the table is already
decoded BF16. Repeated accesses count individually. No hash or model claim.
"""

import argparse
import json
from statistics import median
from time import perf_counter

import torch


class HostTable:
    def __init__(self, table, *, device="cpu", pinned=False, hot_rows=0):
        if table.device.type != "cpu" or table.ndim != 2 or not table.numel():
            raise ValueError("expected nonempty CPU table")
        if type(hot_rows) is not int or not 0 <= hot_rows <= len(table):
            raise ValueError("invalid resident rows")
        if (
            device not in ("cpu", "cuda")
            or type(pinned) is not bool
            or (pinned and device != "cuda")
        ):
            raise ValueError("pinning requires CUDA")
        self.table = table
        self.hot = table[:hot_rows].to(device)
        self.device = device
        self.pinned = pinned

    def fetch(self, indices):
        if indices.device.type != "cpu" or indices.dtype != torch.long or indices.ndim != 1:
            raise ValueError("expected a vector of CPU int64 indices")
        if indices.numel() and (indices.min() < 0 or indices.max() >= len(self.table)):
            raise IndexError("row out of range")
        mask = indices < len(self.hot)
        hits = int(mask.sum())
        output = self.hot.new_empty(len(indices), self.table.shape[1])
        if hits:
            hot_ids = indices[mask].to(self.device)
            output.index_copy_(
                0, mask.nonzero().flatten().to(self.device), self.hot.index_select(0, hot_ids)
            )
        missed = len(indices) - hits
        moved = 0
        if missed:
            batch = torch.empty(
                (missed, self.table.shape[1]), dtype=self.table.dtype, pin_memory=self.pinned
            )
            torch.index_select(self.table, 0, indices[~mask], out=batch)
            output.index_copy_(
                0,
                (~mask).nonzero().flatten().to(self.device),
                batch.to(self.device, non_blocking=self.pinned),
            )
            if self.device == "cuda":
                moved = batch.nbytes
        return output, hits, moved


def lookup(table, indices, *, device="cpu", pinned=False, hot_rows=0):
    return HostTable(table, device=device, pinned=pinned, hot_rows=hot_rows).fetch(indices)


def _clock(cuda):
    if cuda:
        torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def benchmark(device, repeats=9):
    if repeats < 1 or device not in ("cuda", "cpu"):
        raise ValueError("invalid experiment")
    cuda = device == "cuda"
    gen = torch.Generator().manual_seed(7)
    table = torch.randn(65536, 256, dtype=torch.bfloat16, generator=gen)
    results = []
    for hot_rows in (0, 8192, 65536):
        for pinned in [False, True] if cuda else [False]:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            store = HostTable(table, device=device, pinned=pinned, hot_rows=hot_rows)
            for count in (64, 8192):
                # Same deterministic first 75% frequent rows and 25% cold rows.
                ids = torch.arange(count, dtype=torch.long) * 17 % 8192
                ids[::4] += 8192
                expected = table.index_select(0, ids)
                for attempt in range(repeats + 1):
                    start = _clock(cuda)
                    out, hits, moved = store.fetch(ids)
                    duration = _clock(cuda) - start
                    if not torch.equal(out.cpu(), expected):
                        raise RuntimeError("incorrect row lookup")
                    del out
                    if attempt == 0:
                        times = []
                    else:
                        times.append(duration * 1000)
                results.append(
                    dict(
                        rows=count,
                        hot_rows=hot_rows,
                        pinned=pinned,
                        hits=hits,
                        bytes=moved,
                        median_ms=median(times),
                        samples_ms=times,
                        effective_payload_GBs=moved / median(times) / 1e6 if moved else None,
                        resident_bytes=store.hot.nbytes if cuda else 0,
                        peak_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                    )
                )
            del store
    return dict(
        results=results,
        device=device,
        table_bytes=table.nbytes,
        torch=str(torch.__version__),
        limits="Includes gathering, index transfers, staging, payload and reordering. Only cold row data counts toward effective bandwidth. Excludes initial placement; CUDA allocator peak across both counts per placement. CPU has no transfer.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    print(json.dumps(benchmark(p.parse_args().device), indent=2, allow_nan=False))
