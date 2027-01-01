"""CPU-only time per decode attention call and optional path correctness, not server latency."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from engine.core.greedy import greedy
from engine.kernels.reference.muse_attention import muse_attention
from engine.loader.muse import load_muse
from engine.models.muse import MuseForCausalLM
from tools.common.version import read_version
from tools.layerdiff.muse import verify_golden


@torch.inference_mode()
def profile(golden):
    _, cases = verify_golden(golden)
    model = MuseForCausalLM(load_muse(golden / "model"), skip_visible_mask=True)
    count = 0
    for name, ids in cases.items():
        ref = load_file(golden / f"{name}.safetensors")["output_ids"].tolist()
        if greedy(model, ids, 256, eos_ids=model.eos_token_ids) != ref:
            raise ValueError(f"candidate output mismatch {name}")
        count += len(ref)
    result = {
        "version": read_version(),
        "scope": "tiny_cpu_fp32",
        "exact": len(cases),
        "tokens": count,
        "rows": [],
    }
    rng = torch.Generator().manual_seed(0)
    for n, window in [(128, 2048), (2048, 2048), (2049, 2048), (4097, None)]:
        q = torch.randn(1, 4, 8, generator=rng)
        k, v = torch.randn(2, n, 2, 8, generator=rng)

        def run(candidate, q=q, k=k, v=v, n=n, window=window):
            return muse_attention(q, k, v, start=n - 1, window=window, skip_visible_mask=candidate)

        if not torch.equal(run(False), run(True)):
            raise ValueError("non-equivalent decode")
        for i in range(20):
            run(i % 2 == 0)
        times = {False: [], True: []}
        for i in range(8):
            for flag in (i % 2 == 0, i % 2 != 0):
                start = time.perf_counter_ns()
                for _ in range(100):
                    run(flag)
                times[flag].append((time.perf_counter_ns() - start) / 100_000)
        result["rows"].append(
            {
                "keys": n,
                "window": window,
                "median_us": [statistics.median(t) for t in times.values()],
                "reference_us": times[False],
                "candidate_us": times[True],
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(profile(parser.parse_args().golden), indent=2))
