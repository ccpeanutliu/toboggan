"""Measure the two M4-J candidates in isolation on proxy-model shapes."""

import json
from statistics import median
from time import monotonic

import torch

from engine.kernels.prefill import combined_gdn, offset_attention
from engine.kernels.reference.attention import attention
from engine.kernels.reference.gdn import gdn_chunk


def measure(fn, args):
    torch.cuda.synchronize()
    begin = monotonic()
    for _ in range(40):
        fn(*args)
    torch.cuda.synchronize()
    return (monotonic() - begin) * 1e6 / 40


def compare(before, after, args):
    a, b = before(*args), after(*args)
    if torch.is_tensor(a):
        a, b = (a,), (b,)
    errors = [
        float((x.float() - y.float()).norm() / x.float().norm()) for x, y in zip(a, b, strict=True)
    ]
    if not all(d < 0.01 for d in errors):
        raise RuntimeError(f"relative norm mismatch: {errors}")
    for fn in (before, after):
        measure(fn, args)
    pairs = {fn: [] for fn in (before, after)}
    for fn in (before, after, after, before) * 3:
        pairs[fn].append(measure(fn, args))
    return dict(
        relative=errors, reference_us=median(pairs[before]), candidate_us=median(pairs[after])
    )


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (8, 9):
        raise SystemExit("sm89 only")
    rng = torch.Generator(device="cuda").manual_seed(4072)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    for n in (64, 128, 512):
        gdn = (
            rand(n, 16, 128),
            rand(n, 16, 128),
            rand(n, 16, 128),
            -rand(n, 16).float().abs(),
            rand(n, 16).sigmoid(),
            rand(16, 128, 128).float(),
        )
        attn = (rand(n, 8, 256), rand(512 + n, 2, 256), rand(512 + n, 2, 256), 256**-0.5, 512)
        print(
            json.dumps(
                dict(
                    n=n,
                    gdn=compare(gdn_chunk, combined_gdn, gdn),
                    attention=compare(attention, offset_attention, attn),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
