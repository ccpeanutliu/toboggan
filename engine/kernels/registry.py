"""Kernel registry：model file 只透過這裡拿到運算的實作（計畫第 5 節）。

每個 op 一定要有 `reference` 實作，它就是這個 op 的規格。加速實作（triton、vendor）必須對 reference
通過等價測試才能註冊，並宣告支援的架構。

    @register("gdn_decode_step", impl="reference")
    def gdn_decode_step(...): ...

    K = resolve(arch=detect_arch(device), prefer=("vendor", "triton", "reference"))
    y = K.gdn_decode_step(...)
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.util import find_spec

import torch

REFERENCE = "reference"
TRITON_RMS_NORM = "triton_rms_norm"  # M4 實驗，必須明確指定 prefer 才啟用
FAST_PREFILL = "fast_prefill"
HF_CONV = "hf_conv"  # M4-C 選用，沿用 HF 的 grouped conv1d
DEFAULT_PREFER = ("vendor", "triton", REFERENCE)


@dataclass(frozen=True)
class _Impl:
    fn: Callable
    arch: frozenset[str] | None  # None 代表所有架構都能跑（reference 必須是這樣）


_REGISTRY: dict[str, dict[str, _Impl]] = {}


class KernelError(RuntimeError):
    pass


def register(op: str, impl: str = REFERENCE, arch: Iterable[str] | None = None):
    if impl == REFERENCE and arch is not None:
        raise KernelError(f"{op} 的 reference 實作必須在所有架構上都能跑，不能限定 arch")
    if impl != REFERENCE and not arch:
        raise KernelError(f"{op} 的 {impl} 實作必須宣告支援的架構（arch）")

    def deco(fn: Callable) -> Callable:
        impls = _REGISTRY.setdefault(op, {})
        if impl in impls:
            raise KernelError(f"{op} 的 {impl} 實作重複註冊")
        impls[impl] = _Impl(fn, frozenset(arch) if arch is not None else None)
        return fn

    return deco


def detect_arch(device: torch.device | str) -> str:
    """cpu、mps，或 CUDA 的 sm<major><minor>（A100 是 sm80，H100、H200 是 sm90）。"""
    device = torch.device(device)
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        return f"sm{major}{minor}"
    return device.type


class Kernels:
    """resolve() 的結果。屬性就是 op；`chosen` 記錄每個 op 用了哪個實作，寫進報告用。"""

    def __init__(self, arch: str, table: dict[str, tuple[str, Callable]]):
        self.arch = arch
        self.chosen = {op: impl for op, (impl, _) in table.items()}
        for op, (_, fn) in table.items():
            setattr(self, op, fn)

    def __repr__(self) -> str:
        return f"Kernels(arch={self.arch!r}, chosen={self.chosen!r})"


def _load_builtin() -> None:
    # reference 實作在 import 時註冊
    from engine.kernels import reference  # noqa: F401


def resolve(arch: str, prefer: Iterable[str] = DEFAULT_PREFER) -> Kernels:
    _load_builtin()
    prefer = tuple(prefer)
    if TRITON_RMS_NORM in prefer and arch == "sm89":
        if find_spec("triton") is None:
            prefer = tuple(name for name in prefer if name != TRITON_RMS_NORM)
        else:
            from engine.kernels import triton_norm  # noqa: F401

    if FAST_PREFILL in prefer and arch == "sm89":
        from engine.kernels import prefill  # noqa: F401

    table: dict[str, tuple[str, Callable]] = {}
    for op, impls in sorted(_REGISTRY.items()):
        if REFERENCE not in impls:
            raise KernelError(f"{op} 沒有 reference 實作")
        for name in prefer:
            impl = impls.get(name)
            if impl is not None and (impl.arch is None or arch in impl.arch):
                table[op] = (name, impl.fn)
                break
        else:
            raise KernelError(f"{op} 在 {arch} 上沒有符合 prefer={prefer} 的實作")
    return Kernels(arch, table)


def registered() -> dict[str, list[str]]:
    _load_builtin()
    return {op: sorted(impls) for op, impls in sorted(_REGISTRY.items())}
