"""M4-C 選用對照。讓投影與正規化看到和單獨執行時一樣的列數。

沿用 qwen3_8、attention、gdn 的 PyTorch reference 與已選定的 kernels。
只切 token 軸，保留混批排程、分頁快取和每條請求自己的序列長度。
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from engine.kernels.registry import Kernels


@dataclass(frozen=True)
class RequestOps:
    kernels: Kernels
    lengths: tuple[int, ...]

    def linear(self, x, weight):
        return torch.cat([F.linear(part, weight) for part in x.split(self.lengths)])

    def rms_norm(self, x, weight, eps):
        return torch.cat(
            [self.kernels.rms_norm(part, weight, eps) for part in x.split(self.lengths)]
        )

    def rms_norm_gated(self, x, gate, weight, eps):
        # GDN 在呼叫前已把 token、head 合併成第一維。
        heads, rem = divmod(x.shape[0], sum(self.lengths))
        if rem or not heads or x.shape != gate.shape:
            raise ValueError("gated norm 的 head 列數與批次不相符")
        sizes = [n * heads for n in self.lengths]
        return torch.cat(
            [
                self.kernels.rms_norm_gated(part, g, weight, eps)
                for part, g in zip(x.split(sizes), gate.split(sizes), strict=True)
            ]
        )
