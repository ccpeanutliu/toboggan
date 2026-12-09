"""各層共用的小元件。"""

from __future__ import annotations

import torch
from torch import nn


class Weight(nn.Module):
    """只放一個 weight 的容器，讓參數名稱是 `<name>.weight`，和 checkpoint 一致。"""

    def __init__(self, *shape: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape), requires_grad=False)
