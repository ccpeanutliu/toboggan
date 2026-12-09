# 移植自 Hugging Face transformers 5.27.0，有修改（見 THIRD_PARTY.md）。
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
"""SwiGLU MLP 的激活。來源：transformers 5.27.0 `models/qwen3_5/modeling_qwen3_5.py` 的 `Qwen3_5MLP`。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.kernels.registry import register


@register("silu_and_mul")
def silu_and_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up
