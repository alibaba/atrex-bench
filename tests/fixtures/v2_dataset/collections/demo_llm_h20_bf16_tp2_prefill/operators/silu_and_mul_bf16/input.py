"""Input generator for silu_and_mul_bf16."""

from __future__ import annotations

import torch


def _make_inputs(num_tokens: int, intermediate_size: int) -> dict[str, torch.Tensor]:
    x = torch.randn((num_tokens, 2 * intermediate_size), dtype=torch.bfloat16)
    return {"x": x}
