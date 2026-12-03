"""Decode input generator for rms_norm_bf16 (wider activation scale)."""

from __future__ import annotations

import torch


def _make_inputs(num_tokens: int, hidden_size: int) -> dict[str, torch.Tensor]:
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16) * 1.5
    weight = torch.ones((hidden_size,), dtype=torch.bfloat16)
    return {"x": x, "weight": weight}
