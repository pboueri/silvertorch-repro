"""Int8 quantization for item embeddings (memory + compute savings).

The paper quantizes item embeddings to Int8 at publish time by computing global
min/max and scaling into the Int8 range, then computes dot products in the
integer domain. We use symmetric per-tensor quantization (a single global
scale), which keeps the inner product exact up to the scale factor:

    dot(query_f, item) ≈ scale * dot(query_f, code_int8)

so we store ``int8`` codes (half the memory of fp16, a quarter of fp32) and a
single float scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class QuantizedEmbeddings:
    codes: torch.Tensor  # (N, D) int8
    scale: float

    @property
    def num_items(self) -> int:
        return self.codes.shape[0]

    @classmethod
    def quantize(cls, emb: torch.Tensor) -> "QuantizedEmbeddings":
        emb = emb.detach().to(torch.float32)
        amax = emb.abs().max().clamp_min(1e-8)
        scale = float(amax / 127.0)
        codes = torch.clamp(torch.round(emb / scale), -127, 127).to(torch.int8)
        return cls(codes=codes, scale=scale)

    def dequantize(self, idx: torch.Tensor | None = None) -> torch.Tensor:
        codes = self.codes if idx is None else self.codes[idx]
        return codes.to(torch.float32) * self.scale

    def scores(self, query: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Inner product of a float query with quantized items at ``idx``."""
        c = self.codes[idx].to(torch.float32)
        return (c @ query) * self.scale
