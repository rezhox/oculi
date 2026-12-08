"""Engram O(1) Conditional Memory: scalable N-gram lookup table for tiny models."""

from __future__ import annotations

import torch
import torch.nn as nn

from .layers import RMSNorm


class EngramMemory(nn.Module):
    """Hash-indexed multi-head N-gram lookup memory with gated residual injection.

    Offloads static token boilerplate and local patterns into an O(1) embedding table
    so core transformer/loop weights can dedicate capacity to reasoning.
    """

    def __init__(
        self,
        d_model: int,
        table_size: int = 32768,
        engram_dim: int = 128,
        ngrams: tuple[int, ...] | list[int] = (2, 3),
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.table_size = table_size
        self.engram_dim = engram_dim
        self.ngrams = tuple(ngrams)

        # Prime multipliers per N-gram order for deterministic, collision-resistant hashing
        self.register_buffer(
            "primes",
            torch.tensor([1315423911, 2654435761, 2246822519, 3266489917], dtype=torch.int64),
            persistent=False,
        )

        self.tables = nn.ModuleList(
            [nn.Embedding(table_size, engram_dim) for _ in self.ngrams]
        )
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        total_engram_dim = engram_dim * len(self.ngrams)
        self.norm = RMSNorm(total_engram_dim)
        self.value_proj = nn.Linear(total_engram_dim, d_model, bias=False)
        self.key_proj = nn.Linear(total_engram_dim, d_model, bias=False)
        self.gate_norm = RMSNorm(d_model)

    def _hash_ngrams(self, token_ids: torch.Tensor, n: int) -> torch.Tensor:
        """Compute causal N-gram hash indices in [0, table_size) for (B, L)."""
        bsz, seq_len = token_ids.shape
        acc = torch.zeros_like(token_ids, dtype=torch.int64)
        for offset in range(n):
            if offset == 0:
                shifted = token_ids.to(torch.int64)
            else:
                pad = torch.zeros((bsz, offset), dtype=torch.int64, device=token_ids.device)
                shifted = torch.cat([pad, token_ids[:, :-offset].to(torch.int64)], dim=1)
            p = self.primes[offset % len(self.primes)]
            acc = acc ^ (shifted * p)
        return acc.remainder(self.table_size)

    def forward(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return gated conditional memory update (B, L, D), zeroed on non-text positions."""
        embeds = []
        safe_ids = token_ids.clamp(min=0)
        for n, tbl in zip(self.ngrams, self.tables):
            idx = self._hash_ngrams(safe_ids, n)
            embeds.append(tbl(idx))

        raw = self.norm(torch.cat(embeds, dim=-1))
        val = self.value_proj(raw)
        key = self.gate_norm(self.key_proj(raw))
        q = self.gate_norm(hidden)

        # Context-aware scalar gate per token
        gate = torch.sigmoid((q * key).sum(dim=-1, keepdim=True) / (self.d_model ** 0.5))
        return gate * val * text_mask.unsqueeze(-1).to(hidden.dtype)
