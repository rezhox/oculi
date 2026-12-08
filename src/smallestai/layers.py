"""Core neural primitives: RMSNorm, BitLinear (1.58-bit STE), 2D-RoPE, and mHC residual mixing."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm.to(x.dtype) * self.weight


class BitLinear(nn.Linear):
    """1.58-bit ternary weight + 8-bit activation Straight-Through Estimator (BitNet b1.58).

    Weights are quantized during the forward pass to {-1, 0, +1} scaled by absmean,
    while gradients flow through unchanged via STE.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.norm = RMSNorm(in_features)

    @staticmethod
    def _quantize_weights_158(w: torch.Tensor) -> torch.Tensor:
        scale = w.abs().mean().clamp(min=1e-5)
        w_q = (w / scale).round().clamp(-1.0, 1.0) * scale
        return w + (w_q - w).detach()

    @staticmethod
    def _quantize_activations_int8(x: torch.Tensor) -> torch.Tensor:
        scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x_q = (x * scale).round().clamp(-128.0, 127.0) / scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        x_q = self._quantize_activations_int8(x_norm)
        w_q = self._quantize_weights_158(self.weight)
        return F.linear(x_q, w_q, self.bias)


def make_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = False,
    use_bitlinear: bool = False,
) -> nn.Module:
    """Create either a standard nn.Linear or BitLinear layer uniformly."""
    if use_bitlinear:
        return BitLinear(in_features, out_features, bias=bias)
    return nn.Linear(in_features, out_features, bias=bias)


class RoPE2D(nn.Module):
    """Unified 3-axis (temporal + 2D spatial) Rotary Position Embeddings.

    Splits head_dim into three even chunks for (t, y, x).
    Text tokens have (t=seq_idx, y=0, x=0); image patches have (t=img_t, y=row, x=col),
    preserving both sequence causality and 2D spatial geometry inside one unified backbone.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta

        # Allocate pairs across (t, y, x); ensure each axis has an even number of dims
        half = head_dim // 2
        t_pairs = max(1, half // 2)
        rem = half - t_pairs
        y_pairs = rem // 2
        x_pairs = rem - y_pairs
        self.axis_pairs = (t_pairs, y_pairs, x_pairs)

        for name, n_pairs in zip(("t", "y", "x"), self.axis_pairs):
            if n_pairs > 0:
                inv_freq = 1.0 / (theta ** (torch.arange(0, n_pairs, dtype=torch.float32) / n_pairs))
            else:
                inv_freq = torch.empty(0, dtype=torch.float32)
            self.register_buffer(f"inv_freq_{name}", inv_freq, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def _axis_cos_sin(self, pos: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos: (B, L), inv_freq: (P,)
        freqs = torch.einsum("bl,p->blp", pos.float(), inv_freq)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)  # (B, L, 2*P)
        return emb.cos(), emb.sin()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_tyx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply 3-axis RoPE to q and k of shape (B, H, L, D) given pos_tyx (B, L, 3)."""
        cos_parts = []
        sin_parts = []
        for idx, (name, n_pairs) in enumerate(zip(("t", "y", "x"), self.axis_pairs)):
            if n_pairs == 0:
                continue
            inv_freq = getattr(self, f"inv_freq_{name}")
            c, s = self._axis_cos_sin(pos_tyx[..., idx], inv_freq)
            cos_parts.append(c)
            sin_parts.append(s)

        cos = torch.cat(cos_parts, dim=-1).unsqueeze(1).to(dtype=q.dtype)
        sin = torch.cat(sin_parts, dim=-1).unsqueeze(1).to(dtype=q.dtype)

        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        return q_rot, k_rot


class ManifoldHyperConnection(nn.Module):
    """Manifold-Constrained Hyper-Connection (mHC) multi-stream residual mixer.

    Projects the stream mixing matrix onto the Birkhoff polytope (doubly stochastic)
    via Sinkhorn-Knopp iterations so residual norms remain bounded across deep loops.
    """

    def __init__(self, d_model: int, n_streams: int = 2, sinkhorn_iters: int = 4) -> None:
        super().__init__()
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        # Initialize near identity so early training mimics standard residual connections
        init_res = torch.full((n_streams, n_streams), -4.0)
        init_res.fill_diagonal_(0.0)
        self.h_res_logits = nn.Parameter(init_res)

        # Constrained non-negative pre/post weights (via sigmoid)
        self.h_pre_logits = nn.Parameter(torch.zeros(n_streams))
        self.h_post_logits = nn.Parameter(torch.zeros(n_streams))

        # Dynamic input-dependent modulation (tiny rank-1 scale)
        self.dyn_proj = nn.Linear(d_model, n_streams, bias=False)
        nn.init.zeros_(self.dyn_proj.weight)

    def doubly_stochastic_h_res(self) -> torch.Tensor:
        """Project logits to a doubly-stochastic matrix using Sinkhorn-Knopp."""
        logits = self.h_res_logits.float()
        m = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
        for _ in range(self.sinkhorn_iters):
            m = m / m.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            m = m / m.sum(dim=-2, keepdim=True).clamp(min=1e-6)
        return m.to(self.h_res_logits.dtype)

    def pre_mix(self, streams: torch.Tensor) -> torch.Tensor:
        """Collapse (B, L, S, D) multi-stream state into single (B, L, D) layer input."""
        if self.n_streams == 1:
            return streams.squeeze(2)
        w_pre = F.softmax(self.h_pre_logits.float(), dim=0).to(streams.dtype)  # (S,)
        return torch.einsum("s,blsd->bld", w_pre, streams)

    def post_mix(self, streams: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Mix streams via doubly-stochastic H_res and inject layer delta across streams."""
        if self.n_streams == 1:
            return streams + delta.unsqueeze(2)
        h_res = self.doubly_stochastic_h_res()  # (S, S)
        mixed = torch.einsum("st,bltd->blsd", h_res, streams)

        dyn = torch.sigmoid(self.h_post_logits + self.dyn_proj(delta))  # (B, L, S)
        # Keep average injection near 1.0 across streams
        w_post = dyn * (1.0 / max(1, self.n_streams)) * 2.0
        return mixed + torch.einsum("bls,bld->blsd", w_post, delta)
