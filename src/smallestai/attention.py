"""Hybrid attention blocks: Gated DeltaNet-2 (linear recurrence) and Gated Full Attention."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers import ManifoldHyperConnection, RMSNorm, RoPE2D, make_linear


class CausalShortConv(nn.Module):
    """Causal depthwise 1D convolution over sequence dimension."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=dim,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        seq_len = x.size(1)
        y = self.conv(x.transpose(1, 2))[:, :, :seq_len]
        return F.silu(y.transpose(1, 2))


class GatedDeltaNet2(nn.Module):
    """Chunk-parallel Gated DeltaNet-2 linear-time recurrent attention.

    Uses the exact WY triangular representation per chunk (chunk_size=32) so
    sequence length L executes in L/C chunk steps instead of L Python loop steps:
        S_t = g_t * S_{t-1} + beta_t * (v_t - g_t * S_{t-1} k_t) k_t^T
        o_t = S_t q_t
    """

    def __init__(self, cfg: ModelConfig, chunk_size: int = 32) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.chunk_size = chunk_size

        self.q_proj = make_linear(cfg.d_model, cfg.d_model, use_bitlinear=cfg.use_bitlinear)
        self.k_proj = make_linear(cfg.d_model, cfg.d_model, use_bitlinear=cfg.use_bitlinear)
        self.v_proj = make_linear(cfg.d_model, cfg.d_model, use_bitlinear=cfg.use_bitlinear)

        self.q_conv = CausalShortConv(cfg.d_model, kernel_size=4)
        self.k_conv = CausalShortConv(cfg.d_model, kernel_size=4)
        self.v_conv = CausalShortConv(cfg.d_model, kernel_size=4)

        # Decoupled per-head retention gate (alpha/g) and write gate (beta)
        self.alpha_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.beta_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        # Bias alpha toward high retention (~0.88) at init
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.zeros_(self.beta_proj.bias)

        self.out_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.head_norm = RMSNorm(self.head_dim)
        self.o_proj = make_linear(cfg.d_model, cfg.d_model, use_bitlinear=cfg.use_bitlinear)

    def forward(
        self,
        x: torch.Tensor,
        pos_tyx: torch.Tensor | None = None,
        rope: RoPE2D | None = None,
    ) -> torch.Tensor:
        del pos_tyx, rope  # Linear recurrence relies on causal conv + gated decay
        bsz, seq_len, _ = x.shape
        c_size = self.chunk_size

        q = self.q_conv(self.q_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.k_conv(self.k_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim)
        v = self.v_conv(self.v_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim)

        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).transpose(1, 2)  # (B, H, L, D_h)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).transpose(1, 2)
        v = v.float().transpose(1, 2)

        g = torch.sigmoid(self.alpha_proj(x).float()).transpose(1, 2)     # (B, H, L)
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)   # (B, H, L)

        pad_len = (c_size - (seq_len % c_size)) % c_size
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            beta = F.pad(beta, (0, pad_len), value=0.0)
            g = F.pad(g, (0, pad_len), value=1.0)

        n_chunks = (seq_len + pad_len) // c_size
        q_c = q.reshape(bsz, self.n_heads, n_chunks, c_size, self.head_dim).float()
        k_c = k.reshape(bsz, self.n_heads, n_chunks, c_size, self.head_dim).float()
        v_c = v.reshape(bsz, self.n_heads, n_chunks, c_size, self.head_dim).float()
        g_c = g.reshape(bsz, self.n_heads, n_chunks, c_size).float()
        beta_c = beta.reshape(bsz, self.n_heads, n_chunks, c_size).float()

        log_g = torch.log(g_c.clamp(min=1e-6))
        gamma = torch.cumsum(log_g, dim=-1)  # (B, H, N, C)
        decay_diff = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).clamp(max=0.0)

        tril_strict = torch.tril(
            torch.ones((c_size, c_size), device=x.device, dtype=torch.bool), diagonal=-1
        )
        tril_causal = torch.tril(
            torch.ones((c_size, c_size), device=x.device, dtype=torch.bool), diagonal=0
        )
        eye = torch.eye(c_size, device=x.device, dtype=torch.float32)

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        a_mat = (beta_c.unsqueeze(-1) * torch.exp(decay_diff) * kk).masked_fill(~tril_strict, 0.0)

        rhs_u = beta_c.unsqueeze(-1) * v_c
        rhs_w = (beta_c * torch.exp(gamma)).unsqueeze(-1) * k_c
        rhs = torch.cat([rhs_u, rhs_w], dim=-1)
        # Exact nilpotent Neumann doubling for strictly lower-triangular A (A^C == 0):
        # (I + A)^{-1} = (I - A)(I + A^2)(I + A^4)... — pure matmul, DataParallel thread-safe
        inv_ia = eye - a_mat
        if c_size > 1:
            a_pow = torch.matmul(a_mat, a_mat)
            step = 2
            while step < c_size:
                inv_ia = torch.matmul(inv_ia, eye + a_pow)
                step *= 2
                if step < c_size:
                    a_pow = torch.matmul(a_pow, a_pow)
        solved = torch.matmul(inv_ia, rhs)
        u_all, w_all = solved.split(self.head_dim, dim=-1)

        # Intra-chunk causal attention weights (precomputed in parallel across all chunks)
        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        intra_attn = (qk * torch.exp(decay_diff)).masked_fill(~tril_causal, 0.0)
        gamma_scale = torch.exp(gamma).unsqueeze(-1)
        gamma_end = gamma[..., -1:]
        k_decay = torch.exp((gamma_end - gamma).clamp(max=0.0)).unsqueeze(-1)
        chunk_decay = torch.exp(gamma_end).unsqueeze(-1)

        state = torch.zeros(
            (bsz, self.n_heads, self.head_dim, self.head_dim),
            device=x.device,
            dtype=torch.float32,
        )
        out_chunks = []
        for idx in range(n_chunks):
            u_i = u_all[:, :, idx]
            w_i = w_all[:, :, idx]
            v_new = u_i - torch.matmul(w_i, state.transpose(-1, -2))

            inter = gamma_scale[:, :, idx] * torch.matmul(q_c[:, :, idx], state.transpose(-1, -2))
            intra = torch.matmul(intra_attn[:, :, idx], v_new)
            out_chunks.append(inter + intra)

            k_scaled = k_c[:, :, idx] * k_decay[:, :, idx]
            state = state * chunk_decay[:, :, idx] + torch.matmul(v_new.transpose(-1, -2), k_scaled)

        out = torch.cat(out_chunks, dim=2)[:, :, :seq_len, :]
        out = out.transpose(1, 2).to(x.dtype)  # (B, L, H, D_h)
        out = self.head_norm(out).reshape(bsz, seq_len, self.d_model)
        out = out * torch.sigmoid(self.out_gate(x))
        return self.o_proj(out)


class GatedFullAttention(nn.Module):
    """Grouped-Query Attention with QK-RMSNorm, 2D-RoPE, and sigmoid output gating."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.head_dim

        self.q_proj = make_linear(cfg.d_model, self.n_heads * self.head_dim, use_bitlinear=cfg.use_bitlinear)
        self.k_proj = make_linear(cfg.d_model, self.n_kv_heads * self.head_dim, use_bitlinear=cfg.use_bitlinear)
        self.v_proj = make_linear(cfg.d_model, self.n_kv_heads * self.head_dim, use_bitlinear=cfg.use_bitlinear)
        self.o_proj = make_linear(cfg.d_model, cfg.d_model, use_bitlinear=cfg.use_bitlinear)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        pos_tyx: torch.Tensor | None = None,
        rope: RoPE2D | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if rope is not None and pos_tyx is not None:
            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
            q, k = rope(q, k, pos_tyx)
        elif self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)

        attn_out = attn_out * torch.sigmoid(self.out_gate(x))
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = make_linear(cfg.d_model, cfg.ffn_hidden, use_bitlinear=cfg.use_bitlinear)
        self.up_proj = make_linear(cfg.d_model, cfg.ffn_hidden, use_bitlinear=cfg.use_bitlinear)
        self.down_proj = make_linear(cfg.ffn_hidden, cfg.d_model, use_bitlinear=cfg.use_bitlinear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HybridBlock(nn.Module):
    """Unified Transformer/DeltaNet block wrapped with mHC doubly-stochastic streams."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_full_attn = ((layer_idx + 1) % cfg.full_attn_every) == 0

        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = GatedFullAttention(cfg) if self.is_full_attn else GatedDeltaNet2(cfg)
        self.mhc_attn = ManifoldHyperConnection(
            cfg.d_model,
            n_streams=cfg.mhc_streams,
            sinkhorn_iters=cfg.mhc_sinkhorn_iters,
        )

        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.mhc_mlp = ManifoldHyperConnection(
            cfg.d_model,
            n_streams=cfg.mhc_streams,
            sinkhorn_iters=cfg.mhc_sinkhorn_iters,
        )

    def forward(
        self,
        streams: torch.Tensor,
        pos_tyx: torch.Tensor | None = None,
        rope: RoPE2D | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply mHC attention + MLP updates.

        If active_mask (B, L) is provided (MoR adaptive depth), halted positions
        receive zero delta update so their state is frozen without breaking sequence indexing.
        """
        attn_in = self.attn_norm(self.mhc_attn.pre_mix(streams))
        attn_delta = self.attn(attn_in, pos_tyx=pos_tyx, rope=rope)
        if active_mask is not None:
            attn_delta = attn_delta * active_mask.unsqueeze(-1).to(attn_delta.dtype)
        streams = self.mhc_attn.post_mix(streams, attn_delta)

        mlp_in = self.mlp_norm(self.mhc_mlp.pre_mix(streams))
        mlp_delta = self.mlp(mlp_in)
        if active_mask is not None:
            mlp_delta = mlp_delta * active_mask.unsqueeze(-1).to(mlp_delta.dtype)
        streams = self.mhc_mlp.post_mix(streams, mlp_delta)
        return streams
