"""smallestAI-Vision: Inkling-2 Looped Core + Cross-Pass Gating + MoR Foveated Router."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .attention import HybridBlock
from .config import ModelConfig
from .engram import EngramMemory
from .layers import RMSNorm, RoPE2D
from .vision_stem import EncoderFreeVisionStem


@dataclass
class ModelOutput:
    """Structured forward output with logits, distillation features, and foveated loop maps."""

    logits: torch.Tensor
    hidden_states: torch.Tensor
    expected_loops: torch.Tensor
    halt_probs: torch.Tensor
    avg_pass_ratio: torch.Tensor
    patch_loops: torch.Tensor | None = None
    vision_span: tuple[int, int] | None = None


class CrossPassController(nn.Module):
    """Inkling-2 Cross-Pass Message Query & Rank-Gate Controller.

    Reads a compressed representation from the previous loop pass and blends it with
    the current pass input via a low-rank gate initialized near-closed (-3.0 bias)
    for training stability.
    """

    def __init__(self, d_model: int, rank: int = 64) -> None:
        super().__init__()
        self.msg_down = nn.Linear(d_model, rank, bias=False)
        self.msg_up = nn.Linear(rank, d_model, bias=False)
        self.msg_norm = RMSNorm(d_model)

        # Rank-gate controller evaluating [current_state, incoming_message]
        self.gate_down = nn.Linear(d_model * 2, rank, bias=False)
        self.gate_up = nn.Linear(rank, d_model, bias=True)
        nn.init.constant_(self.gate_up.bias, -3.0)

    def forward(self, current_streams: torch.Tensor, prev_streams: torch.Tensor) -> torch.Tensor:
        """Mix current_streams (B, L, S, D) with cross-pass message from prev_streams."""
        curr_mean = current_streams.mean(dim=2)
        prev_mean = prev_streams.mean(dim=2)

        msg = self.msg_norm(self.msg_up(F.silu(self.msg_down(prev_mean))))
        gate_hidden = F.silu(self.gate_down(torch.cat([curr_mean, msg], dim=-1)))
        gate = torch.sigmoid(self.gate_up(gate_hidden)).unsqueeze(2)  # (B, L, 1, D)

        target = prev_streams + msg.unsqueeze(2)
        return (1.0 - gate) * current_streams + gate * target


class MoRFoveatedRouter(nn.Module):
    """Mixture-of-Recursions token & image-patch adaptive halting router."""

    def __init__(self, d_model: int, rank: int = 64) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, 1, bias=True),
        )
        # Slightly negative bias encourages ~1-2 loops at initialization before specialization
        nn.init.constant_(self.net[-1].bias, -0.5)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        """Return halting probability in (0, 1) of shape (B, L)."""
        h = self.norm(streams.mean(dim=2))
        return torch.sigmoid(self.net(h)).squeeze(-1)


class SmallestVisionModel(nn.Module):
    """Encoder-Free, Inkling-2 Looped, MoR-Foveated Vision-Language Model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Factorized tied token embeddings (saves ~12.5M params at 49k vocab)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.embed_rank)
        self.emb_up = nn.Linear(cfg.embed_rank, cfg.d_model, bias=False)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Encoder-free vision stem + O(1) Engram memory + unified 2D-RoPE
        self.vision_stem = EncoderFreeVisionStem(cfg)
        self.engram = EngramMemory(
            d_model=cfg.d_model,
            table_size=cfg.engram_table_size,
            engram_dim=cfg.engram_dim,
            ngrams=cfg.engram_ngrams,
        )
        self.rope = RoPE2D(cfg.head_dim, theta=cfg.rope_theta)

        # Stream initializer for mHC
        self.stream_proj = nn.Linear(cfg.d_model, cfg.mhc_streams * cfg.d_model, bias=False)

        # Prelude -> Shared Looped Core -> Coda
        self.prelude = nn.ModuleList(
            [HybridBlock(cfg, layer_idx=i) for i in range(cfg.prelude_layers)]
        )
        self.loop_core = nn.ModuleList(
            [
                HybridBlock(cfg, layer_idx=cfg.prelude_layers + i)
                for i in range(cfg.loop_layers)
            ]
        )
        self.cross_pass_controllers = nn.ModuleList(
            [CrossPassController(cfg.d_model, rank=cfg.cross_pass_rank) for _ in range(cfg.loop_layers)]
        )
        self.mor_router = MoRFoveatedRouter(cfg.d_model, rank=cfg.cross_pass_rank)

        coda_start = cfg.prelude_layers + cfg.loop_layers
        self.coda = nn.ModuleList(
            [HybridBlock(cfg, layer_idx=coda_start + i) for i in range(cfg.coda_layers)]
        )

        self.final_norm = RMSNorm(cfg.d_model)

    def count_parameters(self, include_engram: bool = True) -> dict[str, int]:
        """Return exact parameter breakdown across modules."""
        engram_params = sum(p.numel() for p in self.engram.parameters())
        vision_params = sum(p.numel() for p in self.vision_stem.parameters())
        embed_params = self.tok_emb.weight.numel() + self.emb_up.weight.numel()
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total if include_engram else total - engram_params,
            "total_with_engram": total,
            "core_without_engram": total - engram_params,
            "engram": engram_params,
            "vision_stem": vision_params,
            "embeddings": embed_params,
            "prelude_loop_coda": total - engram_params - vision_params - embed_params - self.stream_proj.weight.numel(),
        }

    def _embed_multimodal(
        self,
        input_ids: torch.Tensor,
        images: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None, tuple[int, int] | None]:
        """Assemble unified (B, L, D) sequence and (B, L, 3) pos_tyx coordinates."""
        bsz, text_len = input_ids.shape
        device = input_ids.device

        text_emb = self.emb_up(self.tok_emb(input_ids))
        text_mask = torch.ones((bsz, text_len), device=device, dtype=torch.bool)
        text_emb = text_emb + self.engram(text_emb, input_ids, text_mask)

        if images is None:
            t_coords = torch.arange(text_len, device=device).view(1, text_len, 1).expand(bsz, -1, -1)
            zeros = torch.zeros_like(t_coords)
            pos_tyx = torch.cat([t_coords, zeros, zeros], dim=-1)
            return text_emb, pos_tyx, None, None

        vis_emb, vis_pos, grid_hw = self.vision_stem(images, t_offset=0, wrap_boundaries=True)
        n_vis = vis_emb.size(1)
        # Vision patches span indices [1, 1 + gh*gw) excluding [IMG_START] and [IMG_END]
        vision_span = (1, n_vis - 1)

        t_offset = 3  # after IMG_START(0), patches(1), IMG_END(2)
        t_text = (torch.arange(text_len, device=device) + t_offset).view(1, text_len, 1).expand(bsz, -1, -1)
        zeros = torch.zeros_like(t_text)
        text_pos = torch.cat([t_text, zeros, zeros], dim=-1)

        seq = torch.cat([vis_emb, text_emb], dim=1)
        pos_tyx = torch.cat([vis_pos, text_pos], dim=1)
        return seq, pos_tyx, grid_hw, vision_span

    def _run_block(
        self,
        block: HybridBlock,
        streams: torch.Tensor,
        pos_tyx: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled():
            return grad_checkpoint(
                lambda s, p, m: block(s, pos_tyx=p, rope=self.rope, active_mask=m),
                streams,
                pos_tyx,
                active_mask,
                use_reentrant=False,
            )
        return block(streams, pos_tyx=pos_tyx, rope=self.rope, active_mask=active_mask)

    def _run_looped_core(
        self,
        streams_anchor: torch.Tensor,
        pos_tyx: torch.Tensor,
        hard_exit: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute Inkling-2 looped core with cross-pass messages & MoR adaptive halting."""
        bsz, seq_len, n_streams, d_model = streams_anchor.shape
        device = streams_anchor.device
        dtype = streams_anchor.dtype

        max_loops = self.cfg.max_loops
        acc_streams = torch.zeros_like(streams_anchor)
        rem_prob = torch.ones((bsz, seq_len), device=device, dtype=torch.float32)
        expected_loops = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
        active_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
        halt_probs_all = []

        # Store layer-wise hidden states from previous pass for cross-pass queries
        prev_layer_states: list[torch.Tensor] | None = None

        for pass_idx in range(max_loops):
            # Inkling-2: each pass anchors from prelude output, communicating with previous pass
            curr = streams_anchor
            curr_layer_states: list[torch.Tensor] = []

            for l_idx, block in enumerate(self.loop_core):
                if pass_idx > 0 and prev_layer_states is not None:
                    curr = self.cross_pass_controllers[l_idx](curr, prev_layer_states[l_idx])
                curr = self._run_block(
                    block,
                    curr,
                    pos_tyx,
                    active_mask=active_mask if hard_exit else None,
                )
                curr_layer_states.append(curr)

            prev_layer_states = curr_layer_states

            if pass_idx < max_loops - 1:
                halt_p = self.mor_router(curr).float()
            else:
                halt_p = torch.ones((bsz, seq_len), device=device, dtype=torch.float32)
            halt_probs_all.append(halt_p)

            if hard_exit:
                step_halt = (halt_p >= self.cfg.mor_halt_threshold) | (pass_idx == max_loops - 1)
                newly_halted = active_mask & step_halt
                acc_streams = torch.where(
                    newly_halted.unsqueeze(-1).unsqueeze(-1),
                    curr,
                    acc_streams,
                )
                expected_loops = expected_loops + active_mask.float()
                active_mask = active_mask & (~step_halt)
                if not active_mask.any():
                    break
            else:
                # Differentiable ACT / MoR accumulation
                weight = rem_prob if pass_idx == max_loops - 1 else rem_prob * halt_p
                acc_streams = acc_streams + weight.to(dtype).unsqueeze(-1).unsqueeze(-1) * curr
                expected_loops = expected_loops + rem_prob
                rem_prob = rem_prob * (1.0 - halt_p)

        halt_stack = torch.stack(halt_probs_all, dim=-1)
        return acc_streams, expected_loops, halt_stack

    def forward(
        self,
        input_ids: torch.Tensor,
        images: torch.Tensor | None = None,
        hard_exit: bool = False,
    ) -> ModelOutput:
        """Forward pass returning logits, hidden states, and per-patch foveated loop depth."""
        seq, pos_tyx, grid_hw, vision_span = self._embed_multimodal(input_ids, images=images)
        bsz, seq_len, _ = seq.shape

        streams = self.stream_proj(seq).view(
            bsz, seq_len, self.cfg.mhc_streams, self.cfg.d_model
        )

        # 1. Prelude (runs once)
        for block in self.prelude:
            streams = self._run_block(block, streams, pos_tyx)

        # 2. Inkling-2 Looped Core + MoR Foveated Adaptive Halting
        streams, expected_loops, halt_probs = self._run_looped_core(
            streams, pos_tyx=pos_tyx, hard_exit=hard_exit
        )

        # 3. Coda (runs once)
        for block in self.coda:
            streams = self._run_block(block, streams, pos_tyx)

        hidden = self.final_norm(streams.mean(dim=2))
        logits = F.linear(F.linear(hidden, self.emb_up.weight.t()), self.tok_emb.weight)

        patch_loops = None
        if grid_hw is not None and vision_span is not None:
            gh, gw = grid_hw
            s, e = vision_span
            patch_loops = expected_loops[:, s:e].view(bsz, gh, gw)

        avg_pass_ratio = expected_loops.mean() / float(self.cfg.max_loops)
        return ModelOutput(
            logits=logits,
            hidden_states=hidden,
            expected_loops=expected_loops,
            halt_probs=halt_probs,
            avg_pass_ratio=avg_pass_ratio,
            patch_loops=patch_loops,
            vision_span=vision_span,
        )
