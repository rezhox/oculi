"""Muon (MomentUm Orthogonalized by Newton-Schulz) + AdamW hybrid optimizer."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal polar factor U V^T of a 2D gradient matrix via Newton-Schulz."""
    if g.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(g.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t()

    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.t()
    return x.to(g.dtype)


class MuonAdamWHybrid:
    """Applies Muon to 2D hidden linear matrices and AdamW to embeddings, norms, and gates."""

    def __init__(
        self,
        model: nn.Module,
        *,
        muon_lr: float = 0.02,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        muon_params = []
        adamw_decay = []
        adamw_no_decay = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_embed_or_table = any(
                key in name for key in ("tok_emb", "engram.tables", "vision_stem.img_")
            )
            if param.ndim == 2 and not is_embed_or_table and min(param.shape) >= 8:
                muon_params.append(param)
            elif param.ndim >= 2 and not name.endswith("bias"):
                adamw_decay.append(param)
            else:
                adamw_no_decay.append(param)

        self.muon_params = muon_params
        self.muon_lr = muon_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.muon_state: dict[int, torch.Tensor] = {}

        adamw_groups = []
        if adamw_decay:
            adamw_groups.append({"params": adamw_decay, "weight_decay": weight_decay})
        if adamw_no_decay:
            adamw_groups.append({"params": adamw_no_decay, "weight_decay": 0.0})
        self.adamw = torch.optim.AdamW(adamw_groups, lr=adamw_lr, betas=(0.9, 0.95))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            buf = self.muon_state.get(pid)
            if buf is None:
                buf = torch.zeros_like(g)
                self.muon_state[pid] = buf

            buf.mul_(self.momentum).add_(g)
            # Nesterov-style lookahead momentum
            update = g + self.momentum * buf
            ortho = zeropower_via_newtonschulz5(update, steps=self.ns_steps)

            # Match RMS update scale 0.2 across rectangular layers: RMS(UV^T) = 1/sqrt(max(m,n))
            # so multiplying by sqrt(max(m, n)) * ... -> 0.2 * sqrt(max(1, m / n))? Wait:
            # For m x n matrix with spectral norm 1, RMS is sqrt(min(m,n)/(m*n)) = 1/sqrt(max(m,n)).
            # Moonlight Muon scales by 0.2 * sqrt(max(m, n)) ONLY when base LR is ~1e-3 (AdamW-matched),
            # whereas standard Muon (LR ~0.02) scales by sqrt(max(1, m / n)) (~1.0-1.6).
            scale = math.sqrt(max(1.0, float(p.size(0)) / float(p.size(1))))
            if self.weight_decay > 0:
                p.mul_(1.0 - self.muon_lr * self.weight_decay)
            p.add_(ortho, alpha=-self.muon_lr * scale)

        self.adamw.step()

    def state_dict(self) -> dict:
        """Serialize Muon momentum buffers (keyed by parameter index) and AdamW state."""
        muon_bufs = {
            idx: self.muon_state[id(p)].clone()
            for idx, p in enumerate(self.muon_params)
            if id(p) in self.muon_state
        }
        return {
            "muon_state": muon_bufs,
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore Muon momentum buffers and AdamW state onto current parameter devices."""
        self.muon_state.clear()
        saved_muon = state_dict.get("muon_state", {})
        for idx, p in enumerate(self.muon_params):
            if idx in saved_muon:
                self.muon_state[id(p)] = saved_muon[idx].to(device=p.device, dtype=p.dtype)
        if "adamw" in state_dict:
            self.adamw.load_state_dict(state_dict["adamw"])
