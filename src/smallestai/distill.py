"""3-Stage Teacher Distillation: Top-K Logit KL + CKA Geometry Alignment + MoR Budget Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DistillConfig, ModelConfig
from .model import ModelOutput


def linear_cka_loss(
    student_h: torch.Tensor,
    teacher_h: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Principal Geometry Alignment via Linear CKA across mismatched hidden widths.

    student_h: (B, L, D_s), teacher_h: (B, L, D_t).
    Compares centered Gram/covariance matrices so D_s and D_t need not match.
    """
    s = student_h.reshape(-1, student_h.size(-1)).float()
    t = teacher_h.reshape(-1, teacher_h.size(-1)).float()
    if mask is not None:
        m = mask.reshape(-1).bool()
        if m.sum() >= 2:
            s = s[m]
            t = t[m]

    s = s - s.mean(dim=0, keepdim=True)
    t = t - t.mean(dim=0, keepdim=True)

    # Scale-normalize by detached max-abs (mathematically invariant for CKA & gradients; prevents fp32 overflow)
    s = s / s.detach().abs().amax().clamp(min=1e-6)
    t = t / t.detach().abs().amax().clamp(min=1e-6)

    hsic_st = (s.t() @ t).pow(2).sum()
    hsic_ss = (s.t() @ s).pow(2).sum()
    hsic_tt = (t.t() @ t).pow(2).sum()

    denom = torch.sqrt(hsic_ss.clamp(min=1e-12)) * torch.sqrt(hsic_tt.clamp(min=1e-12))
    cka = hsic_st / denom.clamp(min=1e-8)
    return 1.0 - cka.clamp(0.0, 1.0)


def topk_logit_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    topk: int = 64,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse Top-K KL divergence over teacher's top-K logits per token."""
    vocab = min(student_logits.size(-1), teacher_logits.size(-1))
    k = min(topk, vocab)

    t_logits = torch.nan_to_num(teacher_logits[..., :vocab].float(), nan=0.0, posinf=1e4, neginf=-1e4)
    t_vals, t_idx = torch.topk(t_logits / temperature, k=k, dim=-1)
    s_vals = torch.gather(student_logits[..., :vocab].float() / temperature, dim=-1, index=t_idx)

    t_probs = F.softmax(t_vals, dim=-1)
    s_log_probs = F.log_softmax(s_vals, dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1) * (temperature ** 2)

    if mask is not None:
        denom = mask.float().sum().clamp(min=1.0)
        return (kl * mask.float()).sum() / denom
    return kl.mean()


class DistillationLoss(nn.Module):
    """Combined objective for distilling strong VLM teachers into smallestAI-Vision."""

    def __init__(self, model_cfg: ModelConfig, distill_cfg: DistillConfig) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        self.cfg = distill_cfg

    def forward(
        self,
        out: ModelOutput,
        target_ids: torch.Tensor,
        *,
        teacher_logits: torch.Tensor | None = None,
        teacher_hidden: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss on text suffix aligned with target_ids (B, L_text)."""
        text_len = target_ids.size(1)
        student_text_logits = out.logits[:, -text_len:, :]
        student_text_hidden = out.hidden_states[:, -text_len:, :]
        valid_mask = target_ids != ignore_index

        ce_loss = F.cross_entropy(
            student_text_logits.float().reshape(-1, student_text_logits.size(-1)),
            target_ids.reshape(-1),
            ignore_index=ignore_index,
        )
        total = self.cfg.ce_weight * ce_loss
        metrics = {"ce": float(ce_loss.detach())}

        if teacher_logits is not None:
            kl = topk_logit_kl_loss(
                student_text_logits,
                teacher_logits,
                temperature=self.cfg.kl_temperature,
                topk=self.cfg.kl_topk,
                mask=valid_mask,
            )
            total = total + self.cfg.kl_weight * kl
            metrics["kl"] = float(kl.detach())

        if teacher_hidden is not None:
            cka = linear_cka_loss(student_text_hidden, teacher_hidden, mask=valid_mask)
            total = total + self.cfg.cka_weight * cka
            metrics["cka"] = float(cka.detach())

        # MoR Foveated compute regularization: keep average pass ratio near target
        budget_loss = (out.avg_pass_ratio - self.model_cfg.mor_target_pass_ratio).pow(2)
        ponder_loss = out.expected_loops.mean() / float(self.model_cfg.max_loops)
        total = (
            total
            + self.cfg.mor_budget_weight * budget_loss
            + self.cfg.mor_ponder_weight * ponder_loss
        )

        metrics["mor_budget"] = float(budget_loss.detach())
        metrics["avg_loops"] = float(out.expected_loops.mean().detach())
        metrics["total"] = float(total.detach())
        return total, metrics
