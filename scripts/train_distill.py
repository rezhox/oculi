"""Distillation training script for smallestAI-Vision (synthetic local or HuggingFace teacher)."""

from __future__ import annotations

import argparse
import time
import torch
import torch.nn as nn

from smallestai.config import DistillConfig, ModelConfig
from smallestai.distill import DistillationLoss
from smallestai.model import SmallestVisionModel
from smallestai.muon import MuonAdamWHybrid


class SyntheticTeacher(nn.Module):
    """Lightweight mock teacher matching HuggingFace teacher interface for local pipeline verification."""

    def __init__(self, vocab_size: int, teacher_dim: int = 1024) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, teacher_dim)
        self.proj = nn.Linear(teacher_dim, vocab_size, bias=False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(input_ids)
        logits = self.proj(h)
        return logits, h


def run_synthetic_distillation(
    preset: str,
    steps: int,
    batch_size: int,
    text_len: int,
    image_size: int,
    bitlinear: bool,
) -> None:
    cfg = ModelConfig.preset_56m() if preset == "56m" else ModelConfig.preset_32m()
    cfg.use_bitlinear = bitlinear
    dcfg = DistillConfig(total_steps=steps, batch_size=batch_size, seq_len=text_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student = SmallestVisionModel(cfg).to(device)
    teacher = SyntheticTeacher(cfg.vocab_size, teacher_dim=768).to(device).eval()

    criterion = DistillationLoss(cfg, dcfg)
    optimizer = MuonAdamWHybrid(
        student,
        muon_lr=dcfg.muon_lr,
        adamw_lr=dcfg.adamw_lr,
        weight_decay=dcfg.weight_decay,
    )

    print(f"Starting synthetic distillation on {device} for {steps} steps ({cfg.name}, bitlinear={bitlinear})")
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        images = torch.rand((batch_size, 3, image_size, image_size), device=device)
        input_ids = torch.randint(0, cfg.vocab_size, (batch_size, text_len), device=device)
        target_ids = torch.roll(input_ids, shifts=-1, dims=1)
        target_ids[:, -1] = -100

        with torch.no_grad():
            t_logits, t_hidden = teacher(input_ids)

        out = student(input_ids, images=images, hard_exit=False)
        loss, metrics = criterion(
            out,
            target_ids,
            teacher_logits=t_logits,
            teacher_hidden=t_hidden,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), dcfg.grad_clip)
        optimizer.step()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"step {step:03d}/{steps:03d} | total={metrics['total']:.4f} "
            f"ce={metrics['ce']:.4f} kl={metrics.get('kl', 0.0):.4f} "
            f"cka={metrics.get('cka', 0.0):.4f} loops={metrics['avg_loops']:.2f} "
            f"({dt_ms:.1f} ms)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill-train smallestAI-Vision")
    parser.add_argument("--preset", choices=["56m", "32m"], default="56m")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--text-len", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--bitlinear", action="store_true")
    parser.add_argument("--synthetic", action="store_true", default=True)
    args = parser.parse_args()

    run_synthetic_distillation(
        preset=args.preset,
        steps=args.steps,
        batch_size=args.batch_size,
        text_len=args.text_len,
        image_size=args.image_size,
        bitlinear=args.bitlinear,
    )


if __name__ == "__main__":
    main()
