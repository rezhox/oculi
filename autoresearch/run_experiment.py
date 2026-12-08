"""Fixed-budget autonomous experiment runner (autoresearch style) for smallestAI-Vision."""

from __future__ import annotations

import argparse
import math
import time
import torch
import torch.nn.functional as F

from smallestai.config import DistillConfig, ModelConfig
from smallestai.distill import DistillationLoss
from smallestai.model import SmallestVisionModel
from smallestai.muon import MuonAdamWHybrid


def run_budget_experiment(preset: str, budget_seconds: float) -> dict[str, float]:
    cfg = ModelConfig.preset_56m() if preset == "56m" else ModelConfig.preset_32m()
    dcfg = DistillConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallestVisionModel(cfg).to(device)
    opt = MuonAdamWHybrid(model, muon_lr=dcfg.muon_lr, adamw_lr=dcfg.adamw_lr)
    criterion = DistillationLoss(cfg, dcfg)

    torch.manual_seed(42)
    val_img = torch.rand((2, 3, 64, 64), device=device)
    val_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    val_tgt = torch.roll(val_ids, shifts=-1, dims=1)
    val_tgt[:, -1] = -100

    start = time.perf_counter()
    steps = 0
    while (time.perf_counter() - start) < budget_seconds:
        img = torch.rand((2, 3, 64, 64), device=device)
        ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
        tgt = torch.roll(ids, shifts=-1, dims=1)
        tgt[:, -1] = -100

        out = model(ids, images=img, hard_exit=False)
        loss, _ = criterion(out, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1

    model.eval()
    with torch.no_grad():
        v_out = model(val_ids, images=val_img, hard_exit=False)
        v_logits = v_out.logits[:, -val_tgt.size(1) :, :]
        val_ce = F.cross_entropy(
            v_logits.reshape(-1, v_logits.size(-1)),
            val_tgt.reshape(-1),
            ignore_index=-100,
        )
        val_bpb = float(val_ce.item() / math.log(2.0))

    counts = model.count_parameters()
    result = {
        "steps": float(steps),
        "params_m": counts["total_with_engram"] / 1e6,
        "val_bpb": val_bpb,
        "avg_loops": float(v_out.expected_loops.mean().item()),
    }
    print(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["56m", "32m"], default="32m")
    parser.add_argument("--budget-seconds", type=float, default=5.0)
    args = parser.parse_args()
    run_budget_experiment(args.preset, args.budget_seconds)


if __name__ == "__main__":
    main()
