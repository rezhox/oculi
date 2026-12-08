"""Atomic checkpoint save/load utilities for resumable training (including Kaggle multi-session)."""

from __future__ import annotations

import os
from pathlib import Path
import random
import numpy as np
import torch

from .config import DistillConfig, ModelConfig
from .model import SmallestVisionModel
from .muon import MuonAdamWHybrid


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].detach().cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [s.detach().cpu().to(torch.uint8) for s in state["torch_cuda"]]
        n_devs = torch.cuda.device_count()
        if len(cuda_states) == n_devs:
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0], device=torch.cuda.current_device())


def save_checkpoint(
    path: str | Path,
    *,
    model: SmallestVisionModel,
    optimizer: MuonAdamWHybrid,
    step: int,
    best_val_loss: float,
    model_cfg: ModelConfig,
    distill_cfg: DistillConfig,
    scaler: torch.amp.GradScaler | None = None,
    extra: dict | None = None,
) -> Path:
    """Atomically write checkpoint via temp file + os.replace to prevent corruption on timeout."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")

    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_cfg": model_cfg.to_dict(),
        "distill_cfg": distill_cfg.__dict__,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": _capture_rng_state(),
        "extra": extra or {},
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)
    return ckpt_path


def find_latest_checkpoint(search_dirs: list[str | Path]) -> Path | None:
    """Find latest.pt or highest step_XXXXXX.pt across Kaggle working/input directories."""
    for d in search_dirs:
        root = Path(d)
        if not root.exists():
            continue
        latest = root / "latest.pt"
        if latest.exists():
            return latest
        step_files = sorted(root.glob("step_*.pt"))
        if step_files:
            return step_files[-1]
        # Also search nested directories (e.g. /kaggle/input/<dataset>/latest.pt or /kaggle/input/<notebook>/checkpoints/latest.pt)
        nested = sorted(root.rglob("latest.pt"))
        if nested:
            return nested[0]
        nested_steps = sorted(root.rglob("step_*.pt"))
        if nested_steps:
            return nested_steps[-1]
    return None


def load_checkpoint(
    path: str | Path,
    *,
    model: SmallestVisionModel,
    optimizer: MuonAdamWHybrid | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> tuple[int, float, dict]:
    """Load model, optimizer, scaler, and RNG states from a checkpoint file."""
    del map_location  # Load onto CPU first to keep RNG states on CPU and avoid CUDA OOM spikes
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng:
        _restore_rng_state(ckpt.get("rng"))
    return int(ckpt["step"]), float(ckpt.get("best_val_loss", float("inf"))), ckpt.get("extra", {})
