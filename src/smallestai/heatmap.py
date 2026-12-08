"""Foveated Thinking Heatmap visualizer for MoR patch-level loop depths."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import torch


def _colormap_inferno_like(norm_vals: np.ndarray) -> np.ndarray:
    """Map [0, 1] float values to RGB uint8 (deep blue -> amber -> bright gold/red)."""
    t = np.clip(norm_vals, 0.0, 1.0)
    r = np.clip(255.0 * np.power(t, 0.75) * 1.15, 0, 255)
    g = np.clip(255.0 * np.sin(t * np.pi * 0.85) * 0.85, 0, 255)
    b = np.clip(255.0 * (1.0 - t) * 0.9, 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def render_foveated_heatmap(
    image_tensor: torch.Tensor,
    patch_loops: torch.Tensor,
    max_loops: int,
    out_path: str | Path,
    alpha: float = 0.55,
) -> Path:
    """Render a side-by-side Original + Foveated Thinking Heatmap PNG.

    Args:
        image_tensor: (3, H, W) tensor in [0, 1]
        patch_loops: (gh, gw) tensor of expected loop counts in [1, max_loops]
        max_loops: maximum loop passes configured in ModelConfig
        out_path: destination PNG file path
    """
    img_np = (image_tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    h, w, _ = img_np.shape

    loops_np = patch_loops.detach().cpu().float().numpy()
    norm = (loops_np - 1.0) / max(1.0, float(max_loops - 1))
    heat_small = _colormap_inferno_like(norm)
    heat_img = Image.fromarray(heat_small, mode="RGB").resize((w, h), resample=Image.Resampling.NEAREST)
    heat_np = np.asarray(heat_img, dtype=np.float32)

    blended = ((1.0 - alpha) * img_np.astype(np.float32) + alpha * heat_np).clip(0, 255).astype(np.uint8)
    combined = np.concatenate([img_np, blended], axis=1)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(combined, mode="RGB").save(out_file)
    return out_file


def format_ascii_heatmap(patch_loops: torch.Tensor, max_loops: int) -> str:
    """Render compact ASCII heatmap showing per-patch loop depth in terminal."""
    chars = " .:-=+*#%@"
    loops_np = patch_loops.detach().cpu().float().numpy()
    norm = np.clip((loops_np - 1.0) / max(1.0, float(max_loops - 1)), 0.0, 1.0)
    rows = []
    for row in norm:
        line = "".join(chars[min(len(chars) - 1, int(val * (len(chars) - 1)))] for val in row)
        rows.append(line)
    return "\n".join(rows)
