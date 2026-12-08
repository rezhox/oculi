"""Demo: inspect smallestAI-Vision parameter budget, CPU latency, and Foveated Heatmap."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch

from smallestai.config import ModelConfig
from smallestai.heatmap import format_ascii_heatmap, render_foveated_heatmap
from smallestai.model import SmallestVisionModel


def make_synthetic_ui_image(height: int = 128, width: int = 128) -> torch.Tensor:
    """Create a synthetic UI/receipt-like image with high-contrast text/button blocks."""
    img = torch.full((3, height, width), 0.12)
    # Bright button/card + simulated text lines in the center-right
    img[:, 24:56, 20:108] = 0.85
    img[:, 34:42, 30:95] = 0.15
    img[:, 72:104, 16:76] = 0.92
    for row in range(78, 98, 5):
        img[:, row : row + 2, 22:68] = 0.10
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="smallestAI-Vision Foveated Demo")
    parser.add_argument("--preset", choices=["56m", "32m"], default="56m")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--out", type=str, default="outputs/foveated_demo.png")
    args = parser.parse_args()

    cfg = ModelConfig.preset_56m() if args.preset == "56m" else ModelConfig.preset_32m()
    model = SmallestVisionModel(cfg).eval()

    counts = model.count_parameters()
    total_m = counts["total_with_engram"] / 1e6
    core_m = counts["core_without_engram"] / 1e6
    print(f"Model: {cfg.name}")
    print(f"  Physical layers: {cfg.physical_layers} -> Max effective depth: {cfg.max_effective_layers} layers")
    print(f"  Total parameters (with Engram): {counts['total_with_engram']:,} ({total_m:.2f}M)")
    print(f"  Core parameters (no Engram):    {counts['core_without_engram']:,} ({core_m:.2f}M)")
    print(f"    - Embeddings (factorized):    {counts['embeddings']:,}")
    print(f"    - Encoder-Free Vision Stem:   {counts['vision_stem']:,}")
    print(f"    - Engram O(1) Memory:         {counts['engram']:,}")
    print(f"    - Prelude+Loop+Coda+mHC:      {counts['prelude_loop_coda']:,}")
    print(f"  Est. INT4 size: ~{total_m * 0.5:.1f} MB | Est. BitNet 1.58-bit: ~{total_m * 0.2:.1f} MB")

    img = make_synthetic_ui_image(args.image_size, args.image_size).unsqueeze(0)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))

    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(input_ids, images=img, hard_exit=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\nCPU Forward (hard_exit=True, {args.image_size}x{args.image_size} + 16 text tokens): {elapsed_ms:.1f} ms")
    print(f"  Logits shape: {tuple(out.logits.shape)}")
    print(f"  Avg MoR loops used: {float(out.expected_loops.mean()):.2f} / {cfg.max_loops}")

    if out.patch_loops is not None:
        out_path = render_foveated_heatmap(
            img[0], out.patch_loops[0], max_loops=cfg.max_loops, out_path=Path(args.out)
        )
        print(f"  Saved Foveated Thinking Heatmap -> {out_path}")
        print("\nASCII Patch Loop Heatmap:")
        print(format_ascii_heatmap(out.patch_loops[0], max_loops=cfg.max_loops))


if __name__ == "__main__":
    main()
