"""Encoder-Free dynamic-resolution patch stem with 2D spatial coordinates."""

from __future__ import annotations

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers import RMSNorm


def letterbox_image(
    image: Image.Image,
    target_size: int,
    fill: tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """Resize RGB image to fit inside target_size x target_size while preserving aspect ratio."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {(w, h)}")
    if w == target_size and h == target_size:
        return rgb

    scale = float(target_size) / float(max(w, h))
    new_w = max(1, min(target_size, int(round(w * scale))))
    new_h = max(1, min(target_size, int(round(h * scale))))
    resized = rgb.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
    if new_w == target_size and new_h == target_size:
        return resized

    canvas = Image.new("RGB", (target_size, target_size), color=fill)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas


class EncoderFreeVisionStem(nn.Module):
    """Projects raw RGB image patches directly into the unified language/vision space.

    Avoids any separate 85M-400M ViT encoder by patchifying raw images, applying a
    compact residual MLP stem, and emitting (t, y, x) coordinates for 2D-RoPE.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.patch_size = cfg.patch_size
        self.d_model = cfg.d_model
        raw_dim = 3 * cfg.patch_size * cfg.patch_size

        self.in_norm = RMSNorm(raw_dim)
        self.proj1 = nn.Linear(raw_dim, cfg.d_model, bias=False)
        self.proj2 = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_norm = RMSNorm(cfg.d_model)

        # Learned boundary markers for multimodal sequences
        self.img_start_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.img_end_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)

    def patchify(self, images: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Convert (B, 3, H, W) images into (B, N_patches, 3*P*P) and grid dims (gh, gw)."""
        bsz, ch, h, w = images.shape
        if ch != 3:
            raise ValueError(f"Expected 3 RGB channels, got {ch}")
        p = self.patch_size

        # Pad right/bottom cleanly if dimensions are not divisible by patch_size
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        if pad_h > 0 or pad_w > 0:
            images = F.pad(images, (0, pad_w, 0, pad_h))
            h += pad_h
            w += pad_w

        gh, gw = h // p, w // p
        # (B, 3, gh, p, gw, p) -> (B, gh, gw, 3, p, p) -> (B, gh*gw, 3*p*p)
        patches = images.view(bsz, 3, gh, p, gw, p)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(bsz, gh * gw, 3 * p * p)
        return patches, gh, gw

    def forward(
        self,
        images: torch.Tensor,
        t_offset: int = 0,
        wrap_boundaries: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        """Encode images into (tokens, pos_tyx, (gh, gw)).

        Returns:
            tokens: (B, N_vis, D) where N_vis = gh*gw (+2 if wrap_boundaries)
            pos_tyx: (B, N_vis, 3) integer coordinates for RoPE2D
            grid_hw: (gh, gw) patch grid shape for Foveated Heatmap rendering
        """
        patches, gh, gw = self.patchify(images)
        bsz, n_patches, _ = patches.shape
        device = images.device

        x = self.proj1(self.in_norm(patches))
        x = x + self.proj2(F.silu(x))
        x = self.out_norm(x)

        ys = torch.arange(gh, device=device).repeat_interleave(gw)
        xs = torch.arange(gw, device=device).repeat(gh)
        ts = torch.full((n_patches,), t_offset + (1 if wrap_boundaries else 0), device=device)
        patch_pos = torch.stack([ts, ys, xs], dim=-1).unsqueeze(0).expand(bsz, -1, -1)

        if wrap_boundaries:
            start = self.img_start_token.expand(bsz, -1, -1)
            end = self.img_end_token.expand(bsz, -1, -1)
            x = torch.cat([start, x, end], dim=1)

            start_pos = torch.tensor([t_offset, 0, 0], device=device).view(1, 1, 3).expand(bsz, -1, -1)
            end_pos = torch.tensor([t_offset + 2, 0, 0], device=device).view(1, 1, 3).expand(bsz, -1, -1)
            pos_tyx = torch.cat([start_pos, patch_pos, end_pos], dim=1)
        else:
            pos_tyx = patch_pos

        return x, pos_tyx, (gh, gw)
