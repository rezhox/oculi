"""Configuration dataclasses for smallestAI-Vision and distillation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass
class ModelConfig:
    """Architecture configuration for smallestAI-Vision."""

    name: str = "smallestAI-Vision-56M"
    vocab_size: int = 49152
    embed_rank: int = 256
    d_model: int = 576
    n_heads: int = 9
    n_kv_heads: int = 3
    ffn_hidden: int = 1536

    # Encoder-free vision stem
    patch_size: int = 16
    max_grid_h: int = 64
    max_grid_w: int = 64
    vision_pixel_unshuffle: bool = False

    # Inkling-2 Prelude -> Looped Core -> Coda stack
    prelude_layers: int = 2
    loop_layers: int = 4
    coda_layers: int = 2
    max_loops: int = 4
    cross_pass_rank: int = 64

    # mHC (Manifold-Constrained Hyper-Connections)
    mhc_streams: int = 2
    mhc_sinkhorn_iters: int = 4

    # Engram O(1) conditional memory
    engram_table_size: int = 32768
    engram_dim: int = 128
    engram_ngrams: list[int] = field(default_factory=lambda: [2, 3])

    # Hybrid attention ratio: 3 out of 4 layers use GatedDeltaNet-2
    full_attn_every: int = 4

    # Quantization-aware linear layers (BitNet b1.58 ternary STE)
    use_bitlinear: bool = False

    # MoR (Mixture-of-Recursions) foveated routing
    mor_target_pass_ratio: float = 0.45
    mor_halt_threshold: float = 0.5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    use_grad_checkpoint: bool = False

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        return self.d_model // self.n_heads

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def max_effective_layers(self) -> int:
        return self.prelude_layers + self.loop_layers * self.max_loops + self.coda_layers

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        data = json.loads(Path(path).read_text())
        return cls(**data)

    @classmethod
    def preset_56m(cls) -> "ModelConfig":
        return cls()

    @classmethod
    def preset_32m(cls) -> "ModelConfig":
        return cls(
            name="smallestAI-Vision-32M",
            embed_rank=192,
            d_model=448,
            n_heads=7,
            n_kv_heads=1,
            ffn_hidden=1152,
            cross_pass_rank=48,
            engram_table_size=16384,
            engram_dim=96,
        )


@dataclass
class DistillConfig:
    """Hyperparameters for 3-stage knowledge distillation + Muon training."""

    total_steps: int = 1000
    batch_size: int = 4
    seq_len: int = 256
    muon_lr: float = 0.005
    adamw_lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    # Loss weights
    ce_weight: float = 1.0
    kl_weight: float = 1.0
    kl_temperature: float = 2.0
    kl_topk: int = 64
    cka_weight: float = 0.5
    mor_budget_weight: float = 0.1
    mor_ponder_weight: float = 0.02
