# Oculi (`smallestAI-Vision`)

> **Oculi** (*Latin: "eyes"*) — **The first Encoder-Free, Inkling-2 Looped, MoR-Foveated Vision-Language Model under 64M parameters (~59M / ~30 MB INT4).**

`Oculi` combines six recent open-source breakthroughs into a single compact architecture designed to be distilled from strong teacher VLMs (such as `SmolVLM2` or `Qwen3.5-VL`) and run everywhere — from laptops and Kaggle GPUs to Raspberry Pis and browsers.

## Kaggle Quickstart (Clone, Train & Resume)

```bash
git clone https://github.com/rezhox/oculi.git
cd oculi
pip install -q einops transformers accelerate datasets pillow torchvision num2words
python scripts/kaggle_train.py \
  --preset 56m \
  --mode hf \
  --teacher HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --dataset HuggingFaceM4/the_cauldron \
  --dataset-config docvqa,screen2words,vqav2,chartqa,ai2d,textvqa \
  --total-steps 10000 \
  --batch-size 10 \
  --grad-accum 1 \
  --save-every 100 \
  --max-minutes 500 \
  --resume auto
```

## Architectural Innovations

1. **Encoder-Free Early Fusion (`vision_stem.py`):** Zero separate ViT encoder (saves 85M–400M params). Dynamic aspect-ratio pixel patches enter the unified backbone directly with **2D-RoPE** spatial coordinates.
2. **Inkling-2 Looped Core & Cross-Pass Gating (`model.py`):**
   - **2 Prelude layers → 4 Shared Looped Core layers (up to 4 passes) → 2 Coda layers** = **20 effective layers** stored in 8 physical layers.
   - Consecutive loop passes communicate via learned **Cross-Pass Message Queries** and a **Rank-Gate Controller** (initialized near-closed for training stability).
3. **MoR "Foveated Visual Thinking" (`model.py`):**
   - Token- and patch-level **Mixture-of-Recursions (MoR)** dynamic early exit: empty background patches and trivial tokens exit at **Pass 1**, while dense OCR text, UI buttons, charts, and objects loop **3–4×**.
4. **75% Gated DeltaNet-2 + 25% Gated Attention (`attention.py`):**
   - Sub-quadratic linear recurrence with decoupled erase/write gates handles high-resolution patch sequences without KV-cache explosion, paired with periodic QK-Norm GQA full attention.
5. **mHC (Manifold-Constrained Hyper-Connections) + Engram $O(1)$ Memory (`layers.py`, `engram.py`):**
   - Sinkhorn-Knopp doubly-stochastic multi-stream residual mixing keeps deep looped gradients stable.
   - Hash-indexed $N$-gram **Engram** lookup offloads boilerplate patterns into a fast table so core layers focus on visual reasoning.
6. **Muon + 3-Stage Teacher Distillation (`muon.py`, `distill.py`):**
   - Orthogonalized matrix-momentum (**Muon**) optimizer (~2× compute efficiency).
   - **Top-K Logit KL** + **Principal Geometry Alignment (CKA Gram-matrix alignment across mismatched teacher/student widths)** + **MoR Foveated Compute Budget Loss**.

## Quickstart

```bash
source .venv/bin/activate
pytest -v
python scripts/demo_foveated.py --out outputs/foveated_demo.png
python scripts/train_distill.py --steps 10 --synthetic
```

## Project Layout

- `src/smallestai/model.py` — Full Prelude → Looped Core (Inkling-2 + MoR) → Coda architecture
- `src/smallestai/attention.py` — `GatedDeltaNet2` linear attention & `GatedFullAttention`
- `src/smallestai/layers.py` — `mHC` Sinkhorn residual mixer, `BitLinear` (1.58-bit STE), `RoPE2D`
- `src/smallestai/engram.py` — $O(1)$ multi-head N-gram conditional memory
- `src/smallestai/distill.py` — Teacher-student KL + CKA geometry distillation + MoR budget loss
- `src/smallestai/muon.py` — Newton-Schulz Muon + AdamW hybrid optimizer
- `src/smallestai/heatmap.py` — Visualizes per-patch loop depth ("Foveated Thinking Heatmap")
- `autoresearch/` — Fixed-budget autonomous architecture/hyperparameter search harness
