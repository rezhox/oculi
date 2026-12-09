# Training `Oculi` (`smallestAI-Vision`) on Kaggle (With Multi-Session Resume)

Kaggle gives ~9–12 hours per GPU session. `scripts/kaggle_train.py` is built to save checkpoints atomically to `/kaggle/working/checkpoints/` and auto-resume across sessions.

## Session 1: Start Fresh Training

In a Kaggle Notebook (Accelerator: **GPU T4 x2** or **P100** or **L4**):

```bash
# Cell 1: Clone Oculi and install dependencies
!git clone https://github.com/rezhox/oculi.git
%cd oculi
!pip install -q einops transformers accelerate datasets pillow torchvision num2words
```

```bash
# Cell 2: Multi-dataset distillation (docs + Android screens + scenes + charts + diagrams)
!python -u scripts/kaggle_train.py \
  --preset 56m \
  --mode hf \
  --teacher HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --dataset HuggingFaceM4/the_cauldron \
  --dataset-config docvqa,screen2words,vqav2,chartqa,ai2d,textvqa \
  --total-steps 10000 \
  --batch-size 10 \
  --grad-accum 1 \
  --image-size 256 \
  --text-len 128 \
  --save-every 100 \
  --max-minutes 500 \
  --resume auto
```

*(Tip: By default on T4×2, `--multi-gpu pipeline` overlaps Teacher inference on `cuda:1` with Student training on `cuda:0` using `--batch-size 10` (~10.4 GB / 2.5 GB VRAM) and aspect-ratio-preserving letterboxing; pass `--teacher none` to skip distillation.)*

## Session 2+: Resume From Where You Left Off

1. After Session 1 finishes (click **Save Version → Save & Run All** or wait for it to finish), open your Notebook's **Output** tab and click **New Dataset** (or add your previous notebook's output directly via **+ Add Input → Your Notebooks**).
2. In your next Kaggle session, your old checkpoints appear automatically under `/kaggle/input/<your-dataset>/checkpoints/latest.pt` (or `/kaggle/input/<your-dataset>/latest.pt`).
3. Run the **exact same command** with `--resume auto`:
   - It automatically detects `/kaggle/input/*/latest.pt` (or `/kaggle/working/checkpoints/latest.pt` if restarting inside the same session), restores model weights, **Muon momentum buffers**, **AdamW states**, **GradScaler**, **RNG**, and **step counter**, and continues seamlessly to `--total-steps 10000`!
