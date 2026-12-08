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
# Cell 2: Run distillation from SmolVLM2-500M on DocVQA (auto-stops cleanly at 500 min)
!python scripts/kaggle_train.py \
  --preset 56m \
  --mode hf \
  --teacher HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --dataset HuggingFaceM4/the_cauldron \
  --dataset-config docvqa \
  --total-steps 10000 \
  --batch-size 4 \
  --grad-accum 4 \
  --image-size 256 \
  --text-len 128 \
  --grad-checkpoint \
  --save-every 200 \
  --max-minutes 500 \
  --resume auto
```

*(Tip: If you want to save VRAM on a single 16 GB T4 and train directly from dataset labels first, pass `--teacher none`.)*

## Session 2+: Resume From Where You Left Off

1. After Session 1 finishes (click **Save Version → Save & Run All** or wait for it to finish), open your Notebook's **Output** tab and click **New Dataset** (or add your previous notebook's output directly via **+ Add Input → Your Notebooks**).
2. In your next Kaggle session, your old checkpoints appear automatically under `/kaggle/input/<your-dataset>/checkpoints/latest.pt` (or `/kaggle/input/<your-dataset>/latest.pt`).
3. Run the **exact same command** with `--resume auto`:
   - It automatically detects `/kaggle/input/*/latest.pt` (or `/kaggle/working/checkpoints/latest.pt` if restarting inside the same session), restores model weights, **Muon momentum buffers**, **AdamW states**, **GradScaler**, **RNG**, and **step counter**, and continues seamlessly to `--total-steps 10000`!
