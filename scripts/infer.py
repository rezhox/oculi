"""Inference & Foveated Thinking Heatmap script for trained Oculi checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smallestai.checkpoint import find_latest_checkpoint, load_checkpoint
from smallestai.config import ModelConfig
from smallestai.heatmap import format_ascii_heatmap, render_foveated_heatmap
from smallestai.model import SmallestVisionModel
from smallestai.vision_stem import letterbox_image


def resolve_checkpoint(ckpt_arg: str) -> Path:
    if ckpt_arg != "auto":
        p = Path(ckpt_arg)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    candidates: list[str | Path] = [
        REPO_ROOT / "checkpoints",
        Path("/kaggle/working/checkpoints"),
        Path("/kaggle/input"),
    ]
    found = find_latest_checkpoint(candidates)
    if found is None:
        raise FileNotFoundError("No checkpoint found in checkpoints/ or /kaggle/input/")
    return found


@torch.no_grad()
def generate_answer(
    model: SmallestVisionModel,
    tokenizer: object,
    image_tensor: torch.Tensor,
    prompt_text: str,
    *,
    max_new_tokens: int = 48,
    temperature: float = 0.0,
    device: torch.device,
) -> tuple[str, torch.Tensor | None]:
    formatted = f"User: {prompt_text}\nAssistant:"
    ids = tokenizer(formatted, return_tensors="pt")["input_ids"].to(device)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    patch_loops = None

    for _ in range(max_new_tokens):
        out = model(ids, images=image_tensor, hard_exit=True)
        if patch_loops is None and out.patch_loops is not None:
            patch_loops = out.patch_loops[0].detach().cpu()
        next_logits = out.logits[:, -1, :].float()
        if temperature > 0:
            probs = F.softmax(next_logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        else:
            next_tok = next_logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_tok], dim=1)
        if eos_id is not None and int(next_tok.item()) == eos_id:
            break

    prompt_len = tokenizer(formatted, return_tensors="pt")["input_ids"].size(1)
    gen_ids = ids[0, prompt_len:].tolist()
    answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return answer, patch_loops


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a trained Oculi checkpoint")
    parser.add_argument("--checkpoint", type=str, default="auto", help="auto or path to .pt")
    parser.add_argument("--image", type=str, required=True, help="Path to RGB image")
    parser.add_argument("--question", type=str, default="Describe this image.")
    parser.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--heatmap-out", type=str, default="outputs/infer_heatmap.png")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    import torchvision.transforms.functional as TF

    ckpt_path = resolve_checkpoint(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallestVisionModel(cfg).to(device).eval()
    step, best_loss, _ = load_checkpoint(ckpt_path, model=model, map_location=device, restore_rng=False)
    print(f"Loaded {ckpt_path} (step={step}, best_loss={best_loss:.4f}) on {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    img_pil = letterbox_image(Image.open(args.image), args.image_size)
    img_tensor = TF.to_tensor(img_pil).unsqueeze(0).to(device)

    answer, patch_loops = generate_answer(
        model,
        tokenizer,
        img_tensor,
        args.question,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        device=device,
    )
    print(f"\nQuestion: {args.question}")
    print(f"Answer:   {answer}")

    if patch_loops is not None:
        out_path = render_foveated_heatmap(
            img_tensor[0].cpu(), patch_loops, max_loops=cfg.max_loops, out_path=args.heatmap_out
        )
        print(f"\nFoveated Heatmap saved -> {out_path}")
        print(format_ascii_heatmap(patch_loops, max_loops=cfg.max_loops))


if __name__ == "__main__":
    main()
