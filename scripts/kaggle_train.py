"""Resumable Kaggle training & distillation script for smallestAI-Vision.

Supports:
  1. Automatic checkpoint discovery & resume across Kaggle sessions
     (/kaggle/working/checkpoints/latest.pt or /kaggle/input/*/latest.pt).
  2. Atomic checkpoint saves (temp file + os.replace), rolling retention,
     and clean early-exit before Kaggle's session time limit (--max-minutes).
  3. Graceful SIGINT/SIGTERM save-before-exit.
  4. Real Hugging Face VLM teacher distillation (--mode hf) or local/CPU
     verification (--mode synthetic).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import json
import math
import os
from pathlib import Path
import queue
import random
import signal
import sys
import threading
import time
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow running directly as `python scripts/kaggle_train.py` without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smallestai.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from smallestai.config import DistillConfig, ModelConfig
from smallestai.distill import DistillationLoss
from smallestai.heatmap import render_foveated_heatmap
from smallestai.model import SmallestVisionModel
from smallestai.muon import MuonAdamWHybrid
from smallestai.vision_stem import letterbox_image


class StopRequested:
    """Tracks SIGINT/SIGTERM so the current step finishes and saves cleanly."""

    def __init__(self) -> None:
        self.triggered = False
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum: int, _frame: object) -> None:
        print(f"\n[signal {signum}] Will save checkpoint and exit cleanly after current step...")
        self.triggered = True


def default_checkpoint_dir() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/checkpoints")
    return REPO_ROOT / "checkpoints"


def cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer: MuonAdamWHybrid, base_muon: float, base_adamw: float, mult: float) -> None:
    optimizer.muon_lr = base_muon * mult
    for group in optimizer.adamw.param_groups:
        group["lr"] = base_adamw * mult


def prune_old_step_checkpoints(ckpt_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    step_files = sorted(ckpt_dir.glob("step_*.pt"))
    for old in step_files[:-keep_last]:
        old.unlink(missing_ok=True)


def synthetic_batch_iterator(
    vocab_size: int,
    batch_size: int,
    text_len: int,
    image_size: int,
    device: torch.device,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    while True:
        images = torch.rand((batch_size, 3, image_size, image_size), device=device)
        input_ids = torch.randint(0, vocab_size, (batch_size, text_len), device=device)
        target_ids = torch.roll(input_ids, shifts=-1, dims=1)
        target_ids[:, -1] = -100
        yield images, input_ids, target_ids


def _parse_dataset_specs(dataset_name: str, dataset_config: str | None) -> list[tuple[str, str | None]]:
    """Parse comma-separated configs or repo:config specs into (repo_id, config_name) pairs."""
    if not dataset_config:
        return [(dataset_name, None)]
    specs: list[tuple[str, str | None]] = []
    for raw in dataset_config.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" in item:
            repo, cfg = item.split(":", 1)
            specs.append((repo.strip(), cfg.strip() or None))
        elif "/" in item:
            specs.append((item, None))
        else:
            specs.append((dataset_name, item))
    return specs or [(dataset_name, None)]


def build_hf_stream(
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    processor: object,
    batch_size: int,
    text_len: int,
    image_size: int,
    device: torch.device | None,
    rank: int = 0,
    world_size: int = 1,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]]:
    """Stream & round-robin mix image+text QA examples across one or more HF datasets."""
    from datasets import load_dataset
    from PIL import Image
    import torchvision.transforms.functional as TF

    specs = _parse_dataset_specs(dataset_name, dataset_config)
    tokenizer = getattr(processor, "tokenizer", processor)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def open_iter(repo: str, cfg: str | None, max_attempts: int = 3):
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                ds = load_dataset(repo, cfg, split=split, streaming=True)
                return iter(ds)
            except Exception as exc:
                last_exc = exc
                print(
                    f"[stream warn] opening {repo}:{cfg} attempt {attempt + 1}/{max_attempts} failed ({exc})",
                    flush=True,
                )
                time.sleep(min(6.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"Failed to open {repo}:{cfg}: {last_exc}")

    def extract_pair(row: dict) -> tuple[Image.Image | None, str]:
        img = row.get("image")
        if img is None and isinstance(row.get("images"), list) and row["images"]:
            img = row["images"][0]
        if isinstance(row.get("texts"), list) and row["texts"]:
            turn = random.choice(row["texts"])
            text = f"User: {turn.get('user', '')}\nAssistant: {turn.get('assistant', '')}"
        elif "instruction" in row and ("bbox" in row or "point" in row or "answer" in row):
            ans = row.get("bbox", row.get("point", row.get("answer", "")))
            if isinstance(ans, list):
                ans = [round(v, 3) if isinstance(v, float) else v for v in ans]
            text = f"User: Locate UI element: {row['instruction']}\nAssistant: {ans}"
        elif "question" in row and ("answer" in row or "answers" in row):
            ans = row.get("answer", row.get("answers", ""))
            if isinstance(ans, list) and ans:
                ans = ans[0]
            text = f"User: {row['question']}\nAssistant: {ans}"
        elif "caption" in row:
            text = f"User: Describe this image.\nAssistant: {row['caption']}"
        elif "text" in row:
            text = str(row["text"])
        else:
            text = "Describe this image."
        if img is not None and not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        if img is not None:
            if img.width < 8 or img.height < 8:
                return None, text
            img = letterbox_image(img, image_size)
        return img, text

    def _raw_iter() -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]]:
        streams: list[dict] = []
        for r, c in specs:
            try:
                streams.append({"repo": r, "cfg": c, "it": open_iter(r, c), "failures": 0})
            except Exception as exc:
                print(f"[stream warn] deferring {r}:{c} ({exc})", flush=True)
                streams.append({"repo": r, "cfg": c, "it": None, "failures": 1})
        if all(s["it"] is None for s in streams):
            raise RuntimeError(f"Could not open any dataset streams from {specs}")

        stream_idx = 0
        imgs_t, pil_imgs, texts = [], [], []
        seen = 0
        while streams:
            pos = stream_idx % len(streams)
            cur = streams[pos]
            stream_idx += 1
            try:
                if cur["it"] is None:
                    cur["it"] = open_iter(cur["repo"], cur["cfg"], max_attempts=1)
                row = next(cur["it"])
                cur["failures"] = 0
            except StopIteration:
                cur["it"] = None
                continue
            except Exception as exc:
                cur["failures"] += 1
                cur["it"] = None
                print(
                    f"[stream warn] {cur['repo']}:{cur['cfg']} ({exc}); failure {cur['failures']}/5",
                    flush=True,
                )
                if cur["failures"] >= 5 and len(streams) > 1:
                    print(f"[stream warn] dropping failing stream {cur['repo']}:{cur['cfg']}", flush=True)
                    streams.pop(pos)
                    continue
                if cur["failures"] >= 5:
                    raise RuntimeError(f"All dataset streams failed ({cur['repo']}:{cur['cfg']})") from exc
                time.sleep(1.0)
                continue

            seen += 1
            if world_size > 1 and (seen % world_size) != rank:
                continue
            img, text = extract_pair(row)
            if img is None:
                continue
            imgs_t.append(TF.to_tensor(img))
            pil_imgs.append(img)
            texts.append(text)
            if len(imgs_t) == batch_size:
                enc = tokenizer(
                    texts,
                    truncation=True,
                    max_length=text_len,
                    padding="max_length",
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"]
                attn_mask = enc["attention_mask"]
                target_ids = torch.roll(input_ids, shifts=-1, dims=1)
                target_ids[:, -1] = -100
                target_ids[target_ids == pad_id] = -100
                yield (
                    torch.stack(imgs_t, dim=0),
                    input_ids,
                    attn_mask,
                    target_ids,
                    pil_imgs,
                )
                imgs_t, pil_imgs, texts = [], [], []

    # Background prefetch so HF image downloading overlaps with GPU training
    q: queue.Queue = queue.Queue(maxsize=4)

    def _producer() -> None:
        try:
            for item in _raw_iter():
                q.put(("OK", item))
        except Exception as exc:
            q.put(("ERR", exc))

    threading.Thread(target=_producer, daemon=True).start()
    while True:
        kind, payload = q.get()
        if kind == "ERR":
            raise payload
        imgs_cpu, ids_cpu, mask_cpu, tgt_cpu, pil_imgs = payload
        if device is None:
            yield imgs_cpu, ids_cpu, mask_cpu, tgt_cpu, pil_imgs
        else:
            yield (
                imgs_cpu.to(device, non_blocking=True),
                ids_cpu.to(device, non_blocking=True),
                mask_cpu.to(device, non_blocking=True),
                tgt_cpu.to(device, non_blocking=True),
                pil_imgs,
            )


def check_hf_dependencies(need_teacher: bool) -> None:
    """Fail fast with exact pip install hint before downloading weights."""
    required = ["transformers", "datasets", "torchvision"]
    if need_teacher:
        required.append("num2words")
    missing = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise ImportError(
            f"Missing required packages for --mode hf: {', '.join(missing)}. "
            f"Install with: pip install -q {' '.join(missing)}"
        )


def build_aligned_teacher_inputs(
    processor: object,
    pil_imgs: list,
    text_input_ids: torch.Tensor,
    text_attn_mask: torch.Tensor,
    device: torch.device,
    model_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Build teacher multimodal inputs so <image> tokens are preserved and text tokens align 1:1."""
    if hasattr(processor, "apply_chat_template"):
        try:
            img_prompt = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}]}],
                add_generation_prompt=False,
                tokenize=False,
            )
        except Exception:
            img_prompt = "<image>"
    else:
        img_prompt = "<image>"

    prompts = [img_prompt] * len(pil_imgs)
    # SmolVLM/Idefics3 processors expect nested [[img], ...] for 1 image per batch item;
    # fall back to flat [img, ...] for processors that only accept a flat list.
    try:
        img_inputs = processor(
            images=[[img] for img in pil_imgs],
            text=prompts,
            padding=True,
            return_tensors="pt",
        )
    except (ValueError, TypeError):
        img_inputs = processor(
            images=pil_imgs,
            text=prompts,
            padding=True,
            return_tensors="pt",
        )

    prefix_ids = img_inputs["input_ids"].to(device)
    prefix_mask = img_inputs.get("attention_mask", torch.ones_like(prefix_ids)).to(device)

    full_ids = torch.cat([prefix_ids, text_input_ids.to(device)], dim=1)
    full_mask = torch.cat([prefix_mask, text_attn_mask.to(device)], dim=1)

    model_inputs: dict[str, torch.Tensor] = {
        "input_ids": full_ids,
        "attention_mask": full_mask,
    }
    for k, v in img_inputs.items():
        if k not in ("input_ids", "attention_mask") and isinstance(v, torch.Tensor):
            t = v.to(device)
            if model_dtype is not None and torch.is_floating_point(t):
                t = t.to(dtype=model_dtype)
            model_inputs[k] = t
    return model_inputs


def load_hf_teacher(teacher_id: str, device: torch.device, amp_dtype: torch.dtype):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    print(f"Loading HF teacher: {teacher_id}")
    processor = AutoProcessor.from_pretrained(teacher_id)
    # Disable multi-crop splitting so SmolVLM2 encodes 1 frame per image instead of 5-17 tiles
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None and hasattr(img_proc, "do_image_splitting"):
        img_proc.do_image_splitting = False
    target_dtype = amp_dtype if device.type == "cuda" else torch.float32
    try:
        teacher = AutoModelForImageTextToText.from_pretrained(
            teacher_id,
            dtype=target_dtype,
        )
    except TypeError:
        teacher = AutoModelForImageTextToText.from_pretrained(
            teacher_id,
            torch_dtype=target_dtype,
        )
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, processor


def resolve_resume_path(resume_arg: str, ckpt_dir: Path) -> Path | None:
    if resume_arg.lower() == "none":
        return None
    if resume_arg.lower() == "auto":
        search_dirs: list[str | Path] = [ckpt_dir]
        if Path("/kaggle/input").exists():
            search_dirs.append(Path("/kaggle/input"))
        return find_latest_checkpoint(search_dirs)
    p = Path(resume_arg)
    if not p.exists():
        raise FileNotFoundError(f"Requested resume checkpoint does not exist: {p}")
    return p


class _TupleStudent(nn.Module):
    """Adapts ModelOutput dataclass into plain tensors for single-process nn.DataParallel."""

    def __init__(self, model: SmallestVisionModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(input_ids, images=images, hard_exit=False)
        patch_loops = (
            out.patch_loops
            if out.patch_loops is not None
            else torch.zeros_like(out.expected_loops[:, :1]).unsqueeze(-1)
        )
        return (out.logits, out.hidden_states, out.expected_loops, out.halt_probs, patch_loops)


def _run_teacher_slice(
    teacher: nn.Module,
    processor: object,
    pil_slice: list,
    ids_slice: torch.Tensor,
    mask_slice: torch.Tensor,
    target_device: torch.device,
    out_device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    teacher_dtype = next(teacher.parameters()).dtype
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
    dev_ctx = torch.cuda.device(target_device) if target_device.type == "cuda" else nullcontext()
    with dev_ctx, torch.no_grad(), amp_ctx:
        t_inputs = build_aligned_teacher_inputs(
            processor,
            pil_slice,
            ids_slice,
            mask_slice,
            target_device,
            model_dtype=teacher_dtype,
        )
        t_out = teacher(**t_inputs, output_hidden_states=True)
        t_len = ids_slice.size(1)
        logits = t_out.logits[:, -t_len:, :].to(out_device)
        hidden = t_out.hidden_states[-1][:, -t_len:, :].to(out_device)
        if target_device.type == "cuda" and target_device != out_device:
            torch.cuda.synchronize(target_device)
        return logits, hidden


def _diagnose_nan(
    raw_model: SmallestVisionModel,
    input_ids: torch.Tensor,
    images: torch.Tensor,
) -> str:
    """Pinpoint the exact layer/module where non-finite values first appear."""
    parts = [
        f"images_ok={bool(torch.isfinite(images).all())} range=[{float(images.min()):.3g},{float(images.max()):.3g}]",
        f"ids_range=[{int(input_ids.min())},{int(input_ids.max())}]",
    ]
    hooks = []
    first_bad: list[str] = []

    def _make_hook(name: str):
        def _hook(_mod, _inp, out) -> None:
            if first_bad:
                return
            tensors = out if isinstance(out, tuple) else (out,)
            for t in tensors:
                if isinstance(t, torch.Tensor) and not torch.isfinite(t).all():
                    first_bad.append(name)
                    break
        return _hook

    hooks.append(raw_model.vision_stem.register_forward_hook(_make_hook("vision_stem")))
    hooks.append(raw_model.engram.register_forward_hook(_make_hook("engram")))
    for i, b in enumerate(raw_model.prelude):
        hooks.append(b.register_forward_hook(_make_hook(f"prelude[{i}]")))
    for i, b in enumerate(raw_model.loop_core):
        hooks.append(b.register_forward_hook(_make_hook(f"loop_core[{i}]")))
    for i, c in enumerate(raw_model.cross_pass_controllers):
        hooks.append(c.register_forward_hook(_make_hook(f"cross_pass[{i}]")))
    hooks.append(raw_model.mor_router.register_forward_hook(_make_hook("mor_router")))
    for i, b in enumerate(raw_model.coda):
        hooks.append(b.register_forward_hook(_make_hook(f"coda[{i}]")))

    try:
        with torch.no_grad():
            s_out = raw_model(input_ids, images=images, hard_exit=False)
        max_w = max(float(p.detach().abs().max()) for p in raw_model.parameters())
        parts.append(f"single_gpu_logits_ok={bool(torch.isfinite(s_out.logits).all())}")
        parts.append(f"single_gpu_loops_ok={bool(torch.isfinite(s_out.expected_loops).all())}")
        parts.append(f"max_param_abs={max_w:.3g}")
        parts.append(f"first_bad_module={first_bad[0] if first_bad else 'none'}")
    except Exception as exc:
        parts.append(f"single_gpu_diag_err={exc}")
    finally:
        for h in hooks:
            h.remove()
    return ", ".join(parts)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Resumable Kaggle training for smallestAI-Vision")
    parser.add_argument("--preset", choices=["56m", "32m"], default="56m")
    parser.add_argument("--mode", choices=["hf", "synthetic"], default="hf")
    parser.add_argument("--teacher", type=str, default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    parser.add_argument("--dataset", type=str, default="HuggingFaceM4/the_cauldron")
    parser.add_argument(
        "--dataset-config",
        type=str,
        default="docvqa,screen2words,vqav2,chartqa,ai2d,textvqa",
        help="Comma-separated configs in --dataset, or repo:config overrides",
    )
    parser.add_argument("--split", type=str, default="train")

    parser.add_argument("--total-steps", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--text-len", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--bitlinear", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Save activation VRAM on T4/P100")
    parser.add_argument(
        "--multi-gpu",
        choices=["pipeline", "single"],
        default="pipeline",
        help="pipeline: async overlap Teacher on cuda:1 + Student on cuda:0; single: cuda:0 only",
    )

    parser.add_argument("--muon-lr", type=float, default=0.003)
    parser.add_argument("--adamw-lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", type=str, default=str(default_checkpoint_dir()))
    parser.add_argument("--resume", type=str, default="auto", help="auto | none | /path/to/ckpt.pt")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-minutes", type=float, default=500.0, help="Graceful stop before Kaggle timeout")
    args = parser.parse_args()

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_ids = list(range(n_gpus)) if n_gpus >= 1 else []
    device = torch.device("cuda:0" if gpu_ids else "cpu")
    use_async_pipeline = (
        args.multi_gpu == "pipeline"
        and n_gpus >= 2
        and args.mode == "hf"
        and args.teacher.lower() != "none"
    )
    teacher_device = torch.device("cuda:1") if use_async_pipeline else device
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    # Run student in fp32 on T4 (float16) to eliminate fp16 NaN overflows; use bfloat16 where supported
    student_use_amp = use_amp and (amp_dtype == torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    cfg = ModelConfig.preset_56m() if args.preset == "56m" else ModelConfig.preset_32m()
    cfg.use_bitlinear = args.bitlinear
    cfg.use_grad_checkpoint = args.grad_checkpoint
    dcfg = DistillConfig(
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        seq_len=args.text_len,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stopper = StopRequested()

    raw_model = SmallestVisionModel(cfg).to(device)
    optimizer = MuonAdamWHybrid(
        raw_model,
        muon_lr=dcfg.muon_lr,
        adamw_lr=dcfg.adamw_lr,
        weight_decay=dcfg.weight_decay,
    )
    criterion = DistillationLoss(cfg, dcfg)

    start_step = 0
    best_loss = float("inf")
    resume_path = resolve_resume_path(args.resume, ckpt_dir)
    if resume_path is not None:
        start_step, best_loss, _ = load_checkpoint(
            resume_path,
            model=raw_model,
            optimizer=optimizer,
            scaler=scaler if scaler.is_enabled() else None,
            map_location=device,
            restore_rng=True,
        )
        print(f"Resumed from {resume_path} at step={start_step}, best_loss={best_loss:.4f}")
    else:
        gpu_desc = (
            f"Async Dual-GPU Pipeline: Student on {device} | Teacher on {teacher_device}"
            if use_async_pipeline
            else f"{device}"
        )
        print(f"Starting fresh training for {cfg.name} on {gpu_desc} (saving to {ckpt_dir})")

    teacher = None
    if args.mode == "hf":
        check_hf_dependencies(need_teacher=(args.teacher.lower() != "none"))
        if args.teacher.lower() != "none":
            teacher, processor = load_hf_teacher(args.teacher, teacher_device, amp_dtype)
        else:
            from transformers import AutoTokenizer
            processor = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
        print(f"Streaming first batch from {args.dataset} ({args.dataset_config or 'default'})...")
        batch_iter = build_hf_stream(
            args.dataset,
            args.dataset_config or None,
            args.split,
            processor,
            args.batch_size,
            args.text_len,
            args.image_size,
            None if use_async_pipeline else device,
        )
    else:
        batch_iter = synthetic_batch_iterator(
            cfg.vocab_size, args.batch_size, args.text_len, args.image_size, device
        )

    metrics_file = ckpt_dir / "metrics.jsonl"
    session_start = time.monotonic()

    def persist(step_num: int, current_loss: float, preview_img: torch.Tensor | None, preview_loops: torch.Tensor | None) -> None:
        nonlocal best_loss
        is_best = current_loss < best_loss
        if is_best:
            best_loss = current_loss
        latest = save_checkpoint(
            ckpt_dir / "latest.pt",
            model=raw_model,
            optimizer=optimizer,
            step=step_num,
            best_val_loss=best_loss,
            model_cfg=cfg,
            distill_cfg=dcfg,
            scaler=scaler if scaler.is_enabled() else None,
        )
        step_ckpt = save_checkpoint(
            ckpt_dir / f"step_{step_num:06d}.pt",
            model=raw_model,
            optimizer=optimizer,
            step=step_num,
            best_val_loss=best_loss,
            model_cfg=cfg,
            distill_cfg=dcfg,
            scaler=scaler if scaler.is_enabled() else None,
        )
        prune_old_step_checkpoints(ckpt_dir, args.keep_last)
        if is_best:
            save_checkpoint(
                ckpt_dir / "best.pt",
                model=raw_model,
                optimizer=optimizer,
                step=step_num,
                best_val_loss=best_loss,
                model_cfg=cfg,
                distill_cfg=dcfg,
                scaler=scaler if scaler.is_enabled() else None,
            )
        if preview_img is not None and preview_loops is not None:
            render_foveated_heatmap(
                preview_img,
                preview_loops,
                max_loops=cfg.max_loops,
                out_path=ckpt_dir / f"preview_step_{step_num:06d}.png",
            )
        print(f"Saved checkpoint: {latest} & {step_ckpt} (best_loss={best_loss:.4f})")

    raw_model.train()
    if device.type == "cuda":
        # Warm up cuSOLVER/MAGMA triangular solver once on main thread before training
        _eye = torch.eye(2, device=device, dtype=torch.float32)
        torch.linalg.solve_triangular(_eye, _eye, upper=False, unitriangular=True)
    last_loss_val = best_loss
    last_preview_img = None
    last_preview_loops = None
    stop_event = threading.Event()
    ready_queue: queue.Queue = queue.Queue(maxsize=2)

    if use_async_pipeline and teacher is not None:
        def _teacher_worker() -> None:
            try:
                while not stop_event.is_set():
                    imgs_cpu, ids_cpu, mask_cpu, tgt_cpu, pil_imgs = next(batch_iter)
                    t_logits, t_hidden = _run_teacher_slice(
                        teacher,
                        processor,
                        pil_imgs,
                        ids_cpu,
                        mask_cpu,
                        teacher_device,
                        device,
                        amp_dtype,
                        use_amp,
                    )
                    item = (
                        imgs_cpu.to(device),
                        ids_cpu.to(device),
                        tgt_cpu.to(device),
                        t_logits,
                        t_hidden,
                    )
                    while not stop_event.is_set():
                        try:
                            ready_queue.put(("OK", item), timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:
                ready_queue.put(("ERR", exc))

        threading.Thread(target=_teacher_worker, daemon=True).start()

    try:
        for step in range(start_step + 1, args.total_steps + 1):
            t0 = time.perf_counter()
            lr_mult = cosine_lr_multiplier(step - 1, args.warmup_steps, args.total_steps)
            set_optimizer_lr(optimizer, dcfg.muon_lr, dcfg.adamw_lr, lr_mult)
            optimizer.zero_grad()

            accum_metrics: dict[str, float] = {}
            for _ in range(args.grad_accum):
                if use_async_pipeline and teacher is not None:
                    kind, payload = ready_queue.get()
                    if kind == "ERR":
                        raise payload
                    images, input_ids, target_ids, teacher_logits, teacher_hidden = payload
                    if step == start_step + 1:
                        print("[step 1] async teacher batch ready, running student on cuda:0...", flush=True)
                else:
                    batch = next(batch_iter)
                    if step == start_step + 1:
                        print("[step 1] batch fetched, running teacher...", flush=True)
                    if args.mode == "hf":
                        images, input_ids, text_attn_mask, target_ids, pil_imgs = batch
                    else:
                        images, input_ids, target_ids = batch
                        text_attn_mask = None

                    teacher_logits = None
                    teacher_hidden = None
                    if teacher is not None:
                        teacher_logits, teacher_hidden = _run_teacher_slice(
                            teacher,
                            processor,
                            pil_imgs,
                            input_ids,
                            text_attn_mask,
                            teacher_device,
                            device,
                            amp_dtype,
                            use_amp,
                        )
                    if step == start_step + 1:
                        print("[step 1] teacher done, running student forward+backward...", flush=True)

                student_amp_ctx = (
                    torch.amp.autocast("cuda", dtype=amp_dtype)
                    if student_use_amp
                    else nullcontext()
                )
                with student_amp_ctx:
                    out = raw_model(input_ids, images=images, hard_exit=False)
                    loss, m = criterion(
                        out,
                        target_ids,
                        teacher_logits=teacher_logits,
                        teacher_hidden=teacher_hidden,
                    )
                    if not torch.isfinite(loss):
                        t_ok = True if teacher_logits is None else bool(torch.isfinite(teacher_logits).all())
                        th_ok = True if teacher_hidden is None else bool(torch.isfinite(teacher_hidden).all())
                        s_ok = bool(torch.isfinite(out.logits).all())
                        l_ok = bool(torch.isfinite(out.expected_loops).all())
                        del out, loss
                        if use_amp:
                            torch.cuda.empty_cache()
                        diag = _diagnose_nan(raw_model, input_ids, images)
                        raise RuntimeError(
                            f"Non-finite loss at step {step}: "
                            f"teacher_logits_ok={t_ok}, teacher_hidden_ok={th_ok}, "
                            f"student_logits_ok={s_ok}, expected_loops_ok={l_ok} | {diag}"
                        )
                    scaled_loss = loss / float(args.grad_accum)

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                for k, v in m.items():
                    accum_metrics[k] = accum_metrics.get(k, 0.0) + v / float(args.grad_accum)
                last_preview_img = images[0].detach()
                last_preview_loops = out.patch_loops[0].detach() if out.patch_loops is not None else None

            if scaler.is_enabled():
                inv_scale = 1.0 / max(1e-8, float(scaler.get_scale()))
                for p in optimizer.muon_params:
                    if p.grad is not None:
                        p.grad.mul_(inv_scale)
                scaler.unscale_(optimizer.adamw)

            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), dcfg.grad_clip)
            if not torch.isfinite(grad_norm):
                bad_grads = [
                    n
                    for n, p in raw_model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()
                ]
                print(
                    f"[step {step}] Non-finite grad_norm ({grad_norm}) | "
                    f"bad={bad_grads[:5]} (n={len(bad_grads)}) | "
                    f"ce={accum_metrics.get('ce', 0.0):.3f} kl={accum_metrics.get('kl', 0.0):.3f} "
                    f"cka={accum_metrics.get('cka', 0.0):.3f}; skipping step.",
                    flush=True,
                )
                optimizer.zero_grad()
                continue

            if scaler.is_enabled():
                has_nonfinite = any(
                    p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in optimizer.muon_params
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer.adamw)
                scaler.update()
                if not has_nonfinite and scaler.get_scale() >= old_scale:
                    saved_adamw = optimizer.adamw
                    class _NoOpOpt:
                        def step(self) -> None:
                            pass
                    optimizer.adamw = _NoOpOpt()  # type: ignore[assignment]
                    optimizer.step()
                    optimizer.adamw = saved_adamw
            else:
                optimizer.step()

            last_loss_val = accum_metrics["total"]
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if step % args.log_every == 0 or step == start_step + 1:
                row = {"step": step, "lr_mult": lr_mult, "ms": round(dt_ms, 1), **accum_metrics}
                with metrics_file.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                mem_info = ""
                if use_amp and gpu_ids:
                    mem_parts = [f"gpu{g}={torch.cuda.max_memory_allocated(g)/1e9:.1f}GB" for g in gpu_ids]
                    mem_info = " | " + " ".join(mem_parts)
                print(
                    f"step {step:05d}/{args.total_steps:05d} | total={accum_metrics['total']:.4f} "
                    f"ce={accum_metrics['ce']:.4f} loops={accum_metrics['avg_loops']:.2f} "
                    f"lr_x={lr_mult:.3f} ({dt_ms:.1f} ms){mem_info}"
                )

            elapsed_min = (time.monotonic() - session_start) / 60.0
            time_limit_hit = args.max_minutes > 0 and elapsed_min >= args.max_minutes
            if step % args.save_every == 0 or step == args.total_steps or stopper.triggered or time_limit_hit:
                persist(step, last_loss_val, last_preview_img, last_preview_loops)
                if stopper.triggered or time_limit_hit:
                    reason = "signal" if stopper.triggered else f"max-minutes ({args.max_minutes})"
                    print(f"Stopping cleanly due to {reason} at step {step}. Re-run with --resume auto to continue.")
                    break
    finally:
        stop_event.set()
        while not ready_queue.empty():
            try:
                ready_queue.get_nowait()
            except queue.Empty:
                break


if __name__ == "__main__":
    main()
