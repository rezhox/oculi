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
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
from typing import Iterator

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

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


def build_hf_stream(
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    processor: object,
    batch_size: int,
    text_len: int,
    image_size: int,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]]:
    """Stream image+text QA examples from Hugging Face datasets."""
    from datasets import load_dataset
    from PIL import Image
    import torchvision.transforms.functional as TF

    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def extract_pair(row: dict) -> tuple[Image.Image | None, str]:
        img = row.get("image")
        if img is None and isinstance(row.get("images"), list) and row["images"]:
            img = row["images"][0]
        if isinstance(row.get("texts"), list) and row["texts"]:
            turn = row["texts"][0]
            text = f"User: {turn.get('user', '')}\nAssistant: {turn.get('assistant', '')}"
        elif "question" in row and "answer" in row:
            text = f"User: {row['question']}\nAssistant: {row['answer']}"
        elif "text" in row:
            text = str(row["text"])
        else:
            text = "Describe this image."
        if img is not None and not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        if img is not None:
            img = img.convert("RGB").resize((image_size, image_size))
        return img, text

    def _raw_iter() -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]]:
        while True:
            imgs_t, pil_imgs, texts = [], [], []
            for idx, row in enumerate(ds):
                if world_size > 1 and (idx % world_size) != rank:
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
        for item in _raw_iter():
            q.put(item)

    threading.Thread(target=_producer, daemon=True).start()
    while True:
        imgs_cpu, ids_cpu, mask_cpu, tgt_cpu, pil_imgs = q.get()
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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_worker(rank: int, world_size: int, port: int, args: argparse.Namespace) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    # Kaggle T4x2 Docker VMs block GPU-direct PCIe P2P; disabling P2P prevents NCCL 100%-GPU hang
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    _run_worker(args)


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
    parser.add_argument("--dataset-config", type=str, default="docvqa")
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
        choices=["ddp", "pipeline", "single"],
        default="ddp",
        help="ddp: auto-spawn parallel DDP across all GPUs; pipeline: split student/teacher; single: cuda:0 only",
    )

    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--adamw-lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", type=str, default=str(default_checkpoint_dir()))
    parser.add_argument("--resume", type=str, default="auto", help="auto | none | /path/to/ckpt.pt")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-minutes", type=float, default=500.0, help="Graceful stop before Kaggle timeout")
    args = parser.parse_args()

    is_ddp = "LOCAL_RANK" in os.environ and torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not is_ddp and args.multi_gpu == "ddp" and n_gpus >= 2:
        port = _find_free_port()
        print(
            f"Detected {n_gpus} GPUs — spawning {n_gpus} parallel DDP workers (port {port})...",
            flush=True,
        )
        mp.spawn(_spawn_worker, args=(n_gpus, port, args), nprocs=n_gpus, join=True)
        return

    _run_worker(args)


def _run_worker(args: argparse.Namespace) -> None:
    is_ddp = "LOCAL_RANK" in os.environ and torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if is_ddp:
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        try:
            dist.init_process_group(
                backend="nccl",
                device_id=device,
                timeout=timedelta(minutes=5),
            )
        except TypeError:
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=5))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        teacher_device = device
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        teacher_device = (
            torch.device("cuda:1")
            if (args.multi_gpu == "pipeline" and n_gpus >= 2 and args.teacher.lower() != "none")
            else device
        )

    is_main = rank == 0
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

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
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()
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
        if is_main:
            print(f"Resumed from {resume_path} at step={start_step}, best_loss={best_loss:.4f}")
    elif is_main:
        gpu_desc = (
            f"DDP world_size={world_size} (rank0 on {device})"
            if is_ddp
            else (
                f"Dual-GPU pipeline: Student on {device} | Teacher on {teacher_device}"
                if teacher_device != device
                else f"{device}"
            )
        )
        print(f"Starting fresh training for {cfg.name} on {gpu_desc} (saving to {ckpt_dir})")

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False)
        if is_ddp
        else raw_model
    )

    teacher = None
    if args.mode == "hf":
        check_hf_dependencies(need_teacher=(args.teacher.lower() != "none"))
        if args.teacher.lower() != "none":
            if is_ddp:
                # Download/cache on rank 0 first so rank 1 loads cleanly from local HF cache
                if is_main:
                    teacher, processor = load_hf_teacher(args.teacher, teacher_device, amp_dtype)
                dist.barrier()
                if not is_main:
                    teacher, processor = load_hf_teacher(args.teacher, teacher_device, amp_dtype)
                dist.barrier()
            else:
                teacher, processor = load_hf_teacher(args.teacher, teacher_device, amp_dtype)
        else:
            from transformers import AutoTokenizer
            processor = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
        if is_main:
            print(f"Streaming first batch from {args.dataset} ({args.dataset_config or 'default'})...", flush=True)
        batch_iter = build_hf_stream(
            args.dataset,
            args.dataset_config or None,
            args.split,
            processor,
            args.batch_size,
            args.text_len,
            args.image_size,
            device,
            rank=rank,
            world_size=world_size,
        )
    else:
        batch_iter = synthetic_batch_iterator(
            cfg.vocab_size, args.batch_size, args.text_len, args.image_size, device
        )

    metrics_file = ckpt_dir / "metrics.jsonl"
    session_start = time.monotonic()

    def persist(step_num: int, current_loss: float, preview_img: torch.Tensor | None, preview_loops: torch.Tensor | None) -> None:
        nonlocal best_loss
        if not is_main:
            return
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

    model.train()
    last_loss_val = best_loss
    last_preview_img = None
    last_preview_loops = None

    for step in range(start_step + 1, args.total_steps + 1):
        t0 = time.perf_counter()
        lr_mult = cosine_lr_multiplier(step - 1, args.warmup_steps, args.total_steps)
        set_optimizer_lr(optimizer, dcfg.muon_lr, dcfg.adamw_lr, lr_mult)
        optimizer.zero_grad()

        accum_metrics: dict[str, float] = {}
        for _ in range(args.grad_accum):
            batch = next(batch_iter)
            if args.mode == "hf":
                images, input_ids, text_attn_mask, target_ids, pil_imgs = batch
            else:
                images, input_ids, target_ids = batch
                text_attn_mask = None

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if use_amp
                else nullcontext()
            )
            teacher_logits = None
            teacher_hidden = None
            if teacher is not None:
                teacher_dtype = next(teacher.parameters()).dtype
                with torch.no_grad(), amp_ctx:
                    t_inputs = build_aligned_teacher_inputs(
                        processor,
                        pil_imgs,
                        input_ids,
                        text_attn_mask,
                        teacher_device,
                        model_dtype=teacher_dtype,
                    )
                    t_out = teacher(**t_inputs, output_hidden_states=True)
                    t_len = input_ids.size(1)
                    teacher_logits = t_out.logits[:, -t_len:, :].to(device, non_blocking=True)
                    teacher_hidden = t_out.hidden_states[-1][:, -t_len:, :].to(device, non_blocking=True)

            with amp_ctx:
                out = model(input_ids, images=images, hard_exit=False)
                loss, m = criterion(
                    out,
                    target_ids,
                    teacher_logits=teacher_logits,
                    teacher_hidden=teacher_hidden,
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

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), dcfg.grad_clip)

        if scaler.is_enabled():
            has_nonfinite = any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in optimizer.muon_params
            )
            if is_ddp:
                nf_t = torch.tensor([1 if has_nonfinite else 0], device=device)
                dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
                has_nonfinite = bool(nf_t.item())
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

        if is_main and (step % args.log_every == 0 or step == start_step + 1):
            row = {"step": step, "lr_mult": lr_mult, "ms": round(dt_ms, 1), **accum_metrics}
            with metrics_file.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"step {step:05d}/{args.total_steps:05d} | total={accum_metrics['total']:.4f} "
                f"ce={accum_metrics['ce']:.4f} loops={accum_metrics['avg_loops']:.2f} "
                f"lr_x={lr_mult:.3f} ({dt_ms:.1f} ms)"
            )

        elapsed_min = (time.monotonic() - session_start) / 60.0
        time_limit_hit = args.max_minutes > 0 and elapsed_min >= args.max_minutes
        if is_ddp:
            # Broadcast stop decision from rank 0 so all ranks exit cleanly together
            stop_flag = torch.tensor([1 if (stopper.triggered or time_limit_hit) else 0], device=device)
            dist.broadcast(stop_flag, src=0)
            should_stop = bool(stop_flag.item())
        else:
            should_stop = stopper.triggered or time_limit_hit

        if step % args.save_every == 0 or step == args.total_steps or should_stop:
            if is_ddp:
                dist.barrier()
            persist(step, last_loss_val, last_preview_img, last_preview_loops)
            if should_stop:
                if is_main:
                    reason = "signal" if stopper.triggered else f"max-minutes ({args.max_minutes})"
                    print(f"Stopping cleanly due to {reason} at step {step}. Re-run with --resume auto to continue.")
                break

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
