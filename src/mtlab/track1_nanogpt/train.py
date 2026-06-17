"""Single-file training loop for the char-level GPT (Track 1).

This mirrors nanoGPT's ``train.py`` but trimmed to the essentials and heavily
commented for learning. The flow is:

    1. Pick a TrainConfig (defaults below, overridable by a config module and
       by argparse on the command line).
    2. memory-map ``data/<dataset>/train.bin`` and ``val.bin`` (uint16 tokens)
       and read ``meta.pkl`` for the vocabulary size.
    3. Build the GPT, an AdamW optimizer, and a cosine LR schedule with warmup.
    4. Loop: sample a batch, forward/backward under bf16 autocast (Blackwell
       loves bf16), clip grads, step. Every ``eval_interval`` iters, estimate
       train+val loss and checkpoint the best val model to ``out_dir/ckpt.pt``.

The *point* of this exercise is to watch a tiny model overfit a tiny dataset:
training loss keeps falling while validation loss bottoms out and turns back
up. That divergence is the lesson, not a bug -- see docs/TRACK1.md.

Run examples (from the repo root):

    # prepare data first (one-time):
    python -m mtlab.track1_nanogpt.data.shakespeare_char.prepare

    # train with the canonical config, then override a couple knobs:
    python -m mtlab.track1_nanogpt.train --config shakespeare_char
    python -m mtlab.track1_nanogpt.train --config shakespeare_char --max_iters 2000 --device cuda
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
import pickle
import time
from contextlib import nullcontext
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch

from mtlab.track1_nanogpt.model import GPT, GPTConfig

# Directory layout: this file lives in src/mtlab/track1_nanogpt/, and the
# datasets live alongside it under data/<dataset>/.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_ROOT = os.path.join(_THIS_DIR, "data")


@dataclass
class TrainConfig:
    """All training knobs in one place (nanoGPT-style "configurator").

    A config module in ``config/`` may set any of these attributes at module
    scope to override the defaults; argparse flags then override those.
    """

    # --- data / io -------------------------------------------------------
    dataset: str = "shakespeare_char"  # subdir under data/ holding *.bin + meta.pkl
    out_dir: str = "out/shakespeare_char"  # where ckpt.pt is written
    # --- model size (forwarded into GPTConfig) ---------------------------
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256  # context length T
    dropout: float = 0.2
    bias: bool = False
    # --- optimization ----------------------------------------------------
    batch_size: int = 64  # number of sequences per step (B)
    max_iters: int = 5000  # total training iterations
    eval_interval: int = 250  # evaluate + maybe-checkpoint every N iters
    eval_iters: int = 200  # number of batches to average for each loss estimate
    learning_rate: float = 1e-3  # peak LR (small char model -> higher LR is fine)
    weight_decay: float = 1e-1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0  # clip global grad norm to this (0 disables)
    # --- learning-rate schedule (cosine decay with linear warmup) --------
    decay_lr: bool = True
    warmup_iters: int = 100  # linearly ramp LR up over the first N iters
    lr_decay_iters: int = 5000  # iter at which LR reaches min_lr (usually ~max_iters)
    min_lr: float = 1e-4  # floor LR (~learning_rate / 10 is typical)
    # --- system ----------------------------------------------------------
    device: str = "cuda"  # "cuda", "cuda:0", or "cpu"
    dtype: str = "bfloat16"  # bf16 is ideal on Blackwell; falls back if unsupported
    compile: bool = False  # torch.compile the model (faster, slower first step)
    seed: int = 1337


def apply_config_module(cfg: TrainConfig, config_name: str | None) -> None:
    """Overlay attributes from ``config/<config_name>.py`` onto ``cfg`` in place.

    The config modules are plain Python that assign module-level variables
    (e.g. ``max_iters = 5000``). We import the module and copy any variable that
    matches a TrainConfig field. This is the simple "configurator" pattern from
    nanoGPT, minus the exec()-of-arbitrary-files magic.
    """
    if not config_name:
        return
    module = importlib.import_module(f"mtlab.track1_nanogpt.config.{config_name}")
    valid = {f.name for f in fields(cfg)}
    for key in dir(module):
        if key in valid:
            setattr(cfg, key, getattr(module, key))


def apply_cli_overrides(cfg: TrainConfig, args: argparse.Namespace) -> None:
    """Overlay any argparse value the user explicitly passed (not None)."""
    for f in fields(cfg):
        val = getattr(args, f.name, None)
        if val is not None:
            setattr(cfg, f.name, val)


def get_batch(
    split: str,
    cfg: TrainConfig,
    data_dir: str,
    device_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (inputs, targets) from the memmapped split.

    We re-open the memmap every call (per the nanoGPT note) to avoid a memory
    leak from holding a single np.memmap across many iterations.

    Returns x, y each of shape (B, block_size). y is x shifted right by one --
    the next-token-prediction targets.
    """
    bin_path = os.path.join(data_dir, f"{split}.bin")
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    # Random starting offsets for B independent windows of length block_size.
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack(
        [torch.from_numpy(data[i : i + cfg.block_size].astype(np.int64)) for i in ix]
    )
    # Targets are the inputs shifted by one position.
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + cfg.block_size].astype(np.int64)) for i in ix]
    )
    if device_type == "cuda":
        # pin_memory + non_blocking lets the H2D copy overlap with compute.
        x = x.pin_memory().to(cfg.device, non_blocking=True)
        y = y.pin_memory().to(cfg.device, non_blocking=True)
    else:
        x, y = x.to(cfg.device), y.to(cfg.device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: GPT,
    cfg: TrainConfig,
    data_dir: str,
    device_type: str,
    ctx: Any,
) -> dict[str, float]:
    """Average loss over ``eval_iters`` batches for both train and val splits.

    Using many batches smooths out the noise from sampling random windows, so
    the printed numbers are stable enough to compare across checkpoints. We flip
    the model to eval() (disables dropout) and restore train() afterwards.
    """
    out: dict[str, float] = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            xb, yb = get_batch(split, cfg, data_dir, device_type)
            with ctx:
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it: int, cfg: TrainConfig) -> float:
    """Cosine learning-rate schedule with linear warmup.

    Three phases:
      1. it < warmup_iters: linearly ramp 0 -> learning_rate.
      2. warmup_iters <= it <= lr_decay_iters: cosine-decay learning_rate ->
         min_lr (smoothly, following half a cosine curve).
      3. it > lr_decay_iters: hold at min_lr.
    Warmup avoids early instability; cosine decay lets the model settle.
    """
    if not cfg.decay_lr:
        return cfg.learning_rate
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    # decay_ratio goes 0 -> 1 across the decay window.
    decay_ratio = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    assert 0 <= decay_ratio <= 1
    # coeff goes 1 -> 0 following half a cosine, giving a smooth ramp-down.
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


def load_meta(data_dir: str) -> int:
    """Read meta.pkl written by the prepare script and return vocab_size."""
    meta_path = os.path.join(data_dir, "meta.pkl")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"meta.pkl not found at {meta_path}. Run the dataset's prepare.py "
            "first, e.g.: python -m mtlab.track1_nanogpt.data.<dataset>.prepare"
        )
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return int(meta["vocab_size"])


def train(cfg: TrainConfig) -> None:
    """Run the full training loop described in the module docstring."""
    # --- reproducibility + fast matmul ------------------------------------
    torch.manual_seed(cfg.seed)
    # Allow TF32 on matmul/cudnn -- a big speedup on NVIDIA GPUs at negligible
    # accuracy cost for this kind of training.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device_type = "cuda" if "cuda" in cfg.device else "cpu"

    # --- autocast context for mixed precision -----------------------------
    # bf16 has a wide exponent range so we don't need a GradScaler (unlike fp16).
    # On CPU we just run in fp32 via a null context.
    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[cfg.dtype]
    ctx = (
        nullcontext()
        if device_type == "cpu"
        else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    )

    # --- data -------------------------------------------------------------
    data_dir = os.path.join(_DATA_ROOT, cfg.dataset)
    vocab_size = load_meta(data_dir)
    print(f"dataset={cfg.dataset} vocab_size={vocab_size} data_dir={data_dir}")

    # --- model ------------------------------------------------------------
    gptconf = GPTConfig(
        block_size=cfg.block_size,
        vocab_size=vocab_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
        bias=cfg.bias,
    )
    model = GPT(gptconf)
    model.to(cfg.device)

    optimizer = model.configure_optimizers(
        cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2)
    )

    # Optionally JIT-compile the model graph. The first step pays a compile cost
    # but subsequent steps are noticeably faster on supported hardware.
    if cfg.compile:
        print("compiling the model with torch.compile (first step will be slow)...")
        model = torch.compile(model)  # type: ignore[assignment]

    os.makedirs(cfg.out_dir, exist_ok=True)
    best_val_loss = float("inf")

    print(
        f"starting training: max_iters={cfg.max_iters} batch_size={cfg.batch_size} "
        f"block_size={cfg.block_size} device={cfg.device} dtype={cfg.dtype}"
    )
    t0 = time.time()
    for it in range(cfg.max_iters + 1):
        # Set the LR for this step on every optimizer param group.
        lr = get_lr(it, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # --- periodic evaluation + checkpointing --------------------------
        if it % cfg.eval_interval == 0:
            losses = estimate_loss(model, cfg, data_dir, device_type, ctx)
            dt = time.time() - t0
            print(
                f"step {it:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | lr {lr:.2e} | {dt:.1f}s elapsed"
            )
            # Save whenever validation loss improves -- this is our "best" model.
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt = {
                    # Unwrap a compiled model so the saved keys are clean.
                    "model": getattr(model, "_orig_mod", model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_args": vars(gptconf),
                    "iter_num": it,
                    "best_val_loss": best_val_loss,
                    "config": vars(cfg),
                }
                ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
                torch.save(ckpt, ckpt_path)
                print(f"  saved checkpoint -> {ckpt_path} (best val {best_val_loss:.4f})")

        if it == cfg.max_iters:
            break  # the final eval above already ran; nothing more to train

        # --- one optimization step ----------------------------------------
        xb, yb = get_batch("train", cfg, data_dir, device_type)
        with ctx:
            _, loss = model(xb, yb)
        # zero grads (set_to_none is slightly faster than zeroing tensors),
        # backprop, optionally clip the global grad norm, then step.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

    print(f"training done. best val loss {best_val_loss:.4f}. checkpoint in {cfg.out_dir}/ckpt.pt")


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for the main knobs. Unset flags default to None so we can tell which
    the user actually passed (and only those override the config)."""
    p = argparse.ArgumentParser(description="Train a tiny char-level GPT (Track 1).")
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="config module name under mtlab.track1_nanogpt.config "
        "(e.g. shakespeare_char, obsidian_char)",
    )
    # The most commonly-tuned knobs. type=None defaults keep them "unset".
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--block_size", type=int, default=None)
    p.add_argument("--max_iters", type=int, default=None)
    p.add_argument("--eval_interval", type=int, default=None)
    p.add_argument("--eval_iters", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--min_lr", type=float, default=None)
    p.add_argument("--warmup_iters", type=int, default=None)
    p.add_argument("--lr_decay_iters", type=int, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--n_layer", type=int, default=None)
    p.add_argument("--n_head", type=int, default=None)
    p.add_argument("--n_embd", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--device", type=str, default=None, help='"cuda", "cuda:0", or "cpu"')
    p.add_argument("--dtype", type=str, default=None, help='"bfloat16", "float16", "float32"')
    p.add_argument("--compile", type=lambda s: s.lower() == "true", default=None)
    p.add_argument("--seed", type=int, default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = TrainConfig()
    # Precedence (lowest to highest): dataclass defaults -> config module -> CLI.
    apply_config_module(cfg, args.config)
    apply_cli_overrides(cfg, args)
    train(cfg)


if __name__ == "__main__":
    main()
