"""The training loop for the char-level GPT (Track 1).

This follows nanoGPT's ``train.py``, trimmed to the essentials and split so that
each part can be read on its own. Start with ``train()`` below, then open:

    settings.py    -- every training knob, and how config files + flags override it
    batching.py    -- sample random (input, target) batches from the dataset
    schedule.py    -- the learning rate for each step (warmup + cosine decay)
    evaluation.py  -- estimate the train and validation loss
    checkpoint.py  -- save the best model to ``out_dir/ckpt.pt``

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

import os
import time
from contextlib import AbstractContextManager, nullcontext

import torch

from mtlab.track1_nanogpt.batching import dataset_dir, get_batch, load_vocab_size
from mtlab.track1_nanogpt.checkpoint import save_checkpoint
from mtlab.track1_nanogpt.evaluation import estimate_loss
from mtlab.track1_nanogpt.model import GPT, GPTConfig
from mtlab.track1_nanogpt.schedule import get_lr
from mtlab.track1_nanogpt.settings import TrainConfig, load_config


def train(cfg: TrainConfig) -> None:
    """Train a GPT from scratch and keep the checkpoint with the best val loss."""
    setup_torch(cfg)
    ctx = autocast_context(cfg)
    gptconf = build_model_config(cfg)
    model, optimizer = build_model(cfg, gptconf)
    os.makedirs(cfg.out_dir, exist_ok=True)

    print(
        f"starting training: max_iters={cfg.max_iters} batch_size={cfg.batch_size} "
        f"block_size={cfg.block_size} device={cfg.device} dtype={cfg.dtype}"
    )
    best_val_loss = float("inf")
    t0 = time.time()
    for it in range(cfg.max_iters + 1):
        lr = get_lr(it, cfg)
        set_lr(optimizer, lr)

        if it % cfg.eval_interval == 0:
            losses = estimate_loss(model, cfg, ctx)
            print(
                f"step {it:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | lr {lr:.2e} | {time.time() - t0:.1f}s elapsed"
            )
            # Save whenever validation loss improves -- this is our "best" model.
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                path = save_checkpoint(model, optimizer, gptconf, cfg, it, best_val_loss)
                print(f"  saved checkpoint -> {path} (best val {best_val_loss:.4f})")

        if it == cfg.max_iters:
            break  # the final eval above already ran; nothing more to train

        train_step(model, optimizer, cfg, ctx)

    print(f"training done. best val loss {best_val_loss:.4f}. checkpoint in {cfg.out_dir}/ckpt.pt")


def train_step(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    ctx: AbstractContextManager,
) -> None:
    """Run one optimization step: forward, backward, clip, update."""
    xb, yb = get_batch("train", cfg)
    with ctx:
        _, loss = model(xb, yb)
    # set_to_none is slightly faster than zeroing the gradient tensors.
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if cfg.grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set the learning rate on every optimizer param group."""
    for group in optimizer.param_groups:
        group["lr"] = lr


def setup_torch(cfg: TrainConfig) -> None:
    """Seed the random generators and turn on fast matmul."""
    torch.manual_seed(cfg.seed)
    # Allow TF32 on matmul/cudnn -- a big speedup on NVIDIA GPUs at negligible
    # accuracy cost for this kind of training.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def autocast_context(cfg: TrainConfig) -> AbstractContextManager:
    """Return the mixed-precision context that wraps each forward pass.

    bf16 has a wide exponent range so we don't need a GradScaler (unlike fp16).
    On CPU we just run in fp32 via a null context.
    """
    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[cfg.dtype]
    if "cuda" not in cfg.device:
        return nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=ptdtype)


def build_model_config(cfg: TrainConfig) -> GPTConfig:
    """Combine the model-size knobs with the dataset's vocabulary size."""
    data_dir = dataset_dir(cfg)
    vocab_size = load_vocab_size(data_dir)
    print(f"dataset={cfg.dataset} vocab_size={vocab_size} data_dir={data_dir}")
    return GPTConfig(
        block_size=cfg.block_size,
        vocab_size=vocab_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
        bias=cfg.bias,
    )


def build_model(cfg: TrainConfig, gptconf: GPTConfig) -> tuple[GPT, torch.optim.Optimizer]:
    """Create the GPT and its AdamW optimizer on the configured device."""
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
    return model, optimizer


def main() -> None:
    train(load_config())


if __name__ == "__main__":
    main()
