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
from mtlab.track1_nanogpt.metrics import EvalMetrics, MetricsLogger, gpu_memory_mb
from mtlab.track1_nanogpt.model import GPT, GPTConfig
from mtlab.track1_nanogpt.schedule import get_lr
from mtlab.track1_nanogpt.settings import TrainConfig, load_config


def train(cfg: TrainConfig) -> None:
    """Train a GPT from scratch and keep the checkpoint with the best val loss."""
    setup_torch(cfg)
    if "cuda" in cfg.device and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ctx = autocast_context(cfg)
    gptconf = build_model_config(cfg)
    model, optimizer = build_model(cfg, gptconf)
    os.makedirs(cfg.out_dir, exist_ok=True)
    logger = MetricsLogger(cfg.out_dir)

    print(
        f"starting training: max_iters={cfg.max_iters} batch_size={cfg.batch_size} "
        f"block_size={cfg.block_size} device={cfg.device} dtype={cfg.dtype}"
    )
    best_val_loss = float("inf")
    best_val_step = 0
    t0 = time.time()
    interval_t0: float | None = None
    interval_steps = 0
    total_train_s = 0.0
    tokens_per_step = cfg.batch_size * cfg.block_size
    use_cuda = "cuda" in cfg.device and torch.cuda.is_available()

    try:
        for it in range(cfg.max_iters + 1):
            lr = get_lr(it, cfg)
            set_lr(optimizer, lr)

            if it % cfg.eval_interval == 0:
                ms_per_step: float | None = None
                tok_per_sec: float | None = None
                if interval_steps > 0 and interval_t0 is not None:
                    if use_cuda:
                        torch.cuda.synchronize()
                    interval_train_s = time.perf_counter() - interval_t0
                    total_train_s += interval_train_s
                    if interval_train_s > 0:
                        ms_per_step = round((interval_train_s / interval_steps) * 1000, 2)
                        tok_per_sec = round(
                            (interval_steps * tokens_per_step) / interval_train_s, 1
                        )
                losses = estimate_loss(model, cfg, ctx)
                elapsed_s = time.time() - t0
                mem_alloc, mem_peak = gpu_memory_mb(cfg.device)
                perf_bits = []
                if tok_per_sec is not None and ms_per_step is not None:
                    perf_bits.append(f"{tok_per_sec:,.0f} tok/s ({ms_per_step:.1f}ms/step)")
                if mem_peak is not None:
                    perf_bits.append(f"peak {mem_peak:,.0f}MB")
                perf_suffix = f" | {' | '.join(perf_bits)}" if perf_bits else ""
                print(
                    f"step {it:5d} | train loss {losses['train']:.4f} | "
                    f"val loss {losses['val']:.4f} | lr {lr:.2e} | "
                    f"{elapsed_s:.1f}s elapsed{perf_suffix}"
                )
                logger.log_eval(
                    EvalMetrics(
                        step=it,
                        train_loss=round(losses["train"], 6),
                        val_loss=round(losses["val"], 6),
                        lr=lr,
                        elapsed_s=round(elapsed_s, 2),
                        ms_per_step=ms_per_step,
                        tokens_per_sec=tok_per_sec,
                        gpu_mem_allocated_mb=mem_alloc,
                        gpu_mem_peak_mb=mem_peak,
                    )
                )
                interval_t0 = None
                interval_steps = 0

                # Save whenever validation loss improves -- this is our "best" model.
                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    best_val_step = it
                    path = save_checkpoint(model, optimizer, gptconf, cfg, it, best_val_loss)
                    print(f"  saved checkpoint -> {path} (best val {best_val_loss:.4f})")

            if it == cfg.max_iters:
                break  # the final eval above already ran; nothing more to train

            if interval_t0 is None:
                if use_cuda:
                    torch.cuda.synchronize()
                interval_t0 = time.perf_counter()
            train_step(model, optimizer, cfg, ctx)
            interval_steps += 1

        summary_path = logger.write_summary(
            cfg=cfg,
            gptconf=gptconf,
            model=model,
            wall_time_s=time.time() - t0,
            train_time_s=total_train_s,
            best_val_loss=best_val_loss,
            best_val_step=best_val_step,
        )
    finally:
        logger.close()

    print(
        f"training done. best val loss {best_val_loss:.4f} (step {best_val_step}). "
        f"checkpoint in {cfg.out_dir}/ckpt.pt | metrics in {summary_path}"
    )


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
    On CPU (or GPUs without native bf16 support, such as a Colab T4) we fall
    back to fp32.
    """
    if "cuda" not in cfg.device:
        return nullcontext()
    dtype_name = cfg.dtype
    if dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
        print("bfloat16 is not supported on this GPU; falling back to float32")
        dtype_name = "float32"
    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype_name]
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
