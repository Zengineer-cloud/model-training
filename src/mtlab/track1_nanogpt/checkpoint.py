"""Save the model to ``<out_dir>/ckpt.pt``, in the format that sample.py reads."""

from __future__ import annotations

import os

import torch

from mtlab.track1_nanogpt.model import GPT, GPTConfig
from mtlab.track1_nanogpt.settings import TrainConfig


def save_checkpoint(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    gptconf: GPTConfig,
    cfg: TrainConfig,
    it: int,
    val_loss: float,
) -> str:
    """Write the checkpoint and return its path."""
    ckpt = {
        # Unwrap a compiled model so the saved keys are clean.
        "model": getattr(model, "_orig_mod", model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_args": vars(gptconf),
        "iter_num": it,
        "best_val_loss": val_loss,
        "config": vars(cfg),
    }
    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
    torch.save(ckpt, ckpt_path)
    return ckpt_path
