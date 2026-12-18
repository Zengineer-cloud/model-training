"""Estimate the train and validation loss."""

from __future__ import annotations

from contextlib import AbstractContextManager

import torch

from mtlab.track1_nanogpt.batching import get_batch
from mtlab.track1_nanogpt.model import GPT
from mtlab.track1_nanogpt.settings import TrainConfig


@torch.no_grad()
def estimate_loss(model: GPT, cfg: TrainConfig, ctx: AbstractContextManager) -> dict[str, float]:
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
            xb, yb = get_batch(split, cfg)
            with ctx:
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out
