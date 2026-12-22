"""The learning-rate schedule: linear warmup, then cosine decay. No torch needed."""

from __future__ import annotations

import math

from mtlab.track1_nanogpt.settings import TrainConfig


def get_lr(it: int, cfg: TrainConfig) -> float:
    """Return the learning rate for step ``it``.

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
