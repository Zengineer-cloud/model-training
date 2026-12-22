"""Training settings: the defaults, the config modules, and the CLI flags.

Precedence (lowest to highest): dataclass defaults -> config module -> CLI.
No torch needed.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from dataclasses import dataclass, fields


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


def load_config(argv: Sequence[str] | None = None) -> TrainConfig:
    """Build the final config. ``argv`` defaults to the real command line."""
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig()
    apply_config_module(cfg, args.config)
    apply_cli_overrides(cfg, args)
    return cfg
