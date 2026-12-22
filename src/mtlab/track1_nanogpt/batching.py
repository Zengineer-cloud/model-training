"""Read a prepared dataset from disk and sample random training batches.

Each dataset lives in ``data/<dataset>/`` as ``train.bin`` and ``val.bin``
(uint16 tokens) plus ``meta.pkl`` (the vocabulary).
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import torch

from mtlab.track1_nanogpt.settings import TrainConfig

# This file lives in src/mtlab/track1_nanogpt/, next to the data/ directory.
_DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def dataset_dir(cfg: TrainConfig) -> str:
    """Return the directory that holds the configured dataset."""
    return os.path.join(_DATA_ROOT, cfg.dataset)


def load_vocab_size(data_dir: str) -> int:
    """Read the vocabulary size from the meta.pkl written by the prepare script."""
    meta_path = os.path.join(data_dir, "meta.pkl")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"meta.pkl not found at {meta_path}. Run the dataset's prepare.py "
            "first, e.g.: python -m mtlab.track1_nanogpt.data.<dataset>.prepare"
        )
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return int(meta["vocab_size"])


def get_batch(split: str, cfg: TrainConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (inputs, targets) from the "train" or "val" split.

    We re-open the memmap every call (per the nanoGPT note) to avoid a memory
    leak from holding a single np.memmap across many iterations.

    Returns x, y each of shape (B, block_size). y is x shifted left by one --
    the next-token-prediction targets.
    """
    bin_path = os.path.join(dataset_dir(cfg), f"{split}.bin")
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    # Random starting offsets for B independent windows of length block_size.
    starts = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))

    def windows(offset: int) -> torch.Tensor:
        """Stack one block_size window per start, each moved along by ``offset``."""
        rows = [data[i + offset : i + offset + cfg.block_size].astype(np.int64) for i in starts]
        return torch.stack([torch.from_numpy(row) for row in rows])

    x, y = windows(0), windows(1)
    if "cuda" in cfg.device:
        # pin_memory + non_blocking lets the H2D copy overlap with compute.
        x = x.pin_memory().to(cfg.device, non_blocking=True)
        y = y.pin_memory().to(cfg.device, non_blocking=True)
    else:
        x, y = x.to(cfg.device), y.to(cfg.device)
    return x, y
