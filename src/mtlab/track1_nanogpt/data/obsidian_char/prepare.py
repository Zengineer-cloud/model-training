"""Prepare a char-level dataset from YOUR Obsidian vault.

Reuses the shared helpers in ``mtlab.common`` to locate and clean the vault,
then runs the exact same char-encoding pipeline as the Shakespeare prepare
script. Outputs land next to this file (data/obsidian_char/):

    train.bin   uint16 ids   (first 90% of the concatenated cleaned notes)
    val.bin     uint16 ids   (last 10%)
    meta.pkl    {"vocab_size", "stoi", "itos"}

PRIVACY: train.bin / val.bin / meta.pkl / input.txt and the vault itself are all
git-ignored. Nothing derived from your notes is ever committed.

Setup: point the loader at your vault via the ``OBSIDIAN_VAULT_PATH`` env var
(see .env.example). If it is unset, ``Config.require_vault_path`` raises a clear
error before any vault walk is attempted.

Run from the repo root:
    python -m mtlab.track1_nanogpt.data.obsidian_char.prepare
"""

from __future__ import annotations

import os
import pickle

import numpy as np

from mtlab.common.config import load_config
from mtlab.common.obsidian import read_vault_text

# Write everything alongside this script.
_HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    # --- locate + clean the vault ----------------------------------------
    # load_config reads config/default.yaml and overlays env vars (notably
    # OBSIDIAN_VAULT_PATH). require_vault_path() raises a clear, actionable error
    # if the vault is unset; read_vault_text then walks the vault, cleans
    # markdown, and concatenates every note into one big string.
    config = load_config()
    data = read_vault_text(
        config.require_vault_path(),
        exclude_globs=config.obsidian.exclude_globs,
    )

    # A useful sanity check: empty vault -> nothing to train on.
    if not data.strip():
        raise RuntimeError(
            "The cleaned vault text is empty. Check OBSIDIAN_VAULT_PATH points "
            "at a folder containing .md notes, and that your exclude_globs are "
            "not filtering everything out."
        )
    print(f"length of cleaned vault text in characters: {len(data):,}")

    # Stash the cleaned text for inspection/debugging (git-ignored).
    with open(os.path.join(_HERE, "input.txt"), "w", encoding="utf-8") as f:
        f.write(data)

    # --- build the char vocabulary (identical pipeline to shakespeare) ---
    chars = sorted(set(data))
    vocab_size = len(chars)
    print(f"vocab size: {vocab_size:,} distinct characters")

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s: str) -> list[int]:
        return [stoi[c] for c in s]

    # --- 90/10 train/val split -------------------------------------------
    n = len(data)
    train_data = data[: int(n * 0.9)]
    val_data = data[int(n * 0.9) :]

    train_ids = np.array(encode(train_data), dtype=np.uint16)
    val_ids = np.array(encode(val_data), dtype=np.uint16)
    print(f"train has {len(train_ids):,} tokens")
    print(f"val   has {len(val_ids):,} tokens")

    # --- write outputs ----------------------------------------------------
    train_ids.tofile(os.path.join(_HERE, "train.bin"))
    val_ids.tofile(os.path.join(_HERE, "val.bin"))

    meta = {"vocab_size": vocab_size, "stoi": stoi, "itos": itos}
    with open(os.path.join(_HERE, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"wrote train.bin, val.bin, meta.pkl to {_HERE}")


if __name__ == "__main__":
    main()
