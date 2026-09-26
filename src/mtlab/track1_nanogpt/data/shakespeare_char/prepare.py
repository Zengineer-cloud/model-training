"""Prepare the tiny-Shakespeare char-level dataset.

Downloads Karpathy's ~1 MB ``input.txt`` (the complete works, concatenated),
builds a character-level vocabulary, encodes the text to integer ids, splits
90/10 into train/val, and writes the three files the trainer reads:

    train.bin   uint16 ids   (the first 90% of the text)
    val.bin     uint16 ids   (the last 10%)
    meta.pkl    {"vocab_size", "stoi", "itos"}

All outputs land next to this file (data/shakespeare_char/). uint16 is plenty:
the char vocab is ~65 symbols, far under 65,535.

Run from the repo root:
    python -m mtlab.track1_nanogpt.data.shakespeare_char.prepare
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import requests

# Karpathy's char-rnn tiny-Shakespeare file -- the canonical nanoGPT dataset.
DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/" "data/tinyshakespeare/input.txt"
)

# Write everything alongside this script.
_HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    input_path = os.path.join(_HERE, "input.txt")

    # --- download (only if we don't already have it) ----------------------
    if not os.path.exists(input_path):
        print(f"downloading tiny shakespeare from {DATA_URL}")
        resp = requests.get(DATA_URL, timeout=30)
        resp.raise_for_status()
        with open(input_path, "w", encoding="utf-8") as f:
            f.write(resp.text)
    else:
        print(f"using cached {input_path}")

    with open(input_path, encoding="utf-8") as f:
        data = f.read()
    print(f"length of dataset in characters: {len(data):,}")

    # --- build the char vocabulary ---------------------------------------
    # Sorted set of unique chars -> a stable, reproducible id assignment.
    chars = sorted(set(data))
    vocab_size = len(chars)
    print("unique characters:", "".join(chars))
    print(f"vocab size: {vocab_size:,}")

    # stoi: char -> id, itos: id -> char. These let us encode/decode text.
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s: str) -> list[int]:
        return [stoi[c] for c in s]

    # --- 90/10 train/val split (by position, not shuffled) ---------------
    n = len(data)
    train_data = data[: int(n * 0.9)]
    val_data = data[int(n * 0.9) :]

    train_ids = np.array(encode(train_data), dtype=np.uint16)
    val_ids = np.array(encode(val_data), dtype=np.uint16)
    print(f"train has {len(train_ids):,} tokens")
    print(f"val   has {len(val_ids):,} tokens")

    # --- write the binary token streams + metadata -----------------------
    train_ids.tofile(os.path.join(_HERE, "train.bin"))
    val_ids.tofile(os.path.join(_HERE, "val.bin"))

    meta = {"vocab_size": vocab_size, "stoi": stoi, "itos": itos}
    with open(os.path.join(_HERE, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"wrote train.bin, val.bin, meta.pkl to {_HERE}")


if __name__ == "__main__":
    main()
