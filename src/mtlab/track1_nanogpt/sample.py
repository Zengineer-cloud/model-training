"""Generate text from a trained char-level GPT checkpoint (Track 1).

Loads ``<out_dir>/ckpt.pt`` (written by train.py) plus the matching
``data/<dataset>/meta.pkl`` for the char<->int mappings, rebuilds the GPT, and
autoregressively samples a few completions from a prompt.

Run examples (from the repo root):

    python -m mtlab.track1_nanogpt.sample --out_dir out/shakespeare_char
    python -m mtlab.track1_nanogpt.sample --out_dir out/shakespeare_char \
        --prompt "ROMEO:" --num_samples 3 --max_new_tokens 500 --temperature 0.8 --top_k 200
"""

from __future__ import annotations

import argparse
import os
import pickle
from contextlib import nullcontext

import torch

from mtlab.track1_nanogpt.model import GPT, GPTConfig

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_ROOT = os.path.join(_THIS_DIR, "data")


def load_meta(dataset: str) -> tuple[dict[str, int], dict[int, str]]:
    """Load the stoi/itos char mappings produced by the dataset's prepare.py."""
    meta_path = os.path.join(_DATA_ROOT, dataset, "meta.pkl")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"meta.pkl not found at {meta_path}. The checkpoint's dataset must "
            "have been prepared (run its prepare.py)."
        )
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return meta["stoi"], meta["itos"]


def main() -> None:
    p = argparse.ArgumentParser(description="Sample from a trained char-level GPT.")
    p.add_argument(
        "--out_dir", type=str, default="out/shakespeare_char", help="directory containing ckpt.pt"
    )
    p.add_argument("--num_samples", type=int, default=3, help="how many completions to print")
    p.add_argument("--max_new_tokens", type=int, default=500, help="tokens to generate each")
    p.add_argument(
        "--temperature", type=float, default=0.8, help="<1 sharper/greedier, >1 more random"
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=200,
        help="restrict sampling to the top_k tokens (0 = disabled)",
    )
    p.add_argument(
        "--prompt", type=str, default="\n", help="seed text; defaults to a single newline"
    )
    p.add_argument("--device", type=str, default="cuda", help='"cuda" or "cpu"')
    p.add_argument(
        "--dtype", type=str, default="bfloat16", help='"bfloat16", "float16", or "float32"'
    )
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype_name = args.dtype
    if device_type == "cuda" and dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
        print("bfloat16 is not supported on this GPU; falling back to float32")
        dtype_name = "float32"
    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype_name]
    ctx = (
        nullcontext()
        if device_type == "cpu"
        else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    )

    # --- load the checkpoint ---------------------------------------------
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"checkpoint not found at {ckpt_path}. Train first: "
            "python -m mtlab.track1_nanogpt.train --config <name>"
        )
    # weights_only=False because we also stored plain dicts (model_args/config).
    checkpoint = torch.load(ckpt_path, map_location=args.device, weights_only=False)

    # Rebuild the exact architecture from the saved args, then load weights.
    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.to(args.device)

    # Which dataset was this trained on? Use it to find the char mappings.
    dataset = checkpoint.get("config", {}).get("dataset", "shakespeare_char")
    stoi, itos = load_meta(dataset)

    def encode(s: str) -> list[int]:
        # Map characters to ints; unknown chars are skipped (char vocab is fixed).
        return [stoi[c] for c in s if c in stoi]

    def decode(tokens: list[int]) -> str:
        return "".join(itos[i] for i in tokens)

    # Encode the prompt; fall back to a newline if nothing maps.
    start_ids = encode(args.prompt) or encode("\n")
    x = torch.tensor(start_ids, dtype=torch.long, device=args.device)[None, ...]  # (1, T)

    top_k = args.top_k if args.top_k and args.top_k > 0 else None

    # --- generate ---------------------------------------------------------
    print(f"=== sampling from {ckpt_path} (dataset={dataset}) ===")
    with torch.no_grad(), ctx:
        for i in range(args.num_samples):
            y = model.generate(
                x,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=top_k,
            )
            print(f"\n----- sample {i + 1}/{args.num_samples} -----")
            print(decode(y[0].tolist()))
    print("\n=== done ===")


if __name__ == "__main__":
    main()
