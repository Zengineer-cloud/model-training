"""Export a trained Unsloth LoRA adapter to GGUF for LM Studio / llama.cpp.

After SFT (:mod:`mtlab.track2_finetune.train_qlora`) or CPT
(:mod:`mtlab.track2_finetune.train_cpt`) you have a LoRA adapter directory. This
script reloads it (which merges the adapter onto the base model in memory) and
writes a quantized GGUF you can drop into LM Studio on your RTX 3080 box.

``q4_k_m`` is the recommended default: ~4-bit, the best quality/size trade-off
for most local use. ``q8_0`` is near-lossless but larger; ``f16`` is full
half-precision (largest, for re-quantizing later).

Heavy imports are deferred so this module imports without a GPU stack installed.

Usage::

    python -m mtlab.track2_finetune.export_gguf --adapter checkpoints/track2/qlora-sft
    python -m mtlab.track2_finetune.export_gguf --adapter checkpoints/track2/cpt \\
        --quant q8_0 --out out/gguf
"""

from __future__ import annotations

import argparse
import os

VALID_QUANTS = ("q4_k_m", "q5_k_m", "q6_k", "q8_0", "f16")
DEFAULT_OUT = "out/gguf"

_UNSLOTH_MISSING_MSG = (
    "Unsloth is not installed. GGUF export needs the GPU environment. Install it "
    "with `bash scripts/setup_wsl.sh` (see docs/ENVIRONMENT.md)."
)


def export(
    adapter_dir: str,
    out_dir: str = DEFAULT_OUT,
    quantization_method: str = "q4_k_m",
    max_seq_length: int = 2048,
) -> str:
    """Load a trained adapter and save a quantized GGUF. Returns ``out_dir``.

    Args:
        adapter_dir: Directory containing the saved LoRA adapter + tokenizer.
        out_dir: Destination directory for the GGUF file(s).
        quantization_method: One of :data:`VALID_QUANTS`.
        max_seq_length: Sequence length to reload the model with.

    Raises:
        ValueError: If ``quantization_method`` is not recognised.
        RuntimeError: If Unsloth is not installed.
        FileNotFoundError: If ``adapter_dir`` does not exist.
    """
    if quantization_method not in VALID_QUANTS:
        raise ValueError(
            f"Unknown quantization_method {quantization_method!r}; "
            f"choose one of {', '.join(VALID_QUANTS)}."
        )
    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    try:
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise RuntimeError(_UNSLOTH_MISSING_MSG) from exc

    # Loading the saved adapter dir restores the base model + LoRA together.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    os.makedirs(out_dir, exist_ok=True)
    # Unsloth merges the LoRA into the base weights and runs llama.cpp's
    # converter + quantizer under the hood, writing a .gguf into out_dir.
    model.save_pretrained_gguf(out_dir, tokenizer, quantization_method=quantization_method)

    # --- Optional: push the GGUF straight to the Hugging Face Hub. ---
    # Requires HF_TOKEN in your environment (see .env.example). Uncomment to use:
    #
    #   import os as _os
    #   model.push_to_hub_gguf(
    #       "your-username/your-model-gguf",
    #       tokenizer,
    #       quantization_method=quantization_method,
    #       token=_os.environ["HF_TOKEN"],
    #   )

    return out_dir


def _print_lmstudio_hint(out_dir: str) -> None:
    """Print where the GGUF landed and how to load it in LM Studio."""
    abs_out = os.path.abspath(out_dir)
    print(f"GGUF written to: {abs_out}")
    print(
        "Load it in LM Studio: copy the .gguf into your LM Studio models folder "
        "(~/.lmstudio/models/<author>/<model>/) or use 'My Models -> Import', then "
        "select it and Load. To serve an OpenAI-compatible API for your agents, "
        "start LM Studio's Local Server (default http://localhost:1234/v1)."
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained LoRA adapter to GGUF.")
    parser.add_argument(
        "--adapter",
        required=True,
        help="Adapter directory (e.g. checkpoints/track2/qlora-sft).",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"Output dir (default: {DEFAULT_OUT}).")
    parser.add_argument(
        "--quant",
        default="q4_k_m",
        choices=VALID_QUANTS,
        help="Quantization method (default: q4_k_m).",
    )
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Reload sequence length.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _parse_args(argv)
    try:
        out_dir = export(
            adapter_dir=args.adapter,
            out_dir=args.out,
            quantization_method=args.quant,
            max_seq_length=args.max_seq_length,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 1
    _print_lmstudio_hint(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
