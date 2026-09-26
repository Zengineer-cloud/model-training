"""Build a continued-pretraining (CPT) dataset from your Obsidian vault.

CPT trains the model to *continue text in your style* using your raw notes (no
question/answer structure). This builder:

1. Loads config (vault path, exclude globs) via :func:`mtlab.common.config.load_config`.
2. Walks the vault, cleaning each note with :mod:`mtlab.common.obsidian`.
3. Splits each note into overlapping, paragraph-aware chunks.
4. Writes one JSONL row per chunk: ``{"text": "<chunk>"}``.

The training script (:mod:`mtlab.track2_finetune.train_cpt`) appends the
tokenizer's EOS token to each ``text`` field at load time, so we deliberately do
**not** append it here -- the JSONL stays a clean, reusable corpus.

Privacy: this only reads local files and writes a local JSONL. Nothing is sent
anywhere. The output lives under ``data/`` which is gitignored.

Usage::

    python -m mtlab.track2_finetune.data.build_cpt_dataset
    python -m mtlab.track2_finetune.data.build_cpt_dataset \
        --out data/track2/cpt.jsonl --target-chars 2000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass

from mtlab.common.config import Config, load_config
from mtlab.common.obsidian import iter_notes
from mtlab.track2_finetune.data.chunk import chunk_text

DEFAULT_OUT = "data/track2/cpt.jsonl"


@dataclass
class BuildResult:
    """Typed summary of a CPT build run."""

    out_path: str
    notes: int
    chunks: int
    chars: int


def build_cpt_dataset(
    config: Config,
    out_path: str = DEFAULT_OUT,
    target_chars: int = 2000,
    overlap: int = 200,
) -> BuildResult:
    """Write a ``{"text": chunk}`` JSONL for continued pretraining.

    Args:
        config: Loaded configuration (provides the Obsidian vault path + excludes).
        out_path: Destination JSONL path. Parent dirs are created if missing.
        target_chars: Soft chunk size in characters (see :func:`chunk_text`).
        overlap: Character overlap carried between consecutive chunks.

    Returns:
        A :class:`BuildResult` with counts. Library-style: this returns a result
        rather than printing, so callers/tests can inspect it.

    Raises:
        ValueError: If the Obsidian vault path is not configured. This is a
            genuine misconfiguration (not control flow), so we raise.
    """
    vault_path = config.require_vault_path()
    exclude_globs = config.obsidian.exclude_globs

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    notes = 0
    chunks = 0
    chars = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for note in iter_notes(vault_path, exclude_globs):
            notes += 1
            for chunk in chunk_text(note.text, target_chars=target_chars, overlap=overlap):
                # NOTE: EOS is intentionally NOT appended here; train_cpt.py adds
                # tokenizer.eos_token to each row so chunks remain reusable text.
                fh.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
                chunks += 1
                chars += len(chunk)

    return BuildResult(out_path=out_path, notes=notes, chunks=chunks, chars=chars)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a continued-pretraining JSONL from your Obsidian vault."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a config YAML (defaults to config/default.yaml + env overrides).",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"Output JSONL path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--target-chars",
        type=int,
        default=2000,
        help="Soft chunk size in characters (default: 2000, ~500 tokens).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Character overlap between consecutive chunks (default: 200).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _parse_args(argv)
    config = load_config(args.config)
    try:
        result = build_cpt_dataset(
            config,
            out_path=args.out,
            target_chars=args.target_chars,
            overlap=args.overlap,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Wrote {result.chunks} chunks ({result.chars:,} chars) "
        f"from {result.notes} notes -> {result.out_path}"
    )
    if result.chunks == 0:
        print(
            "warning: no chunks written. Check that the vault path is correct and "
            "contains .md files not matched by exclude_globs.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
