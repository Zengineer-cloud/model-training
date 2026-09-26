"""Paragraph-aware text chunking with character overlap.

Splitting long notes into bounded chunks keeps each training example within the
model's sequence length and -- for the synthetic Q&A pipeline -- keeps the
teacher model grounded in a small, coherent slice of text.

This module has **no third-party dependencies** so it can be imported and unit
tested anywhere.
"""

from __future__ import annotations

import re

# Split on one or more blank lines -- the canonical Markdown paragraph break.
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def _split_paragraphs(text: str) -> list[str]:
    """Split ``text`` into non-empty, stripped paragraphs."""
    return [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]


def _hard_split(paragraph: str, target_chars: int, overlap: int) -> list[str]:
    """Split a single oversized paragraph by character window.

    Used as a fallback when one paragraph alone exceeds ``target_chars`` (e.g. a
    giant code block or table). Windows advance by ``target_chars - overlap`` so
    consecutive windows share ``overlap`` characters of context.
    """
    step = max(1, target_chars - overlap)
    windows: list[str] = []
    start = 0
    n = len(paragraph)
    while start < n:
        windows.append(paragraph[start : start + target_chars])
        start += step
    return windows


def chunk_text(text: str, target_chars: int = 2000, overlap: int = 200) -> list[str]:
    """Split ``text`` into overlapping, paragraph-aware chunks.

    Paragraphs (blank-line separated) are greedily packed into chunks of roughly
    ``target_chars`` characters. When a chunk is emitted, the next chunk is
    seeded with a tail of the previous chunk (~``overlap`` characters, snapped to
    a paragraph boundary) so context is not lost across the cut. Any single
    paragraph longer than ``target_chars`` is hard-split by character window.

    Args:
        text: Cleaned note text (see :func:`mtlab.common.obsidian.clean_markdown`).
        target_chars: Soft upper bound on chunk size in characters. ~2000 chars
            is roughly 500 tokens -- comfortably inside a 2048-token window with
            room for the chat template and the generated answer.
        overlap: Approximate number of trailing characters to carry into the next
            chunk so a fact split across a boundary still appears whole somewhere.

    Returns:
        A list of chunk strings. Empty input (or whitespace-only) yields ``[]``.
        ``overlap`` is clamped to ``< target_chars`` to guarantee progress.
    """
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    # Clamp overlap so the window always advances and we never loop forever.
    overlap = max(0, min(overlap, target_chars - 1))

    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    # Number of leading paragraphs in `current` that were carried over from the
    # previous flush (the overlap seed). If a chunk consists ONLY of carried-over
    # paragraphs, it adds nothing new and is skipped to avoid a duplicate tail.
    carried = 0

    def flush() -> None:
        """Emit the accumulated paragraphs as a chunk and seed the overlap tail."""
        nonlocal current, current_len, carried
        if not current:
            return
        # Skip a chunk that is purely carried-over overlap (no new paragraphs);
        # its content already appeared in full at the end of the previous chunk.
        if carried < len(current):
            chunk = "\n\n".join(current).strip()
            if chunk:
                chunks.append(chunk)
        # Seed the next chunk with whole trailing paragraphs up to ~overlap chars.
        if overlap > 0:
            tail: list[str] = []
            tail_len = 0
            for para in reversed(current):
                # +2 approximates the "\n\n" join cost between paragraphs.
                if tail_len + len(para) + 2 > overlap and tail:
                    break
                tail.insert(0, para)
                tail_len += len(para) + 2
            current = tail
            current_len = tail_len
            carried = len(tail)
        else:
            current = []
            current_len = 0
            carried = 0

    for para in paragraphs:
        # A lone paragraph bigger than the target: flush, then hard-split it.
        if len(para) > target_chars:
            flush()
            # Drop the carried-over tail before emitting the oversized windows so
            # they stand alone rather than being prefixed with unrelated context.
            current, current_len, carried = [], 0, 0
            chunks.extend(_hard_split(para, target_chars, overlap))
            continue

        # Adding this paragraph would overflow the target -> flush first.
        if current and current_len + len(para) + 2 > target_chars:
            flush()

        current.append(para)
        current_len += len(para) + 2

    flush()

    return chunks
